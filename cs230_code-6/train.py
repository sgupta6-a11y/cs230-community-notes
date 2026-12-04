"""Transformer experiments for the Birdwatch benchmark (GPU).

Example:
  python train.py --model distilbert-base-uncased --objectives majority_ce prop_ce weighted_ce dirmult --seeds 0 1 2

Each run: encoder -> first-token representation -> dropout -> linear head (3 outputs).
Softmax head for the CE objectives; Dirichlet head alpha = softplus(z) + 1e-4 for dirmult;
dirmult_sep: alpha = softmax(z[:3]) * (softplus(z[3]) + 0.01), separating mean and concentration.
Epoch selection uses an inner dev set (15% of training posts); the val split is only
used for the reported numbers; the test split is never touched unless --eval_test.
Results are appended to --out (JSON) and val predictions are saved to preds/.
"""
import argparse, json, os, time, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from data import load, load_cn_counts
from metrics import evaluate, count_ll, dm_ll

COLS = ["n_helpful", "n_somewhat", "n_not"]

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

class Net(nn.Module):
    def __init__(self, encoder, dirichlet, frozen, separate=False):
        super().__init__()
        self.enc, self.dirichlet, self.separate = encoder, dirichlet, separate
        if frozen:
            for p in self.enc.parameters(): p.requires_grad = False
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(encoder.config.hidden_size, 4 if separate else 3)
    def forward(self, **x):
        h = self.enc(**x).last_hidden_state[:, 0]
        z = self.head(self.drop(h)).float()
        if self.separate:   # mean and concentration from separate outputs
            a = F.softmax(z[:, :3], 1) * (F.softplus(z[:, 3:]) + 1e-2)
            return a / a.sum(1, keepdim=True), a
        if self.dirichlet:
            a = F.softplus(z) + 1e-4
            return a / a.sum(1, keepdim=True), a
        return F.softmax(z, 1), None

def loss_fn(obj, p, a, c, mean_n):
    """c: (B,3) counts. Matches linear_models.py objectives exactly."""
    n = c.sum(1, keepdim=True); logp = torch.log(p.clamp_min(1e-12))
    if obj == "majority_ce":
        return F.nll_loss(logp, c.argmax(1))
    if obj == "prop_ce":
        return -((c / n) * logp).sum(1).mean()
    if obj == "weighted_ce":                    # = multinomial NLL of counts / mean count
        return -(c * logp).sum(1).mean() / mean_n
    if obj in ("dirmult", "dirmult_sep"):
        a0, N = a.sum(1), c.sum(1)
        ll = torch.lgamma(a0) - torch.lgamma(N + a0) + (torch.lgamma(c + a) - torch.lgamma(a)).sum(1)
        return -ll.mean() / mean_n               # same scale as weighted_ce
    raise ValueError(obj)

def batches(enc, C, idx, bs, tok, device, shuffle, rng=None):
    idx = np.array(idx)
    if shuffle: rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        x = tok.pad({k: [enc[k][j] for j in b] for k in enc}, return_tensors="pt")
        yield {k: v.to(device) for k, v in x.items()}, torch.tensor(C[b], dtype=torch.float32, device=device)

@torch.no_grad()
def predict(model, enc, C, idx, bs, tok, device):
    model.eval(); P, A = [], []
    for x, _ in batches(enc, C, idx, bs, tok, device, False):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            p, a = model(**x)
        P.append(p.float().cpu().numpy()); A.append(None if a is None else a.float().cpu().numpy())
    return np.concatenate(P), (None if A[0] is None else np.concatenate(A))

def run(args, df, tok, enc, obj, seed, device):
    set_seed(seed); rng = np.random.default_rng(seed)
    C = df[COLS].values
    tr_posts = np.array(sorted(df[df.split == "train"].tweetId.unique()))
    rng_split = np.random.default_rng(230); rng_split.shuffle(tr_posts)     # fixed inner dev
    dev_posts = set(tr_posts[: int(round(0.15 * len(tr_posts)))])
    fit_posts = [p for p in tr_posts if p not in dev_posts]
    if args.train_frac < 1:
        fit_posts = list(rng.choice(fit_posts, int(round(args.train_frac * len(fit_posts))), replace=False))
    fit_posts = set(fit_posts)
    tr_idx = np.where(df.tweetId.isin(fit_posts))[0]
    dev_idx = np.where(df.tweetId.isin(dev_posts))[0]
    ev_split = "test" if args.eval_test else "val"
    ev_idx = np.where(df.split == ev_split)[0]
    mean_n = float(C[tr_idx].sum(1).mean())

    encoder = args.encoder_fn()
    model = Net(encoder, obj in ("dirmult", "dirmult_sep"), args.frozen, obj == "dirmult_sep").to(device)
    head_params = list(model.head.parameters())
    enc_params = [p for p in model.enc.parameters() if p.requires_grad]
    groups = [{"params": head_params, "lr": args.head_lr}]
    if enc_params: groups.append({"params": enc_params, "lr": args.lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(tr_idx) / args.bs))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, (steps - s) / steps))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best, best_state, hist = -np.inf, None, []
    for ep in range(args.epochs):
        model.train(); tot = 0.0
        for x, c in batches(enc, C, tr_idx, args.bs, tok, device, True, rng):
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                p, a = model(**x)
            loss = loss_fn(obj, p, a, c, mean_n)
            opt.zero_grad(); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); tot += loss.item() * len(c)
        pd_, _ = predict(model, enc, C, dev_idx, args.bs * 2, tok, device)
        dev_ll = count_ll(C[dev_idx], pd_)
        hist.append({"epoch": ep + 1, "train_loss": tot / len(tr_idx), "dev_count_ll": dev_ll})
        print(f"  [{obj} seed={seed}] epoch {ep+1} train_loss={tot/len(tr_idx):.4f} dev_count_ll={dev_ll:.4f}", flush=True)
        if dev_ll > best:
            best = dev_ll; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    p, a = predict(model, enc, C, ev_idx, args.bs * 2, tok, device)
    Cev = C[ev_idx]; r = evaluate(Cev, p, a)
    if a is None:   # global concentration fit on the inner dev set, for the DM log-likelihood
        from metrics import fit_global_concentration
        pdv, _ = predict(model, enc, C, dev_idx, args.bs * 2, tok, device)
        s = fit_global_concentration(C[dev_idx], pdv); r |= {"dm_ll": dm_ll(Cev, s * p), "global_s": s}
    os.makedirs("preds", exist_ok=True)
    tag = f"{args.tag}_{obj}_seed{seed}_frac{args.train_frac}"
    np.savez(f"preds/{tag}_{ev_split}.npz", noteId=df.noteId.values[ev_idx].astype(str), C=Cev,
             groups=df.tweetId.values[ev_idx].astype(str), p=p, **({"alpha": a} if a is not None else {}))
    return {"tag": tag, "model": args.model, "frozen": args.frozen, "objective": obj, "seed": seed,
            "train_frac": args.train_frac, "eval_split": ev_split, "best_dev_count_ll": best,
            "history": hist, "metrics": r, "n_train_notes": int(len(tr_idx)),
            "hparams": {k: getattr(args, k) for k in ["lr", "head_lr", "bs", "epochs", "max_len"]}}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="."); ap.add_argument("--split", default="split.csv")
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--objectives", nargs="+", default=["majority_ce", "prop_ce", "weighted_ce", "dirmult"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--frozen", action="store_true", help="freeze encoder; train only the head")
    ap.add_argument("--train_frac", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--eval_test", action="store_true", help="final report only")
    ap.add_argument("--out", default="results_gpu.json"); ap.add_argument("--tag", default=None)
    ap.add_argument("--cn_counts", default=None, help="path to notes_counts.parquet (large dataset)")
    ap.add_argument("--max_train_posts", type=int, default=None)
    ap.add_argument("--tiny_test", action="store_true", help="offline smoke test with a random tiny model")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    if args.cn_counts:
        df = load_cn_counts(args.cn_counts)
        if args.max_train_posts:   # cap training posts to bound runtime (val/test untouched)
            tr = np.array(sorted(df[df.split == "train"].tweetId.unique()))
            keep = set(np.random.default_rng(230).choice(tr, min(args.max_train_posts, len(tr)), replace=False))
            df = df[(df.split != "train") | df.tweetId.isin(keep)].reset_index(drop=True)
        print("CN dataset:", df.groupby("split").size().to_dict())
    else:
        df = load(args.data_dir, args.split).reset_index(drop=True)
    if args.tiny_test:
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors
        from transformers import PreTrainedTokenizerFast, DistilBertConfig, DistilBertModel
        t = Tokenizer(models.WordPiece(unk_token="[UNK]")); t.pre_tokenizer = pre_tokenizers.Whitespace()
        t.train_from_iterator(list(df.post) + list(df.note), trainers.WordPieceTrainer(
            vocab_size=2000, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"]))
        t.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
                                                         special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
        tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="[PAD]", unk_token="[UNK]")
        cfg = DistilBertConfig(vocab_size=2000, dim=64, hidden_dim=128, n_layers=2, n_heads=2)
        args.encoder_fn = lambda: DistilBertModel(cfg)
        df = df[df.groupby("split").cumcount() < 120].reset_index(drop=True)
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        args.encoder_fn = lambda: AutoModel.from_pretrained(args.model)
    args.tag = args.tag or (("cn_" if args.cn_counts else "") + args.model.split("/")[-1] + ("_frozen" if args.frozen else ""))
    enc = tok(list(df.post), list(df.note), truncation=True, max_length=args.max_len)
    enc = {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask")}
    results = json.load(open(args.out)) if os.path.exists(args.out) else []
    for obj in args.objectives:
        for seed in args.seeds:
            t0 = time.time(); r = run(args, df, tok, enc, obj, seed, device); r["runtime_sec"] = time.time() - t0
            results = [x for x in results if x["tag"] != r["tag"]] + [r]
            json.dump(results, open(args.out, "w"), indent=1)
            print(f"{r['tag']}: val count_ll={r['metrics']['count_ll']:.4f}  ({r['runtime_sec']:.0f}s)", flush=True)

if __name__ == "__main__":
    main()
