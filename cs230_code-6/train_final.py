"""Final-report experiments (GPU). Extends train.py with:
  objectives  hybrid  = DM likelihood + proportion CE on the mean (separate-concentration head)
              triage  = DM posterior predictive of a note's later ratings given its first k (k sampled per example)
  evaluation  alpha0 recalibration (one scalar fit on the inner dev set), early-triage log-likelihood at
              k in {0,1,3,5}, optional test-split evaluation (--also_test), per-note arrays for bootstrapping
  transfer    --save_model / --init_from (encoder weights), --epochs 0 for zero-shot evaluation,
              --calibrate (3-class affine recalibration of log-probabilities fit on the target training split)
  data        --cn_counts (large dataset), Birdwatch (default), or --cn_binary_dir (CommunityNotes binary labels)
Selection (epochs, hyperparameters) uses only the inner dev set (15% of training posts).
"""
import argparse, json, os, time, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy.special import gammaln
from scipy.optimize import minimize
from data import load, load_cn_counts, clean
from metrics import evaluate, count_ll, dm_ll, fit_global_concentration, count_ll_per_note, dm_ll_per_note

COLS = ["n_helpful", "n_somewhat", "n_not"]
DIRICHLET = {"dirmult", "dirmult_sep", "hybrid", "triage"}
SEPARATE = {"dirmult_sep", "hybrid", "triage"}
KS = [0, 1, 3, 5]

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

class Net(nn.Module):
    def __init__(self, encoder, obj, frozen, dropout, n_aux=0):
        super().__init__()
        self.aux = nn.Linear(encoder.config.hidden_size, n_aux) if n_aux else None; self._aux = None
        self.enc, self.dirichlet, self.separate = encoder, obj in DIRICHLET, obj in SEPARATE
        if frozen:
            for p in self.enc.parameters(): p.requires_grad = False
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(encoder.config.hidden_size, 4 if self.separate else 3)
    def forward(self, **x):
        h = self.enc(**x).last_hidden_state[:, 0]
        z = self.head(self.drop(h)).float()
        if self.aux is not None: self._aux = self.aux(self.drop(h)).float()
        if self.separate:
            a = F.softmax(z[:, :3], 1) * (F.softplus(z[:, 3:]) + 1e-2)
            return a / a.sum(1, keepdim=True), a
        if self.dirichlet:
            a = F.softplus(z) + 1e-4
            return a / a.sum(1, keepdim=True), a
        return F.softmax(z, 1), None

def dm_ll_t(n, a):
    a0, N = a.sum(1), n.sum(1)
    return torch.lgamma(a0) - torch.lgamma(N + a0) + (torch.lgamma(n + a) - torch.lgamma(a)).sum(1)

def loss_fn(obj, p, a, c, mean_n, early=None, beta=1.0):
    n = c.sum(1, keepdim=True); logp = torch.log(p.clamp_min(1e-12))
    prop = -((c / n) * logp).sum(1).mean()
    if obj == "majority_ce": return F.nll_loss(logp, c.argmax(1))
    if obj in ("prop_ce", "binary_mt"): return prop
    if obj == "weighted_ce": return -(c * logp).sum(1).mean() / mean_n
    if obj in ("dirmult", "dirmult_sep"): return -dm_ll_t(c, a).mean() / mean_n
    if obj == "hybrid": return -dm_ll_t(c, a).mean() / mean_n + beta * prop
    if obj == "triage":   # later ratings given the first k, k sampled per example
        return -dm_ll_t(c - early, a + early).mean() / mean_n
    raise ValueError(obj)

def early_counts(seq_rows, k):
    """seq_rows: (B,K) int8 levels (-1 pad); k: (B,) ints. Returns (B,3) counts of the first k ratings."""
    B, K = seq_rows.shape
    mask = np.arange(K)[None, :] < k[:, None]
    E = np.zeros((B, 3), np.float32)
    for lvl in range(3): E[:, lvl] = ((seq_rows == lvl) & mask).sum(1)
    return E

def batches(enc, C, idx, bs, tok, device, shuffle, rng=None):
    idx = np.array(idx)
    if shuffle: rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        x = tok.pad({k: [enc[k][j] for j in b] for k in enc}, return_tensors="pt")
        yield b, {k: v.to(device) for k, v in x.items()}, torch.tensor(C[b], dtype=torch.float32, device=device)

@torch.no_grad()
def predict(model, enc, C, idx, bs, tok, device):
    model.eval(); P, A = [], []
    for _, x, _ in batches(enc, C, idx, bs, tok, device, False):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            p, a = model(**x)
        P.append(p.float().cpu().numpy()); A.append(None if a is None else a.float().cpu().numpy())
    return np.concatenate(P), (None if A[0] is None else np.concatenate(A))

def fit_scale(C, A):
    """Scalar c maximizing the DM likelihood of alpha*c (mean unchanged): alpha0 recalibration."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 300))
    lls = [dm_ll_per_note(C, c * A).sum() for c in grid]
    return float(grid[int(np.argmax(lls))])

def fit_affine(C, P):
    """3-class affine recalibration softmax(w*log p + b), fit by maximizing count LL (for transfer)."""
    L = np.log(np.clip(P, 1e-9, 1))
    def f(th):
        w, b = th[:3], th[3:]; Z = L * w + b; Z -= Z.max(1, keepdims=True)
        lq = Z - np.log(np.exp(Z).sum(1, keepdims=True)); return -(C * lq).sum() / C.sum()
    th = minimize(f, np.r_[np.ones(3), np.zeros(3)], method="L-BFGS-B").x
    return th
def apply_affine(th, P):
    Z = np.log(np.clip(P, 1e-9, 1)) * th[:3] + th[3:]; Z -= Z.max(1, keepdims=True)
    Q = np.exp(Z); return Q / Q.sum(1, keepdims=True)

def triage_eval(C, A, seq):
    """Per-note log-likelihood of later ratings given the first k, for each k (notes with ratings left)."""
    out = {}
    for k in KS:
        E = early_counts(seq, np.full(len(C), k)); L = C - E; m = L.sum(1) > 0
        ll = np.where(m, dm_ll_per_note(np.where(m[:, None], L, 0), A + E), 0.0)
        out[k] = (ll, np.where(m, L.sum(1), 0.0))
    return out

def run(args, df, tok, enc, seq, obj, seed, device):
    set_seed(seed); rng = np.random.default_rng(seed)
    C = df[COLS].values.astype(np.float64)
    tr_posts = np.array(sorted(df[df.split == "train"].tweetId.unique()))
    np.random.default_rng(230).shuffle(tr_posts)
    dev_posts = set(tr_posts[: int(round(0.15 * len(tr_posts)))])
    fit_posts = [p for p in tr_posts if p not in dev_posts]
    if args.train_frac < 1:
        fit_posts = list(rng.choice(fit_posts, int(round(args.train_frac * len(fit_posts))), replace=False))
    tr_idx = np.where(df.tweetId.isin(set(fit_posts)))[0]; dev_idx = np.where(df.tweetId.isin(dev_posts))[0]
    mean_n = float(C[tr_idx].sum(1).mean())
    n_aux = args.reason_targets.shape[1] if (obj == "binary_mt") else 0
    model = Net(args.encoder_fn(), obj, args.frozen, args.dropout, n_aux).to(device)
    if args.init_from:
        sd = torch.load(args.init_from, map_location="cpu")
        keep = {k: v for k, v in sd.items() if k.startswith("enc.") or (args.init_head and k.startswith("head.")
                and v.shape == model.state_dict()[k].shape)}
        print("  init_from:", args.init_from, "loaded", len(keep), "tensors", flush=True)
        model.load_state_dict(keep, strict=False)
    groups = [{"params": list(model.head.parameters()), "lr": args.head_lr}]
    enc_params = [p for p in model.enc.parameters() if p.requires_grad]
    if enc_params: groups.append({"params": enc_params, "lr": args.lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = max(1, args.epochs * int(np.ceil(len(tr_idx) / args.bs)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, (steps - s) / steps))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best, best_state, hist = -np.inf, None, []
    for ep in range(args.epochs):
        model.train(); tot = 0.0
        for b, x, c in batches(enc, C, tr_idx, args.bs, tok, device, True, rng):
            early = None
            if obj == "triage":
                N = C[b].sum(1).astype(int)
                k = np.minimum(rng.choice(KS, size=len(b)), N - 1)
                early = torch.tensor(early_counts(seq[b], k), device=device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                p, a = model(**x)
            loss = loss_fn(obj, p, a, c, mean_n, early, args.beta)
            if obj == "binary_mt":   # multi-task: reason tags as an auxiliary multi-label head
                tgt = torch.tensor(args.reason_targets[b], dtype=torch.float32, device=device)
                loss = loss + args.aux_weight * F.binary_cross_entropy_with_logits(model._aux, tgt)
            opt.zero_grad(); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); tot += loss.item() * len(b)
        pd_, ad_ = predict(model, enc, C, dev_idx, args.bs * 2, tok, device)
        dev_ll = count_ll(C[dev_idx], pd_)
        dev_dm = dm_ll(C[dev_idx], ad_) if ad_ is not None else None
        sel = dev_dm if (args.select == "dm" and ad_ is not None) else dev_ll
        hist.append({"epoch": ep + 1, "train_loss": tot / max(1, len(tr_idx)), "dev_count_ll": dev_ll, "dev_dm_ll": dev_dm})
        print(f"  [{obj} seed={seed}] epoch {ep+1} train_loss={tot/max(1,len(tr_idx)):.4f} dev_count_ll={dev_ll:.4f}"
              + (f" dev_dm_ll={dev_dm:.4f}" if dev_dm is not None else ""), flush=True)
        if sel > best:
            best = sel; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None: model.load_state_dict(best_state)
    tag = f"{args.tag}_{obj}_seed{seed}_frac{args.train_frac}"
    if args.save_model:
        os.makedirs(args.save_model, exist_ok=True); torch.save(model.state_dict(), os.path.join(args.save_model, tag + ".pt"))
    # dev-set fits: global concentration / alpha0 scale / affine calibration
    pdv, adv = predict(model, enc, C, dev_idx, args.bs * 2, tok, device)
    th = None
    if args.calibrate:   # fit on the target training split (transfer setting)
        ptr, _ = predict(model, enc, C, tr_idx, args.bs * 2, tok, device); th = fit_affine(C[tr_idx], ptr)
        pdv = apply_affine(th, pdv)
    if adv is None or th is not None:
        s = fit_global_concentration(C[dev_idx], pdv); scale = None
    else:
        s = None; scale = fit_scale(C[dev_idx], adv)
    out = {"tag": tag, "model": args.model, "frozen": args.frozen, "objective": obj, "seed": seed,
           "train_frac": args.train_frac, "dataset": args.dataset_name, "init_from": args.init_from,
           "best_dev": best, "select": args.select, "history": hist, "n_train_notes": int(len(tr_idx)),
           "global_s": s, "alpha_scale": scale, "affine": None if th is None else th.tolist(),
           "hparams": {k: getattr(args, k) for k in ["lr", "head_lr", "bs", "epochs", "max_len", "dropout", "beta"]}}
    os.makedirs("preds", exist_ok=True)
    for split in (["val", "test"] if args.also_test else ["val"]):
        idx = np.where(df.split == split)[0]
        if len(idx) == 0: continue
        p, a = predict(model, enc, C, idx, args.bs * 2, tok, device)
        if th is not None: p, a = apply_affine(th, p), None
        Ce = C[idx]; r = evaluate(Ce, p, a)
        A = a * scale if a is not None else s * p
        r["dm_ll"] = dm_ll(Ce, a) if a is not None else dm_ll(Ce, A)
        r["dm_ll_cal"] = dm_ll(Ce, A)
        arrays = {"count_ll": count_ll_per_note(Ce, p), "dm_ll_cal": dm_ll_per_note(Ce, A)}
        if seq is not None:
            for k, (ll, w) in triage_eval(Ce, A, seq[idx]).items():
                r[f"triage_ll_k{k}"] = float(ll.sum() / w.sum()); arrays[f"tri_ll_k{k}"] = ll; arrays[f"tri_w_k{k}"] = w
        out["metrics" if split == "val" else "metrics_test"] = r
        np.savez(f"preds/{tag}_{split}.npz", noteId=df.noteId.values[idx].astype(str), C=Ce,
                 groups=df.tweetId.values[idx].astype(str), p=p, **({"alpha": a} if a is not None else {}), **arrays)
    return out

def load_cn_binary(cn_dir, exclude_split):
    rows = []
    for split in ["train", "val", "test"]:
        for line in open(os.path.join(cn_dir, f"dataset_en_{split}.jsonl")):
            r = json.loads(line)
            for i, n in enumerate(r["notes"]):
                y = {"CURRENTLY_RATED_HELPFUL": (1, 0, 0), "CURRENTLY_RATED_NOT_HELPFUL": (0, 0, 1)}.get(n["label"])
                if y: rows.append({"noteId": f"{r['tweetId']}_{i}", "tweetId": str(r["tweetId"]), "post": clean(r["claim"]),
                                   "note": clean(n["text"]), "n_helpful": y[0], "n_somewhat": y[1], "n_not": y[2], "split": split,
                                   "reasons": [t for t in str(n.get("reasons", "")).split(";") if t]})
    df = pd.DataFrame(rows)
    if exclude_split: df = df[~df.tweetId.isin(set(pd.read_csv(exclude_split, dtype=str).tweetId))]
    return df.reset_index(drop=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="."); ap.add_argument("--split", default="split.csv")
    ap.add_argument("--cn_counts", default=None); ap.add_argument("--cn_binary_dir", default=None)
    ap.add_argument("--early_seq", default=None, help="npz from prep_early.py (needed for triage)")
    ap.add_argument("--max_train_posts", type=int, default=None)
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--objectives", nargs="+", default=["prop_ce", "dirmult", "hybrid"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--frozen", action="store_true"); ap.add_argument("--train_frac", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.1); ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--aux_weight", type=float, default=0.5, help="weight of the reason-tag auxiliary loss (binary_mt)")
    ap.add_argument("--select", choices=["count", "dm"], default="count", help="dev metric for epoch selection")
    ap.add_argument("--also_test", action="store_true", help="also evaluate the test split (final runs only)")
    ap.add_argument("--save_model", default=None); ap.add_argument("--init_from", default=None)
    ap.add_argument("--init_head", action="store_true"); ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--out", default="results_final.json"); ap.add_argument("--tag", default=None)
    ap.add_argument("--tiny_test", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "", flush=True)
    if args.cn_counts:
        df = load_cn_counts(args.cn_counts); args.dataset_name = "large"
    elif args.cn_binary_dir:
        df = load_cn_binary(args.cn_binary_dir, args.split); args.dataset_name = "cn_binary"
    else:
        df = load(args.data_dir, args.split).reset_index(drop=True); args.dataset_name = "birdwatch"
    if args.max_train_posts:
        tr = np.array(sorted(df[df.split == "train"].tweetId.unique()))
        keep = set(np.random.default_rng(230).choice(tr, min(args.max_train_posts, len(tr)), replace=False))
        df = df[(df.split != "train") | df.tweetId.isin(keep)].reset_index(drop=True)
    if args.tiny_test:
        df = df[df.groupby("split").cumcount() < 120].reset_index(drop=True)
    seq = None
    if args.early_seq:
        d = np.load(args.early_seq, allow_pickle=True); pos = {n: i for i, n in enumerate(d["noteId"].astype(str))}
        seq = d["seq"][[pos[n] for n in df.noteId.astype(str)]]
    if "binary_mt" in args.objectives:
        if "reasons" not in df: raise SystemExit("binary_mt needs --cn_binary_dir")
        vocab = sorted({t for rs in df[df.split == "train"].reasons for t in rs})
        idx = {t: i for i, t in enumerate(vocab)}
        args.reason_targets = np.zeros((len(df), len(vocab)), np.float32)
        for i, rs in enumerate(df.reasons):
            for t in rs:
                if t in idx: args.reason_targets[i, idx[t]] = 1
        print("reason tags:", len(vocab), flush=True)
    if "triage" in args.objectives and seq is None: raise SystemExit("--early_seq is required for the triage objective")
    print("data:", args.dataset_name, df.groupby("split").size().to_dict(), flush=True)
    if args.tiny_test:
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors
        from transformers import PreTrainedTokenizerFast, DistilBertConfig, DistilBertModel
        t = Tokenizer(models.WordPiece(unk_token="[UNK]")); t.pre_tokenizer = pre_tokenizers.Whitespace()
        t.train_from_iterator(list(df.post) + list(df.note), trainers.WordPieceTrainer(vocab_size=2000, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"]))
        t.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
        tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="[PAD]", unk_token="[UNK]")
        cfg = DistilBertConfig(vocab_size=2000, dim=64, hidden_dim=128, n_layers=2, n_heads=2)
        torch.manual_seed(0); base = DistilBertModel(cfg); state = {k: v.clone() for k, v in base.state_dict().items()}
        def enc_fn():
            m = DistilBertModel(cfg); m.load_state_dict(state); return m
        args.encoder_fn = enc_fn
    else:
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model); args.encoder_fn = lambda: AutoModel.from_pretrained(args.model)
    args.tag = args.tag or f"{args.dataset_name}_{args.model.split('/')[-1]}" + ("_frozen" if args.frozen else "")
    enc = tok(list(df.post), list(df.note), truncation=True, max_length=args.max_len)
    enc = {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask")}
    results = json.load(open(args.out)) if os.path.exists(args.out) else []
    for obj in args.objectives:
        for seed in args.seeds:
            t0 = time.time(); r = run(args, df, tok, enc, seq, obj, seed, device); r["runtime_sec"] = time.time() - t0
            results = [x for x in results if x["tag"] != r["tag"]] + [r]
            json.dump(results, open(args.out, "w"), indent=1)
            m = r["metrics"]
            print(f"{r['tag']}: val count_ll={m['count_ll']:.4f} dm_ll_cal={m['dm_ll_cal']:.4f}"
                  + (f" triage_k1={m['triage_ll_k1']:.4f}" if "triage_ll_k1" in m else "") + f" ({r['runtime_sec']:.0f}s)", flush=True)

if __name__ == "__main__":
    main()
