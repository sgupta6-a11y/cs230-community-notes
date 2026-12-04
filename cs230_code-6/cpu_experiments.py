"""CPU experiments: prevalence baseline + TF-IDF linear heads under four objectives.

Lambda is chosen by 5-fold post-grouped CV on the training split (by the primary metric);
the validation split is used only for the reported numbers. Test is never touched.
"""
import json, argparse, time
import numpy as np, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from data import load
from linear_models import LinearHead, OBJECTIVES
from metrics import evaluate, count_ll, fit_global_concentration, paired_bootstrap, dm_ll

COLS = ["n_helpful", "n_somewhat", "n_not"]
LAMS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]

def featurize(tr, others):
    vp = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    vn = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xtr = sp.hstack([vp.fit_transform(tr.post), vn.fit_transform(tr.note)]).tocsr()
    return Xtr, [sp.hstack([vp.transform(o.post), vn.transform(o.note)]).tocsr() for o in others]

def cv_select(tr, obj, folds=5):
    C = tr[COLS].values; g = tr.tweetId.values
    scores, oof = {}, {}
    for lam in LAMS:
        P = np.zeros((len(tr), 3))
        for a, b in GroupKFold(folds).split(tr, groups=g):
            Xa, (Xb,) = featurize(tr.iloc[a], [tr.iloc[b]])
            P[b] = LinearHead(obj, lam).fit(Xa, C[a]).predict(Xb)[0]
        scores[lam] = count_ll(C, P); oof[lam] = P
    best = max(scores, key=scores.get)
    return best, scores, oof[best]

def main(data_dir, split_csv, out):
    t0 = time.time()
    df = load(data_dir, split_csv)
    tr, va = df[df.split == "train"].reset_index(drop=True), df[df.split == "val"].reset_index(drop=True)
    Ctr, Cva, gva = tr[COLS].values, va[COLS].values, va.tweetId.values
    res = {"split_sizes": {s: {"notes": int((df.split == s).sum()), "posts": int(df[df.split == s].tweetId.nunique()),
                               "ratings": int(df[df.split == s][COLS].values.sum())} for s in ["train", "val", "test"]},
           "models": {}, "cv": {}}
    preds = {}
    prior = Ctr.sum(0) / Ctr.sum()
    p = np.tile(prior, (len(va), 1)); s = fit_global_concentration(Ctr, np.tile(prior, (len(tr), 1)))
    preds["prevalence"] = p
    res["models"]["prevalence"] = evaluate(Cva, p) | {"dm_ll": dm_ll(Cva, s * p), "global_s": s}
    Xtr, (Xva,) = featurize(tr, [va])
    res["n_features"] = int(Xtr.shape[1])
    for obj in OBJECTIVES:
        lam, scores, oof = cv_select(tr, obj)
        res["cv"][obj] = {"best_lambda": lam, "cv_count_ll": scores}
        m = LinearHead(obj, lam).fit(Xtr, Ctr)
        p, A = m.predict(Xva); preds[obj] = p
        r = evaluate(Cva, p, A)
        if A is None:
            s = fit_global_concentration(Ctr, oof); r |= {"dm_ll": dm_ll(Cva, s * p), "global_s": s}
        else:
            preds["alpha_dirmult"] = A
        res["models"][f"tfidf_{obj}"] = r | {"converged": m.converged}
        print(obj, lam, round(r["count_ll"], 4), flush=True)
    # paired bootstrap vs the proportion-CE baseline (overall, disputed)
    from metrics import disputed_mask
    dm = disputed_mask(Cva); res["bootstrap_vs_prop_ce"] = {}
    for k in ["weighted_ce", "dirmult", "majority_ce"]:
        res["bootstrap_vs_prop_ce"][k] = {
            "all": paired_bootstrap(Cva, preds[k], preds["prop_ce"], gva),
            "disputed": paired_bootstrap(Cva, preds[k], preds["prop_ce"], gva, mask=dm),
            "few_raters": paired_bootstrap(Cva, preds[k], preds["prop_ce"], gva, mask=Cva.sum(1) <= 8)}
    # learning curves: subsample training posts, lambda fixed at the CV choice
    lc = {}
    posts = np.array(sorted(tr.tweetId.unique()))
    for frac in [0.25, 0.5, 1.0]:
        for obj in ["prop_ce", "weighted_ce", "dirmult"]:
            vals = []
            for seed in ([0] if frac == 1.0 else [0, 1, 2]):
                keep = np.random.default_rng(seed).choice(posts, int(round(frac * len(posts))), replace=False)
                sub = tr[tr.tweetId.isin(keep)]
                Xs, (Xv,) = featurize(sub, [va])
                p, _ = LinearHead(obj, res["cv"][obj]["best_lambda"]).fit(Xs, sub[COLS].values).predict(Xv)
                vals.append(count_ll(Cva, p))
            lc.setdefault(obj, {})[str(frac)] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "runs": vals}
    res["learning_curves"] = lc
    np.savez(out.replace(".json", "_val_preds.npz"), noteId=va.noteId.values, C=Cva, groups=gva,
             **{k: v for k, v in preds.items()})
    res["runtime_sec"] = time.time() - t0
    json.dump(res, open(out, "w"), indent=2)
    print(json.dumps(res["models"], indent=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="."); ap.add_argument("--split", default="split.csv")
    ap.add_argument("--out", default="results_cpu.json")
    a = ap.parse_args(); main(a.data_dir, a.split, a.out)
