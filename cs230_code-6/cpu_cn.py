"""CPU experiments on the large dataset (notes_counts.parquet + ratings.parquet):
(1) prevalence and TF-IDF heads under each objective (lambda chosen on an inner dev set of
    training posts; reported on CommunityNotes' val split);
(2) early triage: predict a note's remaining ratings from its text and its first k ratings,
    using the Dirichlet-multinomial posterior predictive with a text-based prior.
Usage: python cpu_cn.py --cn_dir cn_counts --out results_cn_cpu.json
"""
import argparse, json, os, time
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.special import gammaln
from sklearn.feature_extraction.text import TfidfVectorizer
from data import load_cn_counts
from linear_models import LinearHead, OBJECTIVES
from metrics import evaluate, count_ll, dm_ll, fit_global_concentration, paired_bootstrap, disputed_mask

COLS = ["n_helpful", "n_somewhat", "n_not"]

def featurize(tr, others, max_features=50000):
    vp = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=max_features, sublinear_tf=True)
    vn = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=max_features, sublinear_tf=True)
    X = sp.hstack([vp.fit_transform(tr.post), vn.fit_transform(tr.note)]).tocsr()
    return X, [sp.hstack([vp.transform(o.post), vn.transform(o.note)]).tocsr() for o in others]

def dm_ll_notes(n, a):
    N, a0 = n.sum(1), a.sum(1)
    return gammaln(a0) - gammaln(N + a0) + (gammaln(n + a) - gammaln(a)).sum(1)

def boot_notes(la, lb, w, groups, B=2000):
    ug, inv = np.unique(groups, return_inverse=True); G = len(ug)
    dd, dn = np.bincount(inv, la - lb, G), np.bincount(inv, w, G)
    idx = np.random.default_rng(0).integers(0, G, (B, G)); d = dd[idx].sum(1) / dn[idx].sum(1)
    return float(dd.sum() / dn.sum()), float(np.quantile(d, .025)), float(np.quantile(d, .975))

def main(a):
    t0 = time.time()
    df = load_cn_counts(os.path.join(a.cn_dir, "notes_counts.parquet"))
    tr_all, va = df[df.split == "train"], df[df.split == "val"].reset_index(drop=True)
    posts = np.array(sorted(tr_all.tweetId.unique())); rng = np.random.default_rng(230); rng.shuffle(posts)
    dev_posts = set(posts[: int(round(0.15 * len(posts)))])
    fit, dev = tr_all[~tr_all.tweetId.isin(dev_posts)].reset_index(drop=True), tr_all[tr_all.tweetId.isin(dev_posts)].reset_index(drop=True)
    if a.max_fit_notes and len(fit) > a.max_fit_notes:
        fit = fit.sample(a.max_fit_notes, random_state=0).reset_index(drop=True)
    Cf, Cd, Cv, gv = fit[COLS].values, dev[COLS].values, va[COLS].values, va.tweetId.values
    res = {"sizes": {s: {"notes": int((df.split == s).sum()), "posts": int(df[df.split == s].tweetId.nunique()),
                         "ratings": int(df[df.split == s][COLS].values.sum())} for s in ["train", "val", "test"]},
           "fit_notes": len(fit), "dev_notes": len(dev), "models": {}, "lambda": {}}
    N_all = df[COLS].values.sum(1)
    res["raters_per_note"] = {"median": float(np.median(N_all)), "mean": float(N_all.mean()), "max": int(N_all.max())}
    prior = Cf.sum(0) / Cf.sum(); s_glob = fit_global_concentration(Cf, np.tile(prior, (len(fit), 1)))
    res["global_concentration"] = s_glob
    preds = {"prevalence": np.tile(prior, (len(va), 1))}
    res["models"]["prevalence"] = evaluate(Cv, preds["prevalence"]) | {"dm_ll": dm_ll(Cv, s_glob * preds["prevalence"])}
    Xf, (Xd, Xv) = featurize(fit, [dev, va]); res["n_features"] = int(Xf.shape[1])
    alpha_v = None
    for obj in OBJECTIVES:
        best = None
        for lam in a.lams:
            m = LinearHead(obj, lam, max_iter=a.max_iter).fit(Xf, Cf)
            sc = count_ll(Cd, m.predict(Xd)[0])
            if best is None or sc > best[0]: best = (sc, lam, m)
        _, lam, m = best; res["lambda"][obj] = lam
        p, A = m.predict(Xv); preds[obj] = p
        r = evaluate(Cv, p, A)
        if A is None:
            s = fit_global_concentration(Cd, m.predict(Xd)[0]); r |= {"dm_ll": dm_ll(Cv, s * p), "global_s": s}
            if obj == "prop_ce": s_prop = s
        else:
            alpha_v = A
        res["models"][f"tfidf_{obj}"] = r
        print(f"{obj:12s} lambda={lam:g} val count_ll={r['count_ll']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    dmask = disputed_mask(Cv)
    res["bootstrap_vs_prop_ce"] = {k: {"all": paired_bootstrap(Cv, preds[k], preds["prop_ce"], gv),
                                       "disputed": paired_bootstrap(Cv, preds[k], preds["prop_ce"], gv, mask=dmask),
                                       "few_raters": paired_bootstrap(Cv, preds[k], preds["prop_ce"], gv, mask=Cv.sum(1) <= 8)}
                                   for k in ["prevalence", "majority_ce", "weighted_ce", "dirmult"]}
    # ---- early triage on val notes: chronological ratings
    import pyarrow.parquet as pq
    ids = va.noteId.astype("int64").values
    r = pq.read_table(os.path.join(a.cn_dir, "ratings.parquet"), filters=[("noteId", "in", list(map(int, ids)))]).to_pandas()
    r = r.sort_values(["noteId", "createdAtMillis"], kind="stable")
    r["rank"] = r.groupby("noteId").cumcount()
    pos = {n: i for i, n in enumerate(ids)}; row = r.noteId.map(pos).values
    priors = {"global prior": s_glob * preds["prevalence"], "TF-IDF prop-CE mean x s": s_prop * preds["prop_ce"],
              "TF-IDF DM alpha(text)": alpha_v}
    tri = {}
    for k in a.ks:
        E = np.zeros((len(va), 3)); L = np.zeros((len(va), 3))
        early = r["rank"].values < k
        np.add.at(E, (row[early], r.level.values[early]), 1); np.add.at(L, (row[~early], r.level.values[~early]), 1)
        m = L.sum(1) > 0
        out = {"notes": int(m.sum())}
        lls = {name: dm_ll_notes(L[m], A[m] + E[m]) for name, A in priors.items()}
        for name, ll in lls.items(): out[name] = float(ll.sum() / L[m].sum())
        if k > 0:
            sm = (E[m] + 0.5) / (E[m] + 0.5).sum(1, keepdims=True)
            out["early shares only"] = float((L[m] * np.log(sm)).sum() / L[m].sum())
        out["text DM prior vs global prior"] = boot_notes(lls["TF-IDF DM alpha(text)"], lls["global prior"], L[m].sum(1), gv[m])
        tri[str(k)] = out
        print("k =", k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in out.items()}, flush=True)
    res["early_triage"] = tri
    res["runtime_sec"] = time.time() - t0
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: round(v["count_ll"], 4) for k, v in res["models"].items()}, indent=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cn_dir", default="cn_counts"); ap.add_argument("--out", default="results_cn_cpu.json")
    ap.add_argument("--lams", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2])
    ap.add_argument("--max_iter", type=int, default=300)
    ap.add_argument("--max_fit_notes", type=int, default=None)
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 1, 3, 5])
    main(ap.parse_args())
