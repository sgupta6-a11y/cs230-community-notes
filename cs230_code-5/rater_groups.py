"""Rater-group Dirichlet-multinomial experiment (CPU; runs on Colab's CPU runtime).

1. Rater factors from TRAINING-split ratings only: ratings coded +1/0/-1 (Helpful/Somewhat/Not), centered by
   note and rater means, then a rank-1 truncated SVD (the same one-dimensional structure the platform's bridging
   model uses). Raters with >= --min_ratings training ratings are split into two groups by the sign of the factor.
2. Each note's counts are split by group: n^A, n^B (3 levels each); unassigned raters are dropped here.
3. Models (TF-IDF features, linear DM heads, L2 chosen on an inner dev set of training posts):
     shared  - one alpha(text) used for both groups (fit on stacked group counts)
     group   - separate alpha_A(text), alpha_B(text)
   plus text-free versions (global alpha per group vs. one global alpha).
Reports group-split DM log-likelihood (val/test) with post-grouped bootstrap, within- vs. pooled concentration,
and how well each model predicts the cross-group helpfulness gap.
Usage: python rater_groups.py --cn_dir cn_counts --out results_rater_groups.json
"""
import argparse, json, os, time
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import spearmanr
import pyarrow.parquet as pq
from data import load_cn_counts
from linear_models import LinearHead
from metrics import dm_ll_per_note, fit_global_concentration
from cpu_cn import featurize

def rater_factor(r, train_notes, min_ratings):
    t = r[r.noteId.isin(train_notes)]
    v = 1.0 - t.level.values.astype(float)                      # H=+1, S=0, N=-1
    ni, nid = pd.factorize(t.noteId.values); ri, rid = pd.factorize(t.raterId.values)
    # two-way centering (note mean, then rater mean of residual)
    nm = np.bincount(ni, v) / np.bincount(ni); res = v - nm[ni]
    rm = np.bincount(ri, res) / np.bincount(ri); res = res - rm[ri]
    M = sp.csr_matrix((res, (ri, ni)), shape=(len(rid), len(nid)))
    u, s, vt = svds(M, k=1)
    f = u[:, 0] * s[0]
    cnt = np.bincount(ri)
    g = np.where(cnt >= min_ratings, np.where(f > 0, 0, 1), -1)
    return pd.Series(g, index=rid), {"raters": int(len(rid)), "assigned": int((g >= 0).sum()),
                                     "group_sizes": [int((g == 0).sum()), int((g == 1).sum())], "singular_value": float(s[0])}

def boot(da, w, gr, B=2000):
    ug, inv = np.unique(gr, return_inverse=True); G = len(ug)
    dd, dn = np.bincount(inv, da, G), np.bincount(inv, w, G)
    idx = np.random.default_rng(0).integers(0, G, (B, G)); d = dd[idx].sum(1) / dn[idx].sum(1)
    return [float(dd.sum() / dn.sum()), float(np.quantile(d, .025)), float(np.quantile(d, .975))]

def main(a):
    t0 = time.time()
    df = load_cn_counts(os.path.join(a.cn_dir, "notes_counts.parquet"))
    df["nid"] = df.noteId.astype("int64")
    r = pq.read_table(os.path.join(a.cn_dir, "ratings.parquet"), columns=["noteId", "raterId", "level"]).to_pandas()
    groups, info = rater_factor(r, set(df[df.split == "train"].nid), a.min_ratings)
    print("rater factor:", info, f"({time.time()-t0:.0f}s)", flush=True)
    r["g"] = r.raterId.map(groups).fillna(-1).astype(int)
    r = r[r.g >= 0]
    gc = r.groupby(["noteId", "g", "level"]).size().unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
    gc = gc.unstack("g", fill_value=0)              # columns (level, g)
    nA = np.zeros((len(df), 3)); nB = np.zeros((len(df), 3))
    pos = pd.Series(np.arange(len(df)), index=df.nid.values)
    rows = pos.reindex(gc.index).values; ok = ~np.isnan(rows); rows = rows[ok].astype(int)
    for lvl in range(3):
        nA[rows, lvl] = gc[(lvl, 0)].values[ok] if (lvl, 0) in gc.columns else 0
        nB[rows, lvl] = gc[(lvl, 1)].values[ok] if (lvl, 1) in gc.columns else 0
    keep = (nA.sum(1) >= a.min_group) & (nB.sum(1) >= a.min_group)
    df, nA, nB = df[keep].reset_index(drop=True), nA[keep], nB[keep]
    print("notes with >= %d ratings from each group:" % a.min_group, df.groupby("split").size().to_dict(), flush=True)
    res = {"rater_factor": info, "notes": df.groupby("split").size().to_dict(), "min_group": a.min_group}
    # cross-group gap: does group A rate the note Helpful more often than group B?
    gap = nA[:, 0] / nA.sum(1) - nB[:, 0] / nB.sum(1)
    res["observed_gap_sd"] = float(gap.std()); res["share_notes_gap_gt_0.3"] = float((np.abs(gap) > 0.3).mean())
    # concentration: pooled vs within-group (text-free)
    pooled = nA + nB; prior = pooled.sum(0) / pooled.sum()
    res["alpha0_pooled"] = fit_global_concentration(pooled, np.tile(prior, (len(df), 1)))
    pA = nA.sum(0) / nA.sum(); pB = nB.sum(0) / nB.sum()
    res["alpha0_within_A"] = fit_global_concentration(nA, np.tile(pA, (len(df), 1)))
    res["alpha0_within_B"] = fit_global_concentration(nB, np.tile(pB, (len(df), 1)))
    res["group_shares"] = {"A": pA.tolist(), "B": pB.tolist()}
    print({k: res[k] for k in ["alpha0_pooled", "alpha0_within_A", "alpha0_within_B", "group_shares"]}, flush=True)
    # splits
    tr = np.where(df.split == "train")[0]
    posts = np.array(sorted(df.tweetId.values[tr].astype(str))); posts = np.unique(posts)
    rng = np.random.default_rng(230); rng.shuffle(posts); dev_posts = set(posts[: int(round(0.15 * len(posts)))])
    is_dev = df.tweetId.astype(str).isin(dev_posts).values
    fit = tr[~is_dev[tr]]; dev = tr[is_dev[tr]]
    if a.max_fit_notes and len(fit) > a.max_fit_notes:
        fit = np.random.default_rng(0).choice(fit, a.max_fit_notes, replace=False)
    ev = {s: np.where(df.split == s)[0] for s in ["val", "test"]}
    Xf, (Xd, Xv, Xt) = featurize(df.iloc[fit], [df.iloc[dev], df.iloc[ev["val"]], df.iloc[ev["test"]]])
    Xe = {"val": Xv, "test": Xt}
    def fit_dm(X, C, Xdev, Cdev):
        best = None
        for lam in a.lams:
            m = LinearHead("dirmult", lam, max_iter=a.max_iter).fit(X, C)
            sc = dm_ll_per_note(Cdev, m.predict(Xdev)[1]).sum()
            if best is None or sc > best[0]: best = (sc, lam, m)
        return best[2], best[1]
    # shared: stack both groups' counts with duplicated features
    Xs = sp.vstack([Xf, Xf]).tocsr(); Cs = np.vstack([nA[fit], nB[fit]])
    Xds = sp.vstack([Xd, Xd]).tocsr(); Cds = np.vstack([nA[dev], nB[dev]])
    m_sh, l_sh = fit_dm(Xs, Cs, Xds, Cds); print("shared fit", l_sh, f"({time.time()-t0:.0f}s)", flush=True)
    m_A, l_A = fit_dm(Xf, nA[fit], Xd, nA[dev]); m_B, l_B = fit_dm(Xf, nB[fit], Xd, nB[dev])
    print("group fits", l_A, l_B, f"({time.time()-t0:.0f}s)", flush=True)
    sA = fit_global_concentration(nA[fit], np.tile(pA, (len(fit), 1))); sB = fit_global_concentration(nB[fit], np.tile(pB, (len(fit), 1)))
    s0 = fit_global_concentration(np.vstack([nA[fit], nB[fit]]), np.tile(prior, (2 * len(fit), 1)))
    res["lambda"] = {"shared": l_sh, "A": l_A, "B": l_B}
    for s, idx in ev.items():
        X = Xe[s]; CA, CB = nA[idx], nB[idx]; w = CA.sum(1) + CB.sum(1); gr = df.tweetId.values[idx].astype(str)
        aS = m_sh.predict(X)[1]; aA = m_A.predict(X)[1]; aB = m_B.predict(X)[1]
        ll = {"global_shared": dm_ll_per_note(CA, np.tile(s0 * prior, (len(idx), 1))) + dm_ll_per_note(CB, np.tile(s0 * prior, (len(idx), 1))),
              "global_group": dm_ll_per_note(CA, np.tile(sA * pA, (len(idx), 1))) + dm_ll_per_note(CB, np.tile(sB * pB, (len(idx), 1))),
              "text_shared": dm_ll_per_note(CA, aS) + dm_ll_per_note(CB, aS),
              "text_group": dm_ll_per_note(CA, aA) + dm_ll_per_note(CB, aB)}
        out = {k: float(v.sum() / w.sum()) for k, v in ll.items()}
        out["boot_text_group_vs_text_shared"] = boot(ll["text_group"] - ll["text_shared"], w, gr)
        out["boot_global_group_vs_global_shared"] = boot(ll["global_group"] - ll["global_shared"], w, gr)
        out["boot_text_group_vs_global_group"] = boot(ll["text_group"] - ll["global_group"], w, gr)
        pg = aA[:, 0] / aA.sum(1) - aB[:, 0] / aB.sum(1)
        og = CA[:, 0] / CA.sum(1) - CB[:, 0] / CB.sum(1)
        out["gap_spearman_text_group"] = float(spearmanr(pg, og).correlation)
        big = np.abs(og) > 0.3
        if big.any() and (~big).any():
            from sklearn.metrics import roc_auc_score
            out["auc_detect_split_notes(|gap|>0.3)"] = float(roc_auc_score(big, np.abs(pg)))
        res[s] = out
        print(s, json.dumps({k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v]) for k, v in out.items()}), flush=True)
    res["runtime_sec"] = time.time() - t0
    json.dump(res, open(a.out, "w"), indent=1); print("saved", a.out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cn_dir", default="cn_counts"); ap.add_argument("--out", default="results_rater_groups.json")
    ap.add_argument("--min_ratings", type=int, default=10, help="training ratings needed to assign a rater to a group")
    ap.add_argument("--min_group", type=int, default=5, help="ratings needed from each group for a note to be used")
    ap.add_argument("--max_fit_notes", type=int, default=40000)
    ap.add_argument("--lams", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2]); ap.add_argument("--max_iter", type=int, default=300)
    main(ap.parse_args())
