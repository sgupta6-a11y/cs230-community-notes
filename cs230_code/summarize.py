"""Summarize results_gpu.json + preds/: mean +- std over seeds, and paired post-grouped
bootstrap vs proportion CE using per-note log-likelihoods averaged over seeds."""
import json, glob, sys, numpy as np
from collections import defaultdict
from metrics import count_ll_per_note, disputed_mask

IN = sys.argv[1] if len(sys.argv) > 1 else "results_gpu.json"
OUT = IN.replace("results", "summary") if "results" in IN else IN.replace(".json", "_summary.json")
res = json.load(open(IN))
groups = defaultdict(list)
for r in res: groups[(r["model"], r["frozen"], r["train_frac"], r["objective"])].append(r)
summary = {}
for k, rs in sorted(groups.items()):
    keys = rs[0]["metrics"].keys()
    summary["|".join(map(str, k))] = {m: (float(np.mean([r["metrics"][m] for r in rs])),
                                          float(np.std([r["metrics"][m] for r in rs])), len(rs)) for m in keys}

def per_note(tag_glob):
    fs = sorted(glob.glob(tag_glob))
    if not fs: return None
    ds = [np.load(f, allow_pickle=True) for f in fs]
    ll = np.mean([count_ll_per_note(d["C"], d["p"]) for d in ds], 0)
    return ll, ds[0]["C"], ds[0]["groups"]

def boot(la, lb, C, g, mask, B=2000):
    la, lb, C, g = la[mask], lb[mask], C[mask], g[mask]
    ug, inv = np.unique(g, return_inverse=True); G = len(ug)
    dd, dn = np.bincount(inv, la - lb, G), np.bincount(inv, C.sum(1), G)
    idx = np.random.default_rng(0).integers(0, G, (B, G)); d = dd[idx].sum(1) / dn[idx].sum(1)
    return float(dd.sum() / dn.sum()), float(np.quantile(d, .025)), float(np.quantile(d, .975))

boots = {}
for f in sorted({r["tag"].rsplit("_seed", 1)[0].replace("_" + r["objective"], "") + "|" + str(r["train_frac"]) for r in res}):
    tag, frac = f.split("|")
    base = per_note(f"preds/{tag}_prop_ce_seed*_frac{frac}_val.npz")
    if base is None: continue
    for obj in ["weighted_ce", "dirmult", "dirmult_sep", "majority_ce"]:
        o = per_note(f"preds/{tag}_{obj}_seed*_frac{frac}_val.npz")
        if o is None: continue
        C, g = base[1], base[2]; N = C.sum(1)
        boots[f"{tag}|{frac}|{obj}_vs_prop_ce"] = {
            "all": boot(o[0], base[0], C, g, np.ones(len(C), bool)),
            "disputed": boot(o[0], base[0], C, g, disputed_mask(C)),
            "few_raters": boot(o[0], base[0], C, g, N <= 8)}
json.dump({"summary": summary, "bootstrap": boots}, open(OUT, "w"), indent=1)
for k, v in summary.items():
    print(f"{k:60s} count_ll={v['count_ll'][0]:.4f}±{v['count_ll'][1]:.4f} (n={v['count_ll'][2]})  disputed={v['count_ll_disputed'][0]:.4f}")
for k, v in boots.items(): print(k, {a: tuple(round(x, 4) for x in b) for a, b in v.items()})
