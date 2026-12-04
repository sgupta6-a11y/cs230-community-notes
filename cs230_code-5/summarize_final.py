"""Summaries for the final report: seed means/sds and paired post-grouped bootstrap intervals
(vs. the proportion-CE run with the same prefix) for count LL, calibrated DM LL and triage LL.
Usage: python summarize_final.py results_final.json [--split val|test]"""
import json, glob, sys, argparse, numpy as np
from collections import defaultdict

ap = argparse.ArgumentParser(); ap.add_argument("results"); ap.add_argument("--split", default="val")
ap.add_argument("--baseline", default="prop_ce"); a = ap.parse_args()
res = json.load(open(a.results)); key = "metrics" if a.split == "val" else "metrics_test"
groups = defaultdict(list)
for r in res:
    if key in r: groups[(r["tag"].rsplit("_seed", 1)[0], r["train_frac"])].append(r)
def prefix(tagobj, obj): return tagobj[: -len(obj) - 1]
summary = {}
for (to, frac), rs in sorted(groups.items()):
    ms = rs[0][key].keys()
    summary[f"{to}|{frac}"] = {m: [float(np.mean([r[key][m] for r in rs])), float(np.std([r[key][m] for r in rs])), len(rs)]
                               for m in ms if all(m in r[key] for r in rs)}

def per_note(to, frac):
    fs = sorted(glob.glob(f"preds/{to}_seed*_frac{frac}_{a.split}.npz"))
    if not fs: return None
    ds = [np.load(f, allow_pickle=True) for f in fs]
    out = {"C": ds[0]["C"], "groups": ds[0]["groups"].astype(str)}
    for k in ds[0].files:
        if k.startswith(("count_ll", "dm_ll_cal", "tri_ll_", "tri_w_")): out[k] = np.mean([d[k] for d in ds], 0)
    return out

def boot(da, w, g, B=2000):
    ug, inv = np.unique(g, return_inverse=True); G = len(ug)
    dd, dn = np.bincount(inv, da, G), np.bincount(inv, w, G)
    idx = np.random.default_rng(0).integers(0, G, (B, G)); d = dd[idx].sum(1) / dn[idx].sum(1)
    return [float(dd.sum() / dn.sum()), float(np.quantile(d, .025)), float(np.quantile(d, .975))]

boots = {}
for (to, frac), rs in groups.items():
    obj = rs[0]["objective"]
    if obj == a.baseline: continue
    base = per_note(prefix(to, obj) + "_" + a.baseline, frac); cur = per_note(to, frac)
    if base is None or cur is None: continue
    N = cur["C"].sum(1); g = cur["groups"]; b = {}
    b["count_ll"] = boot(cur["count_ll"] - base["count_ll"], N, g)
    b["dm_ll_cal"] = boot(cur["dm_ll_cal"] - base["dm_ll_cal"], N, g)
    for k in [0, 1, 3, 5]:
        if f"tri_ll_k{k}" in cur and f"tri_ll_k{k}" in base:
            b[f"triage_k{k}"] = boot(cur[f"tri_ll_k{k}"] - base[f"tri_ll_k{k}"], cur[f"tri_w_k{k}"], g)
    boots[f"{to}|{frac}|vs_{a.baseline}"] = b
out = a.results.replace(".json", f"_summary_{a.split}.json")
json.dump({"summary": summary, "bootstrap": boots}, open(out, "w"), indent=1)
for k, v in summary.items():
    s = f"{k:60s} count_ll={v['count_ll'][0]:.4f}±{v['count_ll'][1]:.4f} (n={v['count_ll'][2]}) dm_ll_cal={v['dm_ll_cal'][0]:.4f}"
    if "triage_ll_k1" in v: s += f" tri_k1={v['triage_ll_k1'][0]:.4f}"
    print(s)
for k, v in boots.items(): print(k, {m: tuple(round(x, 4) for x in t) for m, t in v.items()})
print("saved", out)
