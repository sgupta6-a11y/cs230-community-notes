"""Extra analyses + figure from the CPU run (val split only)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from data import load
from cpu_experiments import featurize, COLS
from metrics import entropy, paired_bootstrap, fit_global_concentration, dm_ll_per_note

r = json.load(open("results_cpu.json")); d = np.load("results_cpu_val_preds.npz", allow_pickle=True)
C, g = d["C"], d["groups"]; N = C.sum(1); H = entropy(C / N[:, None])
extra = {}
extra["prop_ce_vs_prevalence"] = paired_bootstrap(C, d["prop_ce"], d["prevalence"], g)
extra["dirmult_vs_weighted_ce_disputed"] = paired_bootstrap(C, d["dirmult"], d["weighted_ce"], g,
                                                            mask=H >= np.quantile(H, .75))
A0 = d["alpha_dirmult"].sum(1)
extra["alpha0_quantiles"] = np.quantile(A0, [0, .1, .5, .9, 1]).tolist()
# Is disagreement predictable from text at all? ridge on TF-IDF -> observed entropy (notes with >=20 raters)
import sys; df = load(sys.argv[1] if len(sys.argv) > 1 else ".", "split.csv")
tr, va = df[df.split == "train"].reset_index(drop=True), df[df.split == "val"].reset_index(drop=True)
Xtr, (Xva,) = featurize(tr, [va])
Htr = entropy(tr[COLS].values / tr[COLS].values.sum(1, keepdims=True))
best = None
for a in [0.3, 1, 3, 10]:
    pr = Ridge(alpha=a).fit(Xtr, Htr).predict(Xva)
    rho = spearmanr(pr, H).correlation
    best = max(best or (rho, a), (rho, a))
extra["ridge_entropy_spearman(val, best alpha, optimistic)"] = best
# Overdispersion: per-note global-s DM fit by rater-count bin on train
Ctr = tr[COLS].values; prior = Ctr.sum(0) / Ctr.sum()
extra["global_concentration_train"] = fit_global_concentration(Ctr, np.tile(prior, (len(tr), 1)))
extra["frac_val_few_raters"] = float((N <= 8).mean())
json.dump(extra, open("results_cpu_extra.json", "w"), indent=2); print(json.dumps(extra, indent=1))

fig, ax = plt.subplots(1, 2, figsize=(9, 3.1))
lc = r["learning_curves"]; lab = {"prop_ce": "Proportion CE", "weighted_ce": "Count-weighted CE", "dirmult": "Dirichlet-mult. (ours)"}
mk = {"prop_ce": "o", "weighted_ce": "s", "dirmult": "^"}
for k in ["prop_ce", "weighted_ce", "dirmult"]:
    fr = [0.25, 0.5, 1.0]; m = [lc[k][str(f)]["mean"] for f in fr]; s = [lc[k][str(f)]["std"] for f in fr]
    ax[0].errorbar([f * 100 for f in fr], m, yerr=s, marker=mk[k], capsize=3, label=lab[k])
ax[0].axhline(r["models"]["prevalence"]["count_ll"], ls="--", c="gray", label="Prevalence")
ax[0].set_xlabel("% of training posts"); ax[0].set_ylabel("Val. count LL (nats/rating)")
ax[0].set_xticks([25, 50, 100]); ax[0].legend(fontsize=7); ax[0].set_title("(a) Learning curves, TF-IDF head", fontsize=9)
q = np.quantile(A0, np.linspace(0, 1, 6)); b = np.clip(np.searchsorted(q, A0, side="right") - 1, 0, 4)
xs = [np.median(A0[b == i]) for i in range(5)]; ys = [H[b == i].mean() for i in range(5)]
es = [H[b == i].std() / np.sqrt((b == i).sum()) for i in range(5)]
ax[1].errorbar(xs, ys, yerr=es, marker="o", capsize=3)
ax[1].set_xlabel(r"Predicted concentration $\alpha_0$ (quintile median)"); ax[1].set_ylabel("Observed rating entropy")
ax[1].set_title(r"(b) $\alpha_0$ vs. observed disagreement", fontsize=9)
plt.tight_layout(); plt.savefig("fig_tfidf_diagnostics.pdf"); plt.savefig("fig_tfidf_diagnostics.png", dpi=130)
