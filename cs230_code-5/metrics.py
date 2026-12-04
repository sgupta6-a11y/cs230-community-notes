"""Evaluation metrics shared by the CPU (TF-IDF) and GPU (transformer) experiments.

All log-likelihoods are reported in nats per rating (higher is better); the multinomial
coefficient is dropped because it is identical for every model.
"""
import numpy as np
from scipy.special import gammaln

EPS = 1e-12

def entropy(P):
    return -(np.where(P > 0, P * np.log(np.clip(P, EPS, 1)), 0.0)).sum(1)

def count_ll(C, p):
    """Primary metric: log-likelihood of held-out counts under predicted mean p, per rating."""
    return float((C * np.log(np.clip(p, EPS, 1))).sum() / C.sum())

def count_ll_per_note(C, p):
    return (C * np.log(np.clip(p, EPS, 1))).sum(1)

def prop_ce(C, p):
    """Secondary: cross-entropy to vote proportions, averaged over notes (lower is better)."""
    P = C / C.sum(1, keepdims=True)
    return float(-(P * np.log(np.clip(p, EPS, 1))).sum(1).mean())

def dm_ll_per_note(C, alpha):
    """Dirichlet-multinomial log-likelihood per note (without the multinomial coefficient)."""
    N = C.sum(1); a0 = alpha.sum(1)
    return gammaln(a0) - gammaln(N + a0) + (gammaln(C + alpha) - gammaln(alpha)).sum(1)

def dm_ll(C, alpha):
    return float(dm_ll_per_note(C, alpha).sum() / C.sum())

def fit_global_concentration(C, p):
    """For models without a concentration head: alpha = s * p with one s fit by ML."""
    grid = np.exp(np.linspace(np.log(0.1), np.log(1e4), 400))
    lls = [dm_ll_per_note(C, s * p).sum() for s in grid]
    return float(grid[int(np.argmax(lls))])

def disputed_mask(C, q=0.75):
    """Top quartile of observed rating entropy (within the evaluated split)."""
    H = entropy(C / C.sum(1, keepdims=True))
    return H >= np.quantile(H, q)

def paired_bootstrap(C, p_a, p_b, groups, B=2000, seed=0, mask=None):
    """95% CI for count_ll(a) - count_ll(b), resampling post groups."""
    if mask is not None:
        C, p_a, p_b, groups = C[mask], p_a[mask], p_b[mask], groups[mask]
    la, lb, N = count_ll_per_note(C, p_a), count_ll_per_note(C, p_b), C.sum(1)
    ug, inv = np.unique(groups, return_inverse=True)
    G = len(ug)
    da = np.bincount(inv, la - lb, G); dn = np.bincount(inv, N, G)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(B, G))
    diffs = da[idx].sum(1) / dn[idx].sum(1)
    return float(da.sum() / dn.sum()), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))

def evaluate(C, p, alpha=None, groups=None):
    N = C.sum(1)
    out = {"count_ll": count_ll(C, p), "prop_ce": prop_ce(C, p)}
    m = disputed_mask(C); out["count_ll_disputed"] = count_ll(C[m], p[m])
    few, many = N <= 8, N >= 20
    out["count_ll_few_raters(<=8)"] = count_ll(C[few], p[few])
    out["count_ll_many_raters(>=20)"] = count_ll(C[many], p[many])
    if alpha is not None:
        out["dm_ll"] = dm_ll(C, alpha)
        from scipy.stats import spearmanr
        H = entropy(C / N[:, None])
        out["spearman_alpha0_vs_entropy"] = float(spearmanr(alpha.sum(1), H).correlation)
    return out
