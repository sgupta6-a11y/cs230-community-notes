"""Linear heads on fixed features, trained with each objective by full-batch L-BFGS."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln, softmax, expit

OBJECTIVES = ["majority_ce", "prop_ce", "weighted_ce", "dirmult"]

def softplus(z):
    return np.logaddexp(0, z)

def _targets(C, objective):
    """Targets T so that softmax objectives are -sum_k T_ik log p_ik."""
    N = C.sum(1, keepdims=True)
    if objective == "majority_ce":
        T = np.zeros_like(C, dtype=float); T[np.arange(len(C)), C.argmax(1)] = 1; return T
    if objective == "prop_ce":
        return C / N
    if objective == "weighted_ce":   # sample-size-weighted CE == multinomial NLL of counts
        return C / N.mean()          # rescaled by the mean count so lambda is comparable
    raise ValueError(objective)

class LinearHead:
    def __init__(self, objective, lam=1e-3, max_iter=500):
        self.objective, self.lam, self.max_iter = objective, lam, max_iter

    def _unpack(self, w, d):
        return w[: d * 3].reshape(d, 3), w[d * 3:]

    def fit(self, X, C):
        n, d = X.shape
        C = C.astype(float)
        lam = self.lam
        if self.objective == "dirmult":
            Cs, Ns = C, C.sum(1); scale = 1.0 / n
            def f(w):
                W, b = self._unpack(w, d)
                Z = X @ W + b; A = softplus(Z) + 1e-4; a0 = A.sum(1)
                ll = gammaln(a0) - gammaln(Ns + a0) + (gammaln(Cs + A) - gammaln(A)).sum(1)
                gA = -(digamma(a0) - digamma(Ns + a0))[:, None] - (digamma(Cs + A) - digamma(A))
                gZ = gA * expit(Z) * scale
                loss = -ll.sum() * scale + lam * (W * W).sum()
                gW = X.T @ gZ + 2 * lam * W
                return loss, np.concatenate([np.asarray(gW).ravel(), gZ.sum(0)])
        else:
            T = _targets(C, self.objective); scale = 1.0 / n
            def f(w):
                W, b = self._unpack(w, d)
                Z = X @ W + b; P = softmax(Z, axis=1)
                loss = -(T * np.log(np.clip(P, 1e-12, 1))).sum() * scale + lam * (W * W).sum()
                gZ = (T.sum(1, keepdims=True) * P - T) * scale
                gW = X.T @ gZ + 2 * lam * W
                return loss, np.concatenate([np.asarray(gW).ravel(), gZ.sum(0)])
        w0 = np.zeros(d * 3 + 3)
        res = minimize(f, w0, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.W, self.b = self._unpack(res.x, d)
        self.converged = bool(res.success)
        return self

    def predict(self, X):
        """Returns (mean distribution p, alpha or None)."""
        Z = X @ self.W + self.b
        if self.objective == "dirmult":
            A = softplus(Z) + 1e-4
            return A / A.sum(1, keepdims=True), A
        return softmax(Z, axis=1), None
