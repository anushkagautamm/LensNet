"""Windowed drift detectors. Protocol: docs/S2_PROTOCOL.md §4.

A drift alarm means "the incoming data differ from the reference". It is **not** a
measurement of model performance, and nothing here retrains or replaces a model.

* PSI (D0 fixed 0.25 rule, D1 calibrated max-PSI) and per-feature KS + Benjamini-Hochberg (D2):
  feature drift.
* Prediction-mix chi-square (D3) and unknown-rate binomial test (D5): model-output drift.
* Conformal power martingale (D4): novelty-score drift. Nominal false-alarm probability <= 1/threshold
  under exchangeability (Ville's inequality).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

PSI_EPS = 1e-4


# -------------------------------------------------------------- reference --
class FeatureReference:
    """Per-feature decile bins + reference proportions + a sorted reference sample for KS."""

    def fit(self, X: np.ndarray, n_bins: int = 10) -> "FeatureReference":
        X = np.asarray(X, dtype=np.float64)
        self.edges_ = []
        self.ref_props_ = []
        for j in range(X.shape[1]):
            e = np.unique(np.quantile(X[:, j], np.linspace(0, 1, n_bins + 1)[1:-1]))
            self.edges_.append(e)
            self.ref_props_.append(self._props(X[:, j], e))
        self.sample_ = np.sort(X, axis=0)
        return self

    @staticmethod
    def _props(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
        counts = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1)
        return counts / max(len(x), 1)

    def psi(self, W: np.ndarray) -> np.ndarray:
        W = np.asarray(W, dtype=np.float64)
        out = np.empty(W.shape[1])
        for j in range(W.shape[1]):
            p = self.ref_props_[j] + PSI_EPS
            q = self._props(W[:, j], self.edges_[j]) + PSI_EPS
            out[j] = float(np.sum((q - p) * np.log(q / p)))
        return out

    def ks_pvalues(self, W: np.ndarray) -> np.ndarray:
        W = np.asarray(W, dtype=np.float64)
        return np.array([stats.ks_2samp(W[:, j], self.sample_[:, j], method="asymp").pvalue
                         for j in range(W.shape[1])])


def benjamini_hochberg(p: np.ndarray, q: float) -> np.ndarray:
    """Boolean mask of rejected hypotheses at FDR level q."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    passed = p[order] <= q * np.arange(1, m + 1) / m
    k = int(np.max(np.flatnonzero(passed)) + 1) if passed.any() else 0
    rej = np.zeros(m, bool)
    rej[order[:k]] = True
    return rej


def prediction_mix_pvalue(window_pred: np.ndarray, ref_props: np.ndarray) -> float:
    """Chi-square goodness of fit of predicted-class counts; classes with expected < 1 pooled."""
    K = len(ref_props)
    obs = np.bincount(np.asarray(window_pred), minlength=K).astype(float)
    exp = np.asarray(ref_props, float) * obs.sum()
    small = exp < 1.0
    if small.any():
        obs = np.r_[obs[~small], obs[small].sum()]
        exp = np.r_[exp[~small], exp[small].sum()]
        if exp[-1] == 0:
            if obs[-1] > 0:
                return 0.0
            obs, exp = obs[:-1], exp[:-1]
    if len(obs) < 2:
        return 1.0
    exp = exp * obs.sum() / exp.sum()
    return float(stats.chisquare(obs, exp).pvalue)


def unknown_rate_pvalue(n_unknown: int, n: int, ref_rate: float) -> float:
    return float(stats.binomtest(int(n_unknown), int(n), max(float(ref_rate), 1e-12), alternative="greater").pvalue)


# --------------------------------------------------------------- martingale --
class PowerMartingale:
    """Conformal test martingale: M_t = prod eps * p_t^(eps-1), reset after an alarm.

    p-values are smoothed conformal p-values of a score (higher = more unusual) against a
    fixed reference sample.
    """

    def __init__(self, ref_scores: np.ndarray, epsilon: float = 0.92, threshold: float = 100.0, seed: int = 0):
        self.ref = np.sort(np.asarray(ref_scores, float))
        self.eps, self.log_thr = float(epsilon), float(np.log(threshold))
        self.rng = np.random.default_rng(seed)
        self.log_m = 0.0

    def pvalues(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, float)
        n = len(self.ref)
        gt = n - np.searchsorted(self.ref, s, side="right")
        eq = np.searchsorted(self.ref, s, side="right") - np.searchsorted(self.ref, s, side="left")
        theta = self.rng.random(len(s))
        return (gt + theta * (eq + 1)) / (n + 1)

    def update(self, s: np.ndarray) -> bool:
        """Process a window of scores in order; True if the martingale crossed the threshold."""
        alarm = False
        for p in self.pvalues(s):
            self.log_m += np.log(self.eps) + (self.eps - 1.0) * np.log(max(p, 1e-300))
            if self.log_m >= self.log_thr:
                alarm = True
                self.log_m = 0.0
        return alarm
