"""Calibration and selective-prediction metrics (evaluation only)."""

from __future__ import annotations

import numpy as np


def top_label_ece(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    conf, corr = np.asarray(confidence, float), np.asarray(correct, float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in np.unique(bins):
        m = bins == b
        ece += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(ece)


def classwise_ece(proba: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Support-weighted mean over classes of the one-vs-rest ECE of p(k)."""
    proba, y = np.asarray(proba), np.asarray(y)
    K = proba.shape[1]
    vals, w = [], []
    for k in range(K):
        vals.append(top_label_ece(proba[:, k], (y == k).astype(float), n_bins))
        w.append(max(int(np.sum(y == k)), 1))
    return float(np.average(vals, weights=w))


def brier(proba: np.ndarray, y: np.ndarray) -> float:
    proba = np.asarray(proba)
    onehot = np.eye(proba.shape[1])[np.asarray(y)]
    return float(((proba - onehot) ** 2).sum(1).mean())


def nll_from_proba(proba: np.ndarray, y: np.ndarray, eps: float = 1e-15) -> float:
    p = np.clip(np.asarray(proba)[np.arange(len(y)), np.asarray(y)], eps, 1.0)
    return float(-np.log(p).mean())


def risk_coverage_auc(confidence: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better): mean error rate of the most
    confident fraction, averaged over all coverage levels."""
    order = np.argsort(-np.asarray(confidence, float), kind="mergesort")
    err = 1.0 - np.asarray(correct, float)[order]
    return float(np.mean(np.cumsum(err) / np.arange(1, len(err) + 1)))


def confidence_profile(confidence: np.ndarray, correct: np.ndarray, y: np.ndarray, class_names: list[str]) -> dict:
    conf, corr, y = np.asarray(confidence, float), np.asarray(correct, bool), np.asarray(y)
    out = {}
    for k, name in enumerate(class_names):
        m = y == k
        out[name] = {"rows": int(m.sum()),
                     "mean_conf_correct": float(conf[m & corr].mean()) if np.any(m & corr) else None,
                     "mean_conf_wrong": float(conf[m & ~corr].mean()) if np.any(m & ~corr) else None,
                     "errors": int(np.sum(m & ~corr))}
    wrong = ~corr
    out["_all"] = {"errors": int(wrong.sum()),
                   "share_errors_conf_gt_0.9": float(np.mean(conf[wrong] > 0.9)) if wrong.any() else None}
    return out
