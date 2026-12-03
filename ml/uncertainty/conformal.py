"""Split conformal prediction sets (marginal or class-conditional "Mondrian").

Protocol: docs/S2_PROTOCOL.md §3.3. Nonconformity of class k = 1 - p(k).

Coverage holds only if calibration and new data are exchangeable. **No coverage is
claimed under distribution drift.**

Small-class rule: with n calibration scores the threshold is the
ceil((n+1)(1-alpha))-th smallest score. If that rank exceeds n, the threshold is +inf
(the class is always included) and the class is reported as having insufficient
calibration data.
"""

from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    r = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if r > n or n == 0 else float(s[r - 1])


class ConformalSets:
    def __init__(self, alpha: float, mondrian: bool, n_classes: int):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha, self.mondrian, self.n_classes = float(alpha), bool(mondrian), int(n_classes)

    def fit(self, proba: np.ndarray, y: np.ndarray) -> "ConformalSets":
        proba, y = np.asarray(proba), np.asarray(y)
        true_scores = 1.0 - proba[np.arange(len(y)), y]
        if self.mondrian:
            self.q_ = np.array([conformal_quantile(true_scores[y == k], self.alpha) for k in range(self.n_classes)])
            self.n_cal_ = np.array([int(np.sum(y == k)) for k in range(self.n_classes)])
        else:
            self.q_ = np.full(self.n_classes, conformal_quantile(true_scores, self.alpha))
            self.n_cal_ = np.full(self.n_classes, len(y))
        self.insufficient_ = [int(k) for k in range(self.n_classes) if math.isinf(self.q_[k])]
        return self

    def sets(self, proba: np.ndarray) -> np.ndarray:
        """Boolean matrix (n, K): class k is in the set if 1 - p(k) <= q_k."""
        return (1.0 - np.asarray(proba)) <= self.q_[None, :]

    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "mondrian": self.mondrian, "n_classes": self.n_classes,
                "q": [None if math.isinf(v) else float(v) for v in self.q_], "n_cal": self.n_cal_.tolist(),
                "insufficient_calibration_classes": self.insufficient_}

    @classmethod
    def from_dict(cls, d: dict) -> "ConformalSets":
        m = cls(d["alpha"], d["mondrian"], d["n_classes"])
        m.q_ = np.array([np.inf if v is None else v for v in d["q"]], float)
        m.n_cal_ = np.asarray(d["n_cal"])
        m.insufficient_ = list(d["insufficient_calibration_classes"])
        return m


def coverage_report(sets: np.ndarray, y: np.ndarray, class_names: list[str]) -> dict:
    y = np.asarray(y)
    covered = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    per = {class_names[k]: {"rows": int(np.sum(y == k)),
                            "coverage": float(covered[y == k].mean()) if np.any(y == k) else None,
                            "mean_set_size": float(size[y == k].mean()) if np.any(y == k) else None}
           for k in range(len(class_names))}
    return {"coverage": float(covered.mean()), "mean_set_size": float(size.mean()),
            "singleton_share": float(np.mean(size == 1)), "empty_share": float(np.mean(size == 0)),
            "per_class": per}
