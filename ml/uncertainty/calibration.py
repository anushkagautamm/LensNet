"""Calibration of the classifier's scores. None of these changes the argmax.

Protocol: docs/S2_PROTOCOL.md §3.1.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

T_BOUNDS = (0.05, 20.0)


def nll(raw: np.ndarray, y: np.ndarray, T: float = 1.0) -> float:
    lp = log_softmax(np.asarray(raw, dtype=np.float64) / T, axis=1)
    return float(-lp[np.arange(len(y)), np.asarray(y)].mean())


class TemperatureScaler:
    """One temperature T on the raw scores, fitted by minimising NLL."""

    def __init__(self, T: float = 1.0):
        self.T = float(T)

    def fit(self, raw: np.ndarray, y: np.ndarray) -> "TemperatureScaler":
        lo, hi = np.log(T_BOUNDS[0]), np.log(T_BOUNDS[1])
        r = minimize_scalar(lambda lt: nll(raw, y, float(np.exp(lt))), bounds=(lo, hi), method="bounded",
                            options={"xatol": 1e-6})
        self.T = float(np.exp(r.x))
        return self

    def proba(self, raw: np.ndarray) -> np.ndarray:
        return softmax(np.asarray(raw, dtype=np.float64) / self.T, axis=1)

    def to_dict(self) -> dict:
        return {"type": "temperature", "T": self.T}


class TopLabelIsotonic:
    """Isotonic map from top-label confidence to the probability that the top label is correct."""

    def fit(self, confidence: np.ndarray, correct: np.ndarray) -> "TopLabelIsotonic":
        from sklearn.isotonic import IsotonicRegression
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
            np.asarray(confidence, float), np.asarray(correct, float))
        self.x_, self.y_ = np.asarray(iso.X_thresholds_, float), np.asarray(iso.y_thresholds_, float)
        return self

    def confidence(self, top_conf: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(top_conf, float), self.x_, self.y_)

    def to_dict(self) -> dict:
        return {"type": "isotonic_top_label", "x": self.x_.tolist(), "y": self.y_.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "TopLabelIsotonic":
        m = cls()
        m.x_, m.y_ = np.asarray(d["x"], float), np.asarray(d["y"], float)
        return m
