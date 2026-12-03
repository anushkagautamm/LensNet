"""Open-set ("unfamiliar traffic") scorers. Higher score = more unfamiliar.

Protocol: docs/S2_PROTOCOL.md §2. Everything here works on the classifier's
**model input** (the 69 kept features after ``FeaturePreprocessor.transform``),
so imputation and validation are identical to inference.

A high score means "unlike the reference data". It is **not** evidence of an attack.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

SHORTCUT_FEATURES = ("Destination Port", "Init_Win_bytes_forward", "Init_Win_bytes_backward",
                     "min_seg_size_forward")
_CHUNK = 20_000
_KNN_CELLS = 50_000_000


def signed_log1p(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


@dataclass
class FeatureSpace:
    """Column subset + signed log1p + z-score, fitted on a reference set."""

    feature_names: list[str]
    exclude: list[str] = field(default_factory=list)
    columns: list[int] = field(default_factory=list)
    mean: np.ndarray | None = None
    sd: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "FeatureSpace":
        unknown = [f for f in self.exclude if f not in self.feature_names]
        if unknown:
            raise ValueError(f"Unknown features to exclude: {unknown}")
        self.columns = [i for i, f in enumerate(self.feature_names) if f not in self.exclude]
        L = signed_log1p(np.asarray(X)[:, self.columns])
        self.mean = L.mean(0)
        self.sd = np.maximum(L.std(0), 1e-6)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean is None:
            raise RuntimeError("FeatureSpace is not fitted")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} model-input columns, got {X.shape}")
        return (signed_log1p(X[:, self.columns]) - self.mean) / self.sd

    def to_dict(self) -> dict:
        return {"feature_names": self.feature_names, "exclude": list(self.exclude), "columns": self.columns,
                "mean": self.mean.tolist(), "sd": self.sd.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureSpace":
        fs = cls(list(d["feature_names"]), list(d["exclude"]))
        fs.columns = list(d["columns"])
        fs.mean, fs.sd = np.asarray(d["mean"], float), np.asarray(d["sd"], float)
        return fs


def stratified_reference(y: np.ndarray, per_class: dict[int, int], seed: int = 0,
                         exclude_classes: tuple[int, ...] = ()) -> np.ndarray:
    """Sorted row indices: up to ``per_class[c]`` random rows of every class not excluded."""
    rng = np.random.default_rng(seed)
    out = []
    for c in sorted(np.unique(y)):
        if int(c) in exclude_classes:
            continue
        idx = np.flatnonzero(y == c)
        n = min(len(idx), per_class.get(int(c), per_class.get(-1, len(idx))))
        out.append(rng.choice(idx, n, replace=False))
    return np.sort(np.concatenate(out)) if out else np.array([], dtype=np.int64)


# ------------------------------------------------------------------ scorers --
class KNNScorer:
    """Distance to the k-th nearest reference point (exact, brute force, deterministic)."""

    def __init__(self, k: int = 1):
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.ref: np.ndarray | None = None
        self._ref_sq: np.ndarray | None = None

    def fit(self, Z: np.ndarray) -> "KNNScorer":
        Z = np.ascontiguousarray(Z, dtype=np.float64)
        if len(Z) < self.k:
            raise ValueError("Reference smaller than k")
        self.ref = Z
        self._ref_sq = np.einsum("ij,ij->i", Z, Z)
        return self

    def kth_distances(self, Z: np.ndarray, ks: tuple[int, ...]) -> dict[int, np.ndarray]:
        """Distances to the k-th neighbour for several k in one pass."""
        if self.ref is None:
            raise RuntimeError("KNNScorer is not fitted")
        kmax = max(ks)
        Z = np.ascontiguousarray(Z, dtype=np.float64)
        out = {k: np.empty(len(Z)) for k in ks}
        step = max(64, int(_KNN_CELLS // len(self.ref)))  # bounds the distance block to ~400 MB
        for s in range(0, len(Z), step):
            q = Z[s:s + step]
            d2 = np.einsum("ij,ij->i", q, q)[:, None] + self._ref_sq[None, :] - 2.0 * q @ self.ref.T
            np.maximum(d2, 0.0, out=d2)
            part = np.partition(d2, kmax - 1, axis=1)[:, :kmax]
            part.sort(axis=1)
            for k in ks:
                out[k][s:s + len(q)] = np.sqrt(part[:, k - 1])
        return out

    def score(self, Z: np.ndarray) -> np.ndarray:
        return self.kth_distances(Z, (self.k,))[self.k]


class MahalanobisScorer:
    """Minimum over classes of the Mahalanobis distance; shared Ledoit-Wolf covariance."""

    def fit(self, Z: np.ndarray, y: np.ndarray) -> "MahalanobisScorer":
        from sklearn.covariance import LedoitWolf
        Z = np.asarray(Z, dtype=np.float64)
        self.classes_ = np.unique(y)
        self.means_ = np.stack([Z[y == c].mean(0) for c in self.classes_])
        centred = Z - self.means_[np.searchsorted(self.classes_, y)]
        cov = LedoitWolf().fit(centred).covariance_
        # whitening W with W^T W = cov^-1 (via eigen-decomposition; cov is SPD after shrinkage)
        w, V = np.linalg.eigh(cov)
        self.whiten_ = (V / np.sqrt(np.maximum(w, 1e-12))).T
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        out = np.empty(len(Z))
        mw = self.means_ @ self.whiten_.T
        for s in range(0, len(Z), _CHUNK):
            zw = Z[s:s + _CHUNK] @ self.whiten_.T
            d2 = (zw ** 2).sum(1)[:, None] + (mw ** 2).sum(1)[None, :] - 2 * zw @ mw.T
            out[s:s + len(zw)] = np.sqrt(np.maximum(d2.min(1), 0.0))
        return out

    def to_arrays(self) -> dict:
        return {"classes": self.classes_, "means": self.means_, "whiten": self.whiten_}

    @classmethod
    def from_arrays(cls, a: dict) -> "MahalanobisScorer":
        m = cls()
        m.classes_, m.means_, m.whiten_ = a["classes"], a["means"], a["whiten"]
        return m


class IsolationForestScorer:
    def __init__(self, n_estimators: int = 200, max_samples: int = 256, seed: int = 0):
        self.params = dict(n_estimators=n_estimators, max_samples=max_samples, random_state=seed)

    def fit(self, Z: np.ndarray) -> "IsolationForestScorer":
        from sklearn.ensemble import IsolationForest
        self.model_ = IsolationForest(**self.params).fit(np.asarray(Z, dtype=np.float64))
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        return -self.model_.score_samples(np.asarray(Z, dtype=np.float64))


# ------------------------------------------------------- classifier-based --
def msp_score(proba: np.ndarray) -> np.ndarray:
    """Baseline: 1 - maximum softmax probability."""
    return 1.0 - np.asarray(proba).max(1)


def energy_score(raw: np.ndarray) -> np.ndarray:
    """Baseline: negative free energy, -logsumexp(raw scores). Higher = more unfamiliar."""
    return -logsumexp(np.asarray(raw, dtype=np.float64), axis=1)


def conformal_pvalue_score(proba: np.ndarray, cal_proba: np.ndarray, cal_pred: np.ndarray | None = None) -> np.ndarray:
    """1 - class-conditional conformal p-value of the top-class nonconformity (1 - p(y_hat)).

    Calibration flows are grouped by *their predicted class*. A predicted class with no
    calibration flows gets p = 1 (no evidence of unfamiliarity).
    """
    proba, cal_proba = np.asarray(proba), np.asarray(cal_proba)
    pred = proba.argmax(1)
    cal_pred = cal_proba.argmax(1) if cal_pred is None else np.asarray(cal_pred)
    s = 1.0 - proba.max(1)
    cal_s = 1.0 - cal_proba.max(1)
    p = np.ones(len(s))
    for c in np.unique(pred):
        ref = np.sort(cal_s[cal_pred == c])
        m = pred == c
        if len(ref):
            n_ge = len(ref) - np.searchsorted(ref, s[m], side="left")
            p[m] = (1.0 + n_ge) / (len(ref) + 1.0)
    return 1.0 - p


class ConformalPValueScorer:
    """Precomputed form of :func:`conformal_pvalue_score` for repeated scoring (identical output).

    The calibration nonconformity scores are sorted once per predicted class, so each call costs
    a binary search instead of a sort over the whole calibration set."""

    def __init__(self, cal_proba: np.ndarray, cal_pred: np.ndarray | None = None):
        cal_proba = np.asarray(cal_proba)
        cal_pred = cal_proba.argmax(1) if cal_pred is None else np.asarray(cal_pred)
        cal_s = 1.0 - cal_proba.max(1)
        self._ref = {int(c): np.sort(cal_s[cal_pred == c]) for c in np.unique(cal_pred)}

    def score(self, proba: np.ndarray) -> np.ndarray:
        proba = np.asarray(proba)
        pred = proba.argmax(1)
        s = 1.0 - proba.max(1)
        p = np.ones(len(s))
        for c in np.unique(pred):
            ref = self._ref.get(int(c))
            m = pred == c
            if ref is not None and len(ref):
                n_ge = len(ref) - np.searchsorted(ref, s[m], side="left")
                p[m] = (1.0 + n_ge) / (len(ref) + 1.0)
        return 1.0 - p


# ----------------------------------------------------------------- metrics --
def threshold_for_rate(known_scores: np.ndarray, max_rate: float) -> float:
    """tau such that the fraction of ``known_scores`` strictly above tau is <= max_rate."""
    s = np.sort(np.asarray(known_scores, dtype=np.float64))
    n = len(s)
    if n == 0:
        raise ValueError("no scores")
    allowed = int(np.floor(max_rate * n))
    return float(s[n - allowed - 1]) if allowed < n else float(-np.inf)


def auroc(known: np.ndarray, unknown: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.zeros(len(known)), np.ones(len(unknown))]
    return float(roc_auc_score(y, np.r_[known, unknown]))


def fpr_at_unknown_recall(known: np.ndarray, unknown: np.ndarray, recall: float = 0.95) -> float:
    """Fraction of known flows flagged by the highest threshold that flags >= ``recall`` of unknowns."""
    u = np.sort(np.asarray(unknown, dtype=np.float64))[::-1]
    need = int(np.ceil(recall * len(u)))
    t = u[need - 1]
    return float(np.mean(np.asarray(known) >= t))
