"""Feature preprocessing that is *fitted on training data only*.

``FeaturePreprocessor`` learns three things from the training partition:

1. which features are constant (they carry no information) -> dropped;
   features named in ``exclude`` are also dropped, *by design* (e.g. the S1
   shortcut-feature ablation). Excluded inputs are still required and still
   validated on input; they are simply not passed to the model;
2. the median of every kept feature -> used to fill missing values;
3. the exact input feature order the model expects.

It is saved as plain JSON (not pickle), so loading it can never execute code.
The same object is used by training, evaluation and inference, which
guarantees identical preprocessing everywhere.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from ml.preprocessing.cleaning import SENTINEL_VALUES, impossible_negative_mask


class InvalidFeatureVectorError(ValueError):
    """Raised when input features fail validation (wrong shape, impossible values)."""


@dataclass
class FeaturePreprocessor:
    input_features: list[str] = field(default_factory=list)   # order expected on input
    kept_features: list[str] = field(default_factory=list)    # order passed to the model
    dropped_constant: list[str] = field(default_factory=list)
    excluded_by_design: list[str] = field(default_factory=list)
    medians: dict[str, float] = field(default_factory=dict)
    fitted_on_rows: int = 0

    # ------------------------------------------------------------- fitting --
    def fit(self, X_train: np.ndarray, feature_names: Sequence[str],
            exclude: Sequence[str] = ()) -> "FeaturePreprocessor":
        unknown = [f for f in exclude if f not in feature_names]
        if unknown:
            raise ValueError(f"Cannot exclude unknown features: {unknown}")
        X = self._to_float(X_train, len(feature_names))
        X = np.where(np.isinf(X), np.nan, X)
        self.input_features = list(feature_names)
        self.kept_features, self.dropped_constant, self.medians = [], [], {}
        self.excluded_by_design = [f for f in feature_names if f in set(exclude)]
        for j, name in enumerate(feature_names):
            if name in self.excluded_by_design:
                continue
            col = X[:, j]
            finite = col[~np.isnan(col)]
            is_constant = finite.size == col.size and (finite.size == 0 or finite.min() == finite.max())
            if is_constant:
                self.dropped_constant.append(name)
                continue
            self.kept_features.append(name)
            self.medians[name] = float(np.median(finite)) if finite.size else 0.0
        self.fitted_on_rows = int(X.shape[0])
        return self

    # ----------------------------------------------------------- transform --
    def validate(self, X: np.ndarray) -> np.ndarray:
        """Check shape and value rules; raise ``InvalidFeatureVectorError``."""
        if not self.input_features:
            raise RuntimeError("FeaturePreprocessor is not fitted")
        X = self._to_float(X, len(self.input_features))
        bad_rows, per_feature = impossible_negative_mask(X, self.input_features, SENTINEL_VALUES)
        if bad_rows.any():
            feats = sorted(per_feature)
            raise InvalidFeatureVectorError(
                f"{int(bad_rows.sum())} row(s) contain physically impossible negative values in: {feats}"
            )
        return X

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Validate, replace +/-inf by NaN, drop constant features, impute medians."""
        X = self.validate(X)
        X = np.where(np.isinf(X), np.nan, X)
        idx = [self.input_features.index(f) for f in self.kept_features]
        X = X[:, idx]
        medians = np.array([self.medians[f] for f in self.kept_features])
        nan_r, nan_c = np.nonzero(np.isnan(X))
        X[nan_r, nan_c] = medians[nan_c]
        return X.astype(np.float32)

    # ------------------------------------------------------ serialisation --
    def to_dict(self) -> dict:
        return {
            "input_features": self.input_features,
            "kept_features": self.kept_features,
            "dropped_constant": self.dropped_constant,
            "excluded_by_design": self.excluded_by_design,
            "medians": self.medians,
            "fitted_on_rows": self.fitted_on_rows,
            "rules": {
                "infinite_values": "replaced by NaN, then imputed with the training median",
                "missing_values": "imputed with the training median",
                "impossible_negatives": "input rejected (InvalidFeatureVectorError)",
                "sentinels": dict(SENTINEL_VALUES),
            },
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "FeaturePreprocessor":
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            input_features=d["input_features"],
            kept_features=d["kept_features"],
            dropped_constant=d["dropped_constant"],
            excluded_by_design=list(d.get("excluded_by_design", [])),
            medians={k: float(v) for k, v in d["medians"].items()},
            fitted_on_rows=int(d["fitted_on_rows"]),
        )

    # -------------------------------------------------------------- helpers --
    @staticmethod
    def _to_float(X: np.ndarray, n_features: int) -> np.ndarray:
        try:
            X = np.array(X, dtype=np.float64, copy=True)
        except (TypeError, ValueError) as exc:
            raise InvalidFeatureVectorError(f"Features must be numeric: {exc}") from None
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != n_features:
            raise InvalidFeatureVectorError(
                f"Expected {n_features} features per row, got shape {X.shape}"
            )
        return X
