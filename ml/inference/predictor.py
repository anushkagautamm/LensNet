"""Load saved artefacts and classify a single flow feature vector.

Typical use (e.g. from the future backend)::

    from ml.inference import load_active_predictor
    predictor = load_active_predictor()          # loads models/active.json version
    result = predictor.predict({"Destination Port": 80, "Flow Duration": 1234, ...})

The predictor:

* only loads artefacts from a trusted directory (``models/`` by default);
* verifies the SHA-256 of every artefact against ``manifest.json`` before
  loading the pickle-based model file. This detects corrupted, partially
  replaced or accidentally edited files (**integrity**). It does NOT prove
  who created the files (**authenticity**): anyone able to write to
  ``models/`` can also rewrite the manifest. Protection against a malicious
  writer relies on file-system permissions on ``models/``;
* validates the input (exact feature names / count, numeric values,
  no physically impossible negatives) before it reaches the model;
* applies the *saved* preprocessing (feature order, constant-feature removal,
  training medians) - it never fits anything.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np

from ml.artifacts import (
    ACTIVE_POINTER,
    LABEL_MAPPING_FILE,
    MANIFEST,
    MODEL_CONFIG_FILE,
    MODEL_FILE,
    PREPROCESSOR_FILE,
    sha256_file,
)
from ml.config import MODELS_DIR
from ml.preprocessing.transform import FeaturePreprocessor, InvalidFeatureVectorError

# Must start with a letter/digit, may contain . _ -, and never "..".
# Rejects "", ".", "..", names with path separators, drive letters, etc.
_VERSION_PATTERN = re.compile(r"^(?!.*\.\.)[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")

SCORE_NOTE = ("Uncalibrated model score (fraction of trees / boosted score per class). "
              "Not a calibrated probability; calibration has not been evaluated.")


class ArtifactIntegrityError(RuntimeError):
    """Raised when artefacts are missing, tampered with or inconsistent."""


class LensNetPredictor:
    def __init__(self, model_dir: Path, trusted_root: Path = MODELS_DIR):
        model_dir = Path(model_dir).resolve()
        trusted_root = Path(trusted_root).resolve()
        if trusted_root != model_dir and trusted_root not in model_dir.parents:
            raise ArtifactIntegrityError(f"Refusing to load model outside trusted directory {trusted_root}")
        manifest_path = model_dir / MANIFEST
        if not manifest_path.is_file():
            raise ArtifactIntegrityError(f"No {MANIFEST} in {model_dir}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        # Verify every artefact BEFORE deserialising anything.
        for name, info in self.manifest["files"].items():
            path = model_dir / name
            if not path.is_file():
                raise ArtifactIntegrityError(f"Missing artefact {name}")
            if sha256_file(path) != info["sha256"]:
                raise ArtifactIntegrityError(f"SHA-256 mismatch for {name}; refusing to load")

        self.model_version: str = self.manifest["model_version"]
        self.preprocessor = FeaturePreprocessor.load(model_dir / PREPROCESSOR_FILE)
        self.label_mapping = json.loads((model_dir / LABEL_MAPPING_FILE).read_text(encoding="utf-8"))
        self.model_config = json.loads((model_dir / MODEL_CONFIG_FILE).read_text(encoding="utf-8"))
        self.class_order: list[str] = list(self.label_mapping["class_order"])
        self.model = joblib.load(model_dir / MODEL_FILE)

        # Consistency checks between artefacts.
        if int(self.model.n_features_in_) != len(self.preprocessor.kept_features):
            raise ArtifactIntegrityError("Model feature count does not match the preprocessor")
        if self.model_config.get("feature_order") != self.preprocessor.kept_features:
            raise ArtifactIntegrityError("Feature order in model_config.json differs from preprocessor.json")
        if list(self.model.classes_) != list(range(len(self.class_order))):
            raise ArtifactIntegrityError("Model classes do not match label_mapping.json")

    # ----------------------------------------------------------------------
    @property
    def feature_names(self) -> list[str]:
        """Exact input feature names, in the order expected for sequence input."""
        return list(self.preprocessor.input_features)

    def _vectorize(self, features: Mapping[str, Any] | Sequence[Any]) -> np.ndarray:
        names = self.preprocessor.input_features
        if isinstance(features, Mapping):
            missing = [n for n in names if n not in features]
            extra = [k for k in features if k not in names]
            if missing or extra:
                raise InvalidFeatureVectorError(
                    f"Feature names do not match the model schema. Missing: {missing[:5]}"
                    f"{'...' if len(missing) > 5 else ''}; unexpected: {extra[:5]}")
            values = [features[n] for n in names]
        elif isinstance(features, (str, bytes)) or not isinstance(features, Sequence | np.ndarray):
            raise InvalidFeatureVectorError("Features must be a mapping of name -> value or a sequence of values")
        else:
            values = list(np.asarray(features, dtype=object).ravel())
            if len(values) != len(names):
                raise InvalidFeatureVectorError(f"Expected {len(names)} values, got {len(values)}")
        row = []
        for name, v in zip(names, values):
            if v is None:
                row.append(math.nan)  # treated as missing -> imputed with training median
            elif isinstance(v, bool) or not isinstance(v, Real | np.number):
                raise InvalidFeatureVectorError(f"Feature {name!r} must be numeric, got {type(v).__name__}")
            else:
                row.append(float(v))
        return np.array([row], dtype=np.float64)

    def _result(self, scores: np.ndarray, timestamp: str) -> dict:
        idx = int(np.argmax(scores))
        return {
            "predicted_class": self.class_order[idx],
            "is_attack": self.class_order[idx] != self.label_mapping.get("benign_class", "Benign"),
            "scores": {c: round(float(s), 6) for c, s in zip(self.class_order, scores)},
            "score_type": SCORE_NOTE,
            "model_version": self.model_version,
            "prediction_timestamp_utc": timestamp,
        }

    def predict(self, features: Mapping[str, Any] | Sequence[Any]) -> dict:
        """Classify one flow. Raises ``InvalidFeatureVectorError`` on bad input."""
        X = self.preprocessor.transform(self._vectorize(features))
        scores = self.model.predict_proba(X)[0]
        return self._result(scores, datetime.now(timezone.utc).isoformat(timespec="milliseconds"))

    def predict_batch(self, flows: Sequence[Mapping[str, Any] | Sequence[Any]]) -> list[dict]:
        """Classify many flows in one model call (much faster than repeated ``predict``).

        Each flow is validated exactly like ``predict``. If any flow is invalid
        the whole batch is rejected with an error naming the first bad index,
        so that a caller can never mistake a partial result for a complete one.
        """
        if isinstance(flows, (str, bytes, Mapping)) or not isinstance(flows, Sequence | np.ndarray):
            raise InvalidFeatureVectorError("predict_batch expects a sequence of flows")
        if len(flows) == 0:
            return []
        rows = []
        for i, f in enumerate(flows):
            try:
                rows.append(self._vectorize(f))
            except InvalidFeatureVectorError as exc:
                raise InvalidFeatureVectorError(f"flow {i}: {exc}") from None
        X_raw = np.vstack(rows)
        try:
            X = self.preprocessor.transform(X_raw)
        except InvalidFeatureVectorError:
            for i in range(len(X_raw)):  # locate the offending flow for a precise message
                try:
                    self.preprocessor.validate(X_raw[i:i + 1])
                except InvalidFeatureVectorError as exc:
                    raise InvalidFeatureVectorError(f"flow {i}: {exc}") from None
            raise
        scores = self.model.predict_proba(X)
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        return [self._result(s, ts) for s in scores]


def load_active_predictor(models_dir: Path = MODELS_DIR) -> LensNetPredictor:
    """Load the model version named in ``models/active.json``."""
    pointer = Path(models_dir) / ACTIVE_POINTER
    if not pointer.is_file():
        raise ArtifactIntegrityError(f"No active model: {pointer} not found. Train a model first.")
    version = json.loads(pointer.read_text(encoding="utf-8")).get("model_version", "")
    if not _VERSION_PATTERN.match(version):
        raise ArtifactIntegrityError(f"Invalid model version in {ACTIVE_POINTER}: {version!r}")
    return LensNetPredictor(Path(models_dir) / version, trusted_root=models_dir)
