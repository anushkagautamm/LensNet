"""Decision pipeline: the unchanged classifier (LensNetPredictor) + an S2 bundle -> tiered outcome.

The classifier's own output (``known_class``, ``class_scores``) is passed through untouched;
the bundle only adds ``ood_score``, ``calibrated_confidence``, ``conformal_set`` and
``decision``. Invalid flows get ``decision="invalid"`` individually; the rest of the
batch is still decided.

Nothing loads a bundle implicitly: callers name the bundle directory.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ml.decision.bundle import load_bundle
from ml.decision.policy import INVALID, MEANING, TierThresholds, assign_tiers
from ml.inference.predictor import InvalidFeatureVectorError, LensNetPredictor
from ml.openset.scorers import (ConformalPValueScorer, FeatureSpace, IsolationForestScorer, KNNScorer,
                                MahalanobisScorer, energy_score, msp_score)
from ml.uncertainty.calibration import TemperatureScaler, TopLabelIsotonic
from ml.uncertainty.conformal import ConformalSets


def build_scorer(cfg: dict, arrays: dict, scorer_object=None):
    """Return a function model_input (n, 69) + (proba, raw) -> ood score."""
    kind = cfg["scorer"]["kind"]
    if kind in ("MSP", "ENERGY"):
        return lambda X, proba, raw: msp_score(proba) if kind == "MSP" else energy_score(raw)
    if kind == "CP":
        cp = ConformalPValueScorer(arrays["cp_cal_proba"])  # same values as conformal_pvalue_score
        return lambda X, proba, raw: cp.score(proba)
    fs = FeatureSpace.from_dict(cfg["scorer"]["feature_space"])
    if kind == "KNN":
        sc = KNNScorer(int(cfg["scorer"]["k"])).fit(arrays["knn_reference"])
    elif kind == "MAHA":
        sc = MahalanobisScorer.from_arrays({"classes": arrays["maha_classes"], "means": arrays["maha_means"],
                                            "whiten": arrays["maha_whiten"]})
    elif kind == "IF":
        if not isinstance(scorer_object, IsolationForestScorer):
            raise ValueError("Isolation Forest bundle without its scorer object")
        sc = scorer_object
    else:
        raise ValueError(f"Unknown scorer kind {kind!r}")
    return lambda X, proba, raw: sc.score(fs.transform(X))


class DecisionPipeline:
    def __init__(self, predictor: LensNetPredictor, bundle_dir: Path, model_dir: Path):
        self.predictor = predictor
        cfg, arrays, obj = load_bundle(bundle_dir, model_dir)
        if cfg["base_model_version"] != predictor.model_version:
            raise ValueError("Bundle and predictor versions differ")
        self.config = cfg
        self.bundle_version = cfg["bundle_version"]
        self._score = build_scorer(cfg, arrays, obj)
        self.temperature = TemperatureScaler(cfg["calibration"]["T"])
        iso = cfg["calibration"].get("isotonic")
        self.isotonic = TopLabelIsotonic.from_dict(iso) if iso else None
        self.conformal = ConformalSets.from_dict(cfg["conformal"])
        self.thresholds = TierThresholds(**cfg["thresholds"])
        self.class_order = predictor.class_order

    def decide_model_input(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Vectorised decision on already-transformed model input (used offline and by ``decide``)."""
        model = self.predictor.model
        raw = model.decision_function(X)
        proba_raw = model.predict_proba(X)
        p_cal = self.temperature.proba(raw)
        top = p_cal.max(1)
        conf = self.isotonic.confidence(top) if self.isotonic is not None else top
        ood = self._score(X, proba_raw, raw)
        sets = self.conformal.sets(p_cal)
        A = 1.0 - p_cal[:, self.thresholds.benign_index]
        tiers = assign_tiers(ood, sets, A, self.thresholds)
        return {"known_class": proba_raw.argmax(1), "class_scores": proba_raw, "calibrated": p_cal,
                "confidence": conf, "ood": ood, "sets": sets, "attack_score": A, "decision": tiers}

    def decide(self, flows: Sequence[Mapping[str, Any] | Sequence[Any]]) -> list[dict]:
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        out: list[dict | None] = [None] * len(flows)
        rows, idx = [], []
        for i, f in enumerate(flows):
            try:
                x = self.predictor._vectorize(f)  # noqa: SLF001 - same validation as predict()
                self.predictor.preprocessor.validate(x)
                rows.append(x)
                idx.append(i)
            except InvalidFeatureVectorError as exc:
                out[i] = {"decision": INVALID, "meaning": MEANING[INVALID], "reason": str(exc),
                          "model_version": self.predictor.model_version, "bundle_version": self.bundle_version,
                          "created_ts": ts}
        if rows:
            r = self.decide_model_input(self.predictor.preprocessor.transform(np.vstack(rows)))
            names = self.class_order
            for j, i in enumerate(idx):
                d = str(r["decision"][j])
                out[i] = {
                    "decision": d, "meaning": MEANING[d],
                    "known_class": names[int(r["known_class"][j])],
                    "class_scores": {c: round(float(v), 6) for c, v in zip(names, r["class_scores"][j])},
                    "calibrated_confidence": round(float(r["confidence"][j]), 6),
                    "conformal_set": [names[k] for k in np.flatnonzero(r["sets"][j])],
                    "attack_score": round(float(r["attack_score"][j]), 6),
                    "ood_score": float(r["ood"][j]), "ood_threshold": self.thresholds.tau_unk,
                    "model_version": self.predictor.model_version, "bundle_version": self.bundle_version,
                    "created_ts": ts,
                }
        return out  # type: ignore[return-value]
