"""S69 inference for the demo: real predictions from the active model, nothing invented.

Outcomes produced here (S69 alone):
- ``invalid``      the flow fails the model's own feature validation (never scored);
- ``benign``       S69's most probable class is Benign;
- ``known_attack`` S69's most probable class is one of the six attack classes -> an alert.

``unknown`` and ``uncertain`` exist only in the S2 decision bundle, which the owner has not
activated, so they are reported as *not available* rather than approximated.

The model is loaded through ``load_active_predictor`` (reads ``models/active.json``, verifies
artefact hashes) and is never modified. Batch scoring uses the predictor's own preprocessor and
model, so the probabilities equal ``LensNetPredictor.predict_batch`` exactly; the only difference
is that an invalid flow is marked individually instead of rejecting the whole batch.
"""

from __future__ import annotations

import numpy as np

from ml.inference.predictor import LensNetPredictor, load_active_predictor
from ml.preprocessing.cleaning import SENTINEL_VALUES, impossible_negative_mask

OUTCOMES_AVAILABLE = ("benign", "known_attack", "invalid")
OUTCOMES_NOT_AVAILABLE = {"unknown": "requires the S2 decision bundle (not activated)",
                          "uncertain": "requires the S2 decision bundle (not activated)"}


class S69Classifier:
    def __init__(self, predictor: LensNetPredictor | None = None):
        self.pred = predictor or load_active_predictor()
        self.pp = self.pred.preprocessor
        self.model = self.pred.model
        self.classes = list(self.pred.class_order)
        self.benign_idx = self.classes.index("Benign")
        self.input_features = list(self.pp.input_features)
        self.model_features = list(self.pp.kept_features)
        self.benign_reference: np.ndarray | None = None      # model-input medians of benign training flows
        self.reference_info: dict = {"status": "not loaded"}

    @property
    def model_version(self) -> str:
        return self.pred.model_version

    def classify(self, X_raw: np.ndarray) -> list[dict]:
        X = np.asarray(X_raw, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.input_features):
            raise ValueError(f"expected (n, {len(self.input_features)}) feature matrix, got {X.shape}")
        bad, per_feature = impossible_negative_mask(X, self.input_features, SENTINEL_VALUES)
        out: list[dict] = [None] * len(X)  # type: ignore[list-item]
        for i in np.flatnonzero(bad):
            feats = sorted(name for name, m in per_feature.items() if m[i])
            out[i] = {"outcome": "invalid", "predicted_class": None, "confidence": None, "probabilities": None,
                      "reason": "physically impossible negative value in: " + ", ".join(feats)}
        ok = np.flatnonzero(~bad)
        if len(ok):
            proba = self.model.predict_proba(self.pp.transform(X[ok]))
            for j, i in enumerate(ok):
                k = int(proba[j].argmax())
                cls = self.classes[k]
                out[i] = {"outcome": "benign" if k == self.benign_idx else "known_attack", "predicted_class": cls,
                          "confidence": float(proba[j, k]),
                          "probabilities": {c: round(float(p), 6) for c, p in zip(self.classes, proba[j])},
                          "reason": None}
        return out

    # ------------------------------------------------------- live compatibility --
    def compatibility(self, X_raw: np.ndarray, meta: list[dict]) -> list[str | None]:
        """Per-flow reason why a live flow is NOT compatible with S69's training schema, or None.

        Checks: 77 named features in model order (enforced by shape), numeric and not NaN, no
        physically impossible negatives, IPv4 TCP/UDP (CICIDS2017 scope), and every finite feature
        inside the range seen in the training partition."""
        return [r[1] if r else None for r in self.gate(X_raw, meta)]

    def gate(self, X_raw: np.ndarray, meta: list[dict]) -> list[tuple[str, str] | None]:
        """Per flow: None if S69 may score it, else (outcome, reason) with outcome in
        ``incomplete`` (fewer than 2 packets: CICFlowMeter never outputs such flows),
        ``incompatible`` (outside S69's input schema or scope) or
        ``unknown`` (a feature outside the range seen in training: S69 has no basis for a verdict)."""
        X = np.asarray(X_raw, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.input_features):
            raise ValueError(f"expected (n, {len(self.input_features)}) feature matrix, got {X.shape}")
        bad, per_feature = impossible_negative_mask(X, self.input_features, SENTINEL_VALUES)
        out: list[tuple[str, str] | None] = []
        for i in range(len(X)):
            m = meta[i] if i < len(meta) else {}
            if m.get("packets") is not None and m["packets"] < 2:
                why = (f"post-close fragment of flow F{m['tail_of']} (packet after its TCP FIN); "
                       if m.get("post_close_tail") else "")
                out.append(("incomplete", why + "insufficient data for reliable classification: single-packet flow "
                            "(every flow in S69's CICFlowMeter training data has at least 2 packets)"))
            elif m.get("ip_version") == 6:
                out.append(("incompatible", "IPv6 flow: S69 was trained on IPv4 CICIDS2017 traffic"))
            elif m.get("proto") not in (None, "TCP", "UDP"):
                out.append(("incompatible", "not a TCP/UDP flow"))
            elif np.isnan(X[i]).any():
                out.append(("incompatible", "missing feature values"))
            elif bad[i]:
                out.append(("incompatible", "impossible negative value in: " + ", ".join(
                    sorted(n for n, msk in per_feature.items() if msk[i]))))
            elif self.train_min is None:
                out.append(("incompatible", "training-range reference still loading"))
            else:
                fin = np.isfinite(X[i])
                outside = fin & ((X[i] < self.train_min) | (X[i] > self.train_max))
                if outside.any():
                    names = [self.input_features[j] for j in np.flatnonzero(outside)]
                    out.append(("unknown", "outside the training range: " + ", ".join(names[:4]) +
                                (f" (+{len(names) - 4} more)" if len(names) > 4 else "")))
                else:
                    out.append(None)
        return out

    # Descriptive label for each gate / S69 outcome (the outcome itself is unchanged).
    ELIGIBILITY = {"incomplete": "insufficient_data", "incompatible": "not_supported",
                   "unknown": "outside_training_range", "monitored": "eligible_not_scored",
                   "benign": "classified", "known_attack": "classified", "invalid": "invalid_input"}

    def classify_live(self, X_raw: np.ndarray, meta: list[dict], enabled: bool) -> list[dict]:
        """Gate every live flow; only compatible flows are scored by S69, and only when ``enabled``."""
        gates = self.gate(X_raw, meta)
        out: list[dict] = [None] * len(gates)  # type: ignore[list-item]
        ok = [i for i, g in enumerate(gates) if g is None]
        for i, g in enumerate(gates):
            if g is not None:
                out[i] = {"outcome": g[0], "predicted_class": None, "confidence": None,
                          "probabilities": None, "reason": g[1], "compatible": False}
        if ok and enabled:
            scored = self.classify(np.asarray(X_raw, dtype=np.float64)[ok])
            for i, r in zip(ok, scored):
                out[i] = {**r, "compatible": True,
                          "pipeline": "live capture -> CICFlowMeter-V3-aligned extractor -> schema gate -> S69"}
        else:
            for i in ok:
                out[i] = {"outcome": "monitored", "predicted_class": None, "confidence": None,
                          "probabilities": None, "compatible": True,
                          "reason": "schema-compatible; live classification is switched off"}
        for r in out:
            r["eligibility"] = self.ELIGIBILITY.get(r["outcome"], "other")
        return out

    def range_report(self, x_raw: np.ndarray) -> dict:
        """Every finite raw feature of one flow that lies outside the training partition's min-max range
        (the same comparison the live gate makes), with the value and the range. Read-only."""
        if self.train_min is None:
            return {"available": False, "reason": "training-range reference still loading"}
        x = np.asarray(x_raw, dtype=np.float64).reshape(-1)
        fin = np.isfinite(x)
        outside = fin & ((x < self.train_min) | (x > self.train_max))
        return {"available": True, "features_checked": int(fin.sum()),
                "outside": [{"feature": self.input_features[j], "value": float(x[j]),
                             "train_min": float(self.train_min[j]), "train_max": float(self.train_max[j])}
                            for j in np.flatnonzero(outside)]}

    # -------------------------------------------------------------- explanation --
    train_min: np.ndarray | None = None
    train_max: np.ndarray | None = None

    def load_benign_reference(self, sample: int = 100_000, seed: int = 0) -> None:
        """Median model-input values of benign *training* flows (the 'typical benign' reference), plus
        the per-feature finite min/max of the whole training partition (live compatibility gate)."""
        from ml.data_access import load_partition
        X, y = load_partition("train")
        lo = np.empty(X.shape[1])
        hi = np.empty(X.shape[1])
        for j in range(X.shape[1]):
            col = np.asarray(X[:, j], dtype=np.float64)
            col = col[np.isfinite(col)]
            lo[j], hi[j] = (col.min(), col.max()) if col.size else (0.0, 0.0)
        self.train_min, self.train_max = lo, hi
        idx = np.flatnonzero(y == self.benign_idx)
        idx = np.random.default_rng(seed).choice(idx, min(sample, len(idx)), replace=False)
        self.benign_reference = np.median(self.pp.transform(np.asarray(X[idx], dtype=np.float64)), axis=0)
        self.reference_info = {"status": "ready", "source": "train partition, Benign flows",
                               "sample_rows": int(len(idx)), "training_ranges": "ready"}

    def explain(self, x_raw: np.ndarray, top: int = 6) -> dict:
        """Single-feature substitution: how much S69's probability for its predicted class falls when one
        feature is replaced by the typical benign value, all else unchanged. This is the model's own
        response, but it ignores feature interactions; it is not a causal account."""
        if self.benign_reference is None:
            return {"available": False, "reason": "benign reference still loading"}
        X = np.asarray(x_raw, dtype=np.float64).reshape(1, -1)
        if impossible_negative_mask(X, self.input_features, SENTINEL_VALUES)[0].any():
            return {"available": False, "reason": "invalid flow: not scored, so not explained"}
        xm = self.pp.transform(X)[0]
        base = self.model.predict_proba(xm[None, :])[0]
        k = int(base.argmax())
        variants = np.repeat(xm[None, :], len(xm), axis=0)
        variants[np.arange(len(xm)), np.arange(len(xm))] = self.benign_reference
        pv = self.model.predict_proba(variants)
        drop = base[k] - pv[:, k]
        order = np.argsort(-drop)
        rows = []
        for j in order[:top]:
            if drop[j] < 0.001:          # below 0.1 percentage points: not shown as a reason
                break
            rows.append({"feature": self.model_features[j], "flow_value": float(xm[j]),
                         "typical_benign_value": float(self.benign_reference[j]),
                         "prob_drop": float(drop[j]),
                         "class_if_replaced": self.classes[int(pv[j].argmax())]})
        return {"available": True, "predicted_class": self.classes[k], "base_probability": float(base[k]),
                "method": "single-feature substitution with the median of benign training flows",
                "top_features": rows,
                "note": ("No single feature changes the prediction much; the decision rests on several features "
                         "together.") if not rows or rows[0]["prob_drop"] < 0.05 else None,
                "caveat": "Shows S69's sensitivity to one feature at a time; it ignores interactions and is not causal."}
