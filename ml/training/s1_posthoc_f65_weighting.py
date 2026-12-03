"""POST-HOC S1 diagnostic: not part of the pre-registered protocol, and no influence on selection.

Question: is S65's benign false-alarm collapse caused by the removed features, or by
balanced class weights interacting with them?

Reads ``train`` and ``val_select`` only, through ``ml.data_access``; the test set is
never read. Writes ``data/metadata/s1_posthoc_f65_weighting.json`` and nothing else.
Run with: ``python -m ml.training.s1_posthoc_f65_weighting`` (about 6 minutes).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier

from ml.config import CLASS_ORDER
from ml.data_access import load_partition, partition_access_record
from ml.inference.predictor import LensNetPredictor
from ml.training import s1_reliability as s1
from ml.training.metrics import cm_counts, summary_from_cm

PROJECT = Path(__file__).resolve().parents[2]
F65_VERSION = "lensnet-hgb-stable-f65-cicids2017_v1-20261113-225200"
OUT = PROJECT / "data" / "metadata" / "s1_posthoc_f65_weighting.json"


def _summary(y, pred) -> dict:
    cm = cm_counts(y, pred, len(CLASS_ORDER))
    s = summary_from_cm(cm)
    recall = {c: (float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None) for i, c in enumerate(CLASS_ORDER)}
    fp_to = {CLASS_ORDER[j]: int(cm[0, j]) for j in range(1, len(CLASS_ORDER)) if cm[0, j]}
    return {**{k: (float(v) if isinstance(v, float) else int(v)) for k, v in s.items()},
            "recall": recall, "benign_fp_to": fp_to}


def main() -> None:
    t = time.time()
    Xtr_raw, ytr = load_partition("train")
    Xs_raw, ys = load_partition("val_select")
    # Load through the predictor so the manifest hashes are checked before unpickling.
    pred = LensNetPredictor(PROJECT / "models" / F65_VERSION, trusted_root=PROJECT / "models")
    pp, saved = pred.preprocessor, pred.model
    Xtr, Xs = pp.transform(Xtr_raw), pp.transform(Xs_raw)

    out = {"note": "POST-HOC, not pre-registered; single seed; no influence on S1 selection"}
    out["saved_F65_balanced_on_train"] = _summary(ytr, saved.predict(Xtr))
    out["saved_F65_balanced_on_val_select"] = _summary(ys, saved.predict(Xs))
    params = {**s1.STABLE_PARAMS, "class_weight": None}
    m = HistGradientBoostingClassifier(**params, max_iter=80, random_state=42).fit(Xtr, ytr)
    out["F65_unweighted_k80_on_train"] = _summary(ytr, m.predict(Xtr))
    out["F65_unweighted_k80_on_val_select"] = _summary(ys, m.predict(Xs))
    out["params_unweighted"] = params
    out["partitions_read"] = sorted({e["partition"] for e in partition_access_record()})
    out["elapsed_s"] = round(time.time() - t, 1)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
