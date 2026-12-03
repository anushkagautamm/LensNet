"""Re-measure S2 decision-pipeline overhead against the saved bundle (no fitting, nothing saved but JSON).

    python -m ml.training.s2_overhead

The saved bundle is loaded through its hash manifest and is not modified. The script first checks
that the pipeline's open-set scores still equal the reference ``conformal_pvalue_score`` output
(the precomputed CP scorer is a speed change only), then times S69 alone against the full
pipeline on val_select flows. Run it with no other heavy process on the machine.
Writes data/metadata/s2_overhead.json.
"""

from __future__ import annotations

import json
import platform
import time

import numpy as np

from ml.artifacts import sha256_file
from ml.config import METADATA_DIR, MODELS_DIR
from ml.data_access import load_partition, partition_access_record, reset_access_record
from ml.decision.bundle import BUNDLES_SUBDIR
from ml.decision.pipeline import DecisionPipeline
from ml.inference.predictor import load_active_predictor
from ml.openset import conformal_pvalue_score


def _median_ms(f, n: int) -> float:
    t = []
    for i in range(n):
        s = time.perf_counter()
        f(i)
        t.append(time.perf_counter() - s)
    return float(np.median(t) * 1000)


def main() -> None:
    reset_access_record()
    active_before = sha256_file(MODELS_DIR / "active.json")
    bundle_info = json.loads((METADATA_DIR / "s2_bundle.json").read_text(encoding="utf-8"))
    version = bundle_info["bundle_version"]
    pred = load_active_predictor()
    model_dir = MODELS_DIR / pred.model_version
    dp = DecisionPipeline(pred, MODELS_DIR / BUNDLES_SUBDIR / version, model_dir)

    Xraw, _ = load_partition("val_select")
    flows = [list(map(float, x)) for x in Xraw[:10_000]]
    Xm = pred.preprocessor.transform(Xraw[:2000])
    del Xraw

    same = None
    if dp.config["scorer"]["kind"] == "CP":
        from ml.decision.bundle import load_bundle
        _, arrays, _ = load_bundle(MODELS_DIR / BUNDLES_SUBDIR / version, model_dir)
        ref = conformal_pvalue_score(pred.model.predict_proba(Xm), arrays["cp_cal_proba"])
        same = bool(np.array_equal(dp.decide_model_input(Xm)["ood"], ref))

    for i in range(20):  # warm-up
        pred.predict(flows[i])
        dp.decide([flows[i]])
    out = {"bundle_version": version, "cp_scores_identical_to_reference": same,
           "s69_single_ms": _median_ms(lambda i: pred.predict(flows[i]), 500),
           "pipeline_single_ms": _median_ms(lambda i: dp.decide([flows[i]]), 500)}
    s = time.perf_counter()
    pred.predict_batch(flows)
    out["s69_batch_10k_s"] = time.perf_counter() - s
    s = time.perf_counter()
    dp.decide(flows)
    out["pipeline_batch_10k_s"] = time.perf_counter() - s
    out["machine"] = {"python": platform.python_version(), "processor": platform.processor()}
    out["partitions_read"] = sorted({e["partition"] for e in partition_access_record()})
    assert sha256_file(MODELS_DIR / "active.json") == active_before, "active.json changed"
    (METADATA_DIR / "s2_overhead.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
