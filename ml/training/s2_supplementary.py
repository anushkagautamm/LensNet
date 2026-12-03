"""S2 supplementary analysis (NOT pre-registered; changes no decision).

The pre-registered leave-one-file-out benign probe (docs/S2_PROTOCOL.md §2.5) applies only
to feature-space scorers. The selected unknown scorer was CP (classifier-based), so the
probe did not run. This script runs the same probe, unchanged, on the feature-space scorer
with the highest mean val_select AUROC in data/metadata/s2_openset.json. That rule is fixed
here, before this probe has produced any result.

    python -m ml.training.s2_supplementary

Reads train / val_select / val_calibrate only. Writes data/metadata/s2_supplementary_probe.json
and refuses to overwrite it.
"""

from __future__ import annotations

import json
import time

from ml.artifacts import sha256_file
from ml.config import METADATA_DIR, MODELS_DIR
from ml.data_access import partition_access_record

OUT = METADATA_DIR / "s2_supplementary_probe.json"
FEATURE_SPACE_FAMILIES = ("KNN1", "KNN10", "MAHA", "IF")


def pick_feature_space_scorer(mean_auroc: dict[str, float]) -> str:
    cands = {k: v for k, v in mean_auroc.items() if k.split("-")[0] in FEATURE_SPACE_FAMILIES}
    return max(sorted(cands), key=lambda k: cands[k])


def main() -> None:
    from ml.training.s2_experiments import PROTOCOL_DOC, Data, _ascii, log, unfamiliar_benign_probe

    if OUT.exists():
        raise SystemExit(f"{OUT} exists; refusing to overwrite")
    active_before = sha256_file(MODELS_DIR / "active.json")
    openset = json.loads((METADATA_DIR / "s2_openset.json").read_text(encoding="utf-8"))
    sid = pick_feature_space_scorer(openset["mean_auroc_val_select"])
    log(f"supplementary probe scorer: {sid}")
    t0 = time.time()
    D = Data()
    probe = unfamiliar_benign_probe(D, sid)
    out = {"pre_registered": False,
           "purpose": "Protocol §2.5 file probe on the best feature-space scorer, because the selected "
                      "scorer (CP) is classifier-based and the probe does not apply to it.",
           "selection_rule": "highest mean val_select AUROC among KNN/MAHA/IF scorers in s2_openset.json",
           "scorer": sid, "protocol_sha256": sha256_file(PROTOCOL_DOC),
           "openset_json_sha256": sha256_file(METADATA_DIR / "s2_openset.json"),
           "probe": probe, "partitions_read": sorted({e["partition"] for e in partition_access_record()}),
           "elapsed_seconds": round(time.time() - t0, 1)}
    assert sha256_file(MODELS_DIR / "active.json") == active_before, "active.json changed"
    OUT.write_text(json.dumps(_ascii(out), indent=2), encoding="utf-8")
    log(f"written {OUT}")


if __name__ == "__main__":
    main()
