"""Phase 2B · S1: the single, owner-approved final test evaluation of the recommended candidate (S69).

Acceptance criteria were written in ``docs/S1_MODEL_COMPARISON.md`` §10.3 **before**
the test partition was read; they are fixed below and unit-tested. This script:

* refuses to run if a final S1 test result already exists (one shot);
* records the SHA-256 of the protocol and the comparison report *before* reading test;
* loads S69 and the active baseline B0 through the hash-checked predictor;
* reads test through the logged lock (``final_evaluation=True`` + purpose);
* scores S69, re-scores B0 as a fixed comparator (its recorded numbers must reproduce),
  applies the criteria, and reports per class, per file, chronologically and by bootstrap;
* never writes ``models/active.json``. Activation is a separate owner decision.

Run: ``python -m ml.training.s1_final_test``
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml.artifacts import sha256_file
from ml.config import CLASS_ORDER, METADATA_DIR, MODELS_DIR
from ml.data_access import load_partition, load_partition_rows, partition_access_record, reset_access_record
from ml.inference.predictor import LensNetPredictor
from ml.training import s1_reliability as s1
from ml.training.metrics import block_bootstrap_paired

PROJECT = Path(__file__).resolve().parents[2]
REPORT_DOC = PROJECT / "docs" / "S1_MODEL_COMPARISON.md"
RESULT_PATH = METADATA_DIR / "s1_final_test.json"
CANDIDATE = "lensnet-hgb-stable-f69-cicids2017_v1-20261113-225200"
BASELINE = "lensnet-hgb-cicids2017_v1-20261113-035212"
PURPOSE = ("S1 single final test evaluation of recommended candidate S69 against the criteria "
           "pre-stated in docs/S1_MODEL_COMPARISON.md section 10.3; approved by the owner 2026-11-13")

# ---- criteria pre-stated in docs/S1_MODEL_COMPARISON.md §10.3 -------------
B0_RECORDED = {"macro_f1": 0.8220421585683325, "missed_attacks": 988, "benign_false_alarms": 100}
F1_TOL = 0.005
REL_INCREASE, ABS_INCREASE = 0.10, 20


def acceptance_decision(cand: dict, base: dict = B0_RECORDED) -> dict:
    """Apply §10.3. ``cand`` needs macro_f1, missed_attacks, benign_false_alarms."""
    checks = {"macro_f1": {"candidate": cand["macro_f1"], "baseline": base["macro_f1"],
                           "rule": f">= baseline - {F1_TOL}",
                           "pass": bool(cand["macro_f1"] >= base["macro_f1"] - F1_TOL)}}
    for k in ("missed_attacks", "benign_false_alarms"):
        d = int(cand[k]) - int(base[k])
        regress = d >= REL_INCREASE * base[k] and d >= ABS_INCREASE
        checks[k] = {"candidate": int(cand[k]), "baseline": int(base[k]), "increase": d,
                     "rule": f"not (increase >= {int(REL_INCREASE * 100)}% and >= {ABS_INCREASE} flows)",
                     "pass": not regress}
    ok = all(c["pass"] for c in checks.values())
    return {"checks": checks, "accept": ok,
            "verdict": ("ACCEPT: S69 meets the pre-stated criteria; eligible for activation (owner decision)"
                        if ok else "REJECT: keep B0 active; no further model change in response to this result")}


def main() -> None:
    if RESULT_PATH.exists():
        raise SystemExit(f"{RESULT_PATH} exists: the single S1 final test evaluation has already been run.")
    t0 = time.time()
    active_before = s1._active_snapshot(MODELS_DIR)  # noqa: SLF001
    pre = {"protocol_sha256": sha256_file(s1.PROTOCOL_DOC), "report_sha256": sha256_file(REPORT_DOC),
           "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    report_text = REPORT_DOC.read_text(encoding="utf-8")
    assert "within 0.005 of B0's recorded 0.8220" in report_text, "criteria text not found in report"

    cand = LensNetPredictor(MODELS_DIR / CANDIDATE, trusted_root=MODELS_DIR)
    base = LensNetPredictor(MODELS_DIR / BASELINE, trusted_root=MODELS_DIR)

    reset_access_record()
    s1.log("reading the locked test partition (logged)")
    X_raw, y = load_partition("test", final_evaluation=True, purpose=PURPOSE)
    rows = load_partition_rows("test", columns=["source_file", "raw_label", "source_row"],
                               final_evaluation=True, purpose=PURPOSE)

    ev = {}
    for name, p in (("S69", cand), ("B0", base)):
        ev[name] = s1._eval_block(y, p.model, p.preprocessor.transform(X_raw))  # noqa: SLF001
        s1.log(f"{name}: macro-F1 {ev[name]['summary']['macro_f1']:.4f} {ev[name]['summary']}")

    b0 = ev["B0"]["summary"]
    reproduced = (abs(b0["macro_f1"] - B0_RECORDED["macro_f1"]) < 1e-9
                  and b0["missed_attacks"] == B0_RECORDED["missed_attacks"]
                  and b0["benign_false_alarms"] == B0_RECORDED["benign_false_alarms"])
    decision = acceptance_decision(ev["S69"]["summary"])
    s1.log(decision["verdict"])

    port = X_raw[:, cand.preprocessor.input_features.index("Destination Port")]
    files = rows["source_file"].to_numpy()
    out = {
        "pre_registration": pre,
        "purpose": PURPOSE,
        "candidate": CANDIDATE, "baseline": BASELINE,
        "baseline_recorded_reproduced": bool(reproduced),
        "decision": decision,
        "S69": {**s1._strip(ev["S69"]),  # noqa: SLF001
                "bot_by_port": s1._bot_port_recall(y, ev["S69"]["pred"], port),  # noqa: SLF001
                "by_capture_file": s1.group_summaries(y, ev["S69"]["pred"], files),
                "chronological_recall_deciles": s1.chronological_recall(y, ev["S69"]["pred"], rows)},
        "B0": {**s1._strip(ev["B0"]),  # noqa: SLF001
               "bot_by_port": s1._bot_port_recall(y, ev["B0"]["pred"], port),  # noqa: SLF001
               "by_capture_file": s1.group_summaries(y, ev["B0"]["pred"], files),
               "chronological_recall_deciles": s1.chronological_recall(y, ev["B0"]["pred"], rows)},
        "bootstrap_S69_minus_B0": block_bootstrap_paired(y, ev["B0"]["pred"], ev["S69"]["pred"], len(CLASS_ORDER),
                                                         **s1.BOOT),
        "partitions_read": sorted({e["partition"] for e in partition_access_record()}),
        "rows": int(len(y)),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    assert s1._active_snapshot(MODELS_DIR) == active_before, "active.json changed"  # noqa: SLF001
    out["active_json_unchanged"] = True
    RESULT_PATH.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    s1.log(f"written {RESULT_PATH}")


if __name__ == "__main__":
    main()
