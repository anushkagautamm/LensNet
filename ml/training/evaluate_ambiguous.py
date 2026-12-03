"""Effect of the removed *ambiguous* flows on reported metrics (Phase 2A finding H4).

Phase 1 removed every feature vector that appeared with more than one class
(7,144 rows) from ALL partitions, using labels. That makes the evaluation sets
slightly easier than real traffic. This script puts those rows back into the
time period they belong to and re-evaluates the frozen active model.

* Validation period: evaluated now.
* Test period: only counted. Evaluating it would touch the locked test set,
  so it is deferred to the logged final evaluation.

Period assignment uses only train/val provenance: within each (file, raw
label) group, an ambiguous row whose source row lies between the first and
last validation row is "validation period"; after the last validation row it
is "test period"; before the first validation row it is "train period".

    python -m ml.training.evaluate_ambiguous
"""

from __future__ import annotations

import json
import os
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ml.config import CLASS_ORDER, LABEL_COLUMN, METADATA_DIR, PROCESSED_DIR  # noqa: E402
from ml.data_access import load_partition, load_partition_rows  # noqa: E402
from ml.inference.predictor import load_active_predictor  # noqa: E402
from ml.preprocessing.io import discover_raw_files, iter_raw_chunks, to_numeric_with_report  # noqa: E402
from ml.preprocessing.schema import DUPLICATE_SUFFIX  # noqa: E402
from ml.training.metrics import evaluate  # noqa: E402

DATA = PROCESSED_DIR / "cicids2017_v1"
OUT = METADATA_DIR / "ambiguous_flow_evaluation.json"


def assign_periods(amb: pd.DataFrame, train_rows: pd.DataFrame, val_rows: pd.DataFrame) -> pd.Series:
    bounds = val_rows.groupby(["source_file", "raw_label"])["source_row"].agg(["min", "max"])
    period = []
    for f, lab, r in zip(amb.source_file, amb.raw_label, amb.source_row):
        if (f, lab) not in bounds.index:
            period.append("no_validation_block")
            continue
        lo, hi = bounds.loc[(f, lab)]
        period.append("train" if r < lo else "val" if r <= hi else "test")
    return pd.Series(period, index=amb.index)


def read_rows(wanted: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    """Re-read specific raw rows (file, source_row) as float32 features, in ``wanted`` order."""
    out = np.full((len(wanted), len(feature_names)), np.nan, dtype=np.float32)
    pos = {(f, r): i for i, (f, r) in enumerate(zip(wanted.source_file, wanted.source_row))}
    found = 0
    for path in discover_raw_files():
        if path.name not in set(wanted.source_file):
            continue
        offset = 0
        for chunk in iter_raw_chunks(path):
            rows = np.arange(offset, offset + len(chunk))
            hit = [i for i, r in enumerate(rows) if (path.name, r) in pos]
            if hit:
                sub = chunk.iloc[hit]
                cols = [c for c in sub.columns if c != LABEL_COLUMN and DUPLICATE_SUFFIX not in c]
                assert cols == feature_names
                block = np.column_stack([to_numeric_with_report(sub[c])[0] for c in cols]).astype(np.float32)
                for k, i in enumerate(hit):
                    out[pos[(path.name, rows[i])]] = block[k]
                    found += 1
            offset += len(chunk)
    assert found == len(wanted), f"found {found} of {len(wanted)} rows"
    return out


def main() -> None:
    pred = load_active_predictor()
    names = pred.feature_names
    amb = pd.read_csv(DATA / "removed_ambiguous.csv")
    cols = ["source_file", "source_row", "raw_label"]
    amb["period"] = assign_periods(amb, load_partition_rows("train", columns=cols),
                                   load_partition_rows("val", columns=cols))
    counts = amb.groupby(["period", "class"]).size().unstack(fill_value=0)

    val_amb = amb[amb.period == "val"].reset_index(drop=True)
    Xa = read_rows(val_amb, names)
    ya = np.array([CLASS_ORDER.index(c) for c in val_amb["class"]], dtype=np.int8)
    Xv, yv = load_partition("val")

    pp, model = pred.preprocessor, pred.model
    pv = model.predict(pp.transform(Xv))
    pa = model.predict(pp.transform(Xa))
    without = evaluate(yv, pv, CLASS_ORDER)
    with_amb = evaluate(np.concatenate([yv, ya]), np.concatenate([pv, pa]), CLASS_ORDER)

    def summary(m):
        b = m["binary_view"]
        return {"macro_f1": round(m["macro_f1"], 4), "accuracy": round(m["accuracy"], 5),
                "attack_detection_recall": round(b["attack_detection_recall"], 5),
                "benign_false_positive_rate": round(b["benign_false_positive_rate"], 6),
                "per_class_f1": {c: round(v["f1"], 4) for c, v in m["per_class"].items()}}

    report = {
        "model_version": pred.model_version,
        "ambiguous_rows_total": int(len(amb)),
        "ambiguous_rows_by_period_and_class": {p: {c: int(n) for c, n in r.items() if n}
                                               for p, r in counts.iterrows()},
        "validation": {
            "without_ambiguous (as reported)": summary(without),
            "with_validation_period_ambiguous": summary(with_amb),
            "ambiguous_rows_added": int(len(val_amb)),
            "accuracy_on_ambiguous_rows_alone": round(float((pa == ya).mean()), 4) if len(ya) else None,
        },
        "test": "Not evaluated: the test set is locked. Test-period ambiguous rows are counted above; "
                "their evaluation is part of the logged final evaluation.",
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
