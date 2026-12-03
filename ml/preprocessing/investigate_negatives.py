"""Read-only investigation of negative feature values (decision D5).

Quantifies, per feature, class and capture file, how many rows hold
negative values, separating the legitimate ``-1`` sentinel in
``Init_Win_bytes_*`` from physically impossible negatives (durations,
inter-arrival times, header lengths, ...).

Run from the project root:

    python -m ml.preprocessing.investigate_negatives
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from ml.config import LABEL_COLUMN, METADATA_DIR
from ml.preprocessing.io import discover_raw_files, iter_raw_chunks, to_numeric_with_report
from ml.preprocessing.labels import normalize_raw_label
from ml.preprocessing.schema import DUPLICATE_SUFFIX

# -1 means "no TCP window observed" in CICFlowMeter; it is not an error.
SENTINEL_COLUMNS = {"Init_Win_bytes_forward": -1.0, "Init_Win_bytes_backward": -1.0}


def investigate(output=METADATA_DIR / "negative_values_report.json") -> dict:
    started = time.time()
    by_feature_label: dict[str, Counter] = defaultdict(Counter)
    by_feature_file: dict[str, Counter] = defaultdict(Counter)
    values_seen: dict[str, Counter] = defaultdict(Counter)
    any_impossible_by_label: Counter = Counter()
    any_impossible_by_file: Counter = Counter()
    total_by_label: Counter = Counter()
    co_occurrence: Counter = Counter()
    sentinel_other_negatives: Counter = Counter()
    duration_relation: Counter = Counter()

    for path in discover_raw_files():
        print(f"[{time.time() - started:5.0f}s] {path.name}")
        for chunk in iter_raw_chunks(path):
            labels = chunk[LABEL_COLUMN].map(normalize_raw_label).to_numpy()
            total_by_label.update(labels)
            cols = [c for c in chunk.columns if c != LABEL_COLUMN and DUPLICATE_SUFFIX not in c]
            num = pd.DataFrame({c: to_numeric_with_report(chunk[c])[0] for c in cols})

            impossible = pd.DataFrame(False, index=num.index, columns=cols)
            for c in cols:
                neg = num[c].to_numpy() < 0
                if c in SENTINEL_COLUMNS:
                    sentinel_other_negatives[c] += int((neg & (num[c].to_numpy() != SENTINEL_COLUMNS[c])).sum())
                    neg = neg & (num[c].to_numpy() != SENTINEL_COLUMNS[c])
                if neg.any():
                    impossible[c] = neg
                    by_feature_label[c].update(labels[neg])
                    by_feature_file[c][path.name] += int(neg.sum())
                    values_seen[c].update(num[c].to_numpy()[neg].tolist())

            row_any = impossible.to_numpy().any(axis=1)
            any_impossible_by_label.update(labels[row_any])
            any_impossible_by_file[path.name] += int(row_any.sum())
            for idx in np.flatnonzero(row_any):
                feats = tuple(sorted(impossible.columns[impossible.iloc[idx].to_numpy()]))
                co_occurrence[" + ".join(feats)] += 1

            # How do negative IATs relate to flow duration?
            iat_neg = num["Flow IAT Min"].to_numpy() < 0
            dur = num["Flow Duration"].to_numpy()
            duration_relation["Flow IAT Min<0 & Flow Duration<0"] += int((iat_neg & (dur < 0)).sum())
            duration_relation["Flow IAT Min<0 & Flow Duration>=0"] += int((iat_neg & (dur >= 0)).sum())

    def top_values(counter: Counter, n: int = 10) -> dict:
        return {str(k): v for k, v in counter.most_common(n)}

    report = {
        "sentinel_columns": {c: {"sentinel": v, "other_negative_values": sentinel_other_negatives[c]}
                             for c, v in SENTINEL_COLUMNS.items()},
        "impossible_negative_by_feature": {
            c: {
                "rows": int(sum(by_feature_label[c].values())),
                "by_label": dict(by_feature_label[c].most_common()),
                "by_file": dict(by_feature_file[c].most_common()),
                "distinct_values": len(values_seen[c]),
                "most_common_values": top_values(values_seen[c]),
                "min": min(values_seen[c]),
            }
            for c in sorted(by_feature_label, key=lambda c: -sum(by_feature_label[c].values()))
        },
        "rows_with_any_impossible_negative": {
            "total": int(sum(any_impossible_by_label.values())),
            "by_label": {k: {"affected": v, "total": total_by_label[k],
                             "percent": round(100 * v / total_by_label[k], 3)}
                         for k, v in any_impossible_by_label.most_common()},
            "by_file": dict(any_impossible_by_file.most_common()),
        },
        "feature_co_occurrence_patterns": dict(co_occurrence.most_common(15)),
        "iat_vs_duration": dict(duration_relation),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Written {output}")
    return report


if __name__ == "__main__":
    investigate()
