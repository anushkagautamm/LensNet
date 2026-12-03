"""Read-only audit of the raw CICIDS2017 files.

Verifies the preliminary findings recorded for the dataset and writes a JSON
quality report to ``data/metadata/raw_audit.json``. It never modifies raw data.

Run from the project root:

    python -m ml.preprocessing.audit
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import LABEL_COLUMN, METADATA_DIR
from ml.preprocessing.io import discover_raw_files, iter_raw_chunks, read_raw_header, to_numeric_with_report
from ml.preprocessing.labels import normalize_raw_label
from ml.preprocessing.schema import DUPLICATE_SUFFIX, normalize_headers


def sha256_of(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while data := fh.read(block):
            h.update(data)
    return h.hexdigest()


def count_data_lines(path: Path, block: int = 1 << 20) -> int:
    """Count non-empty lines after the header, independently of the CSV parser."""
    newlines = 0
    last = b""
    with path.open("rb") as fh:
        while data := fh.read(block):
            newlines += data.count(b"\n")
            last = data[-1:]
    lines = newlines + (1 if last not in (b"\n", b"") else 0)
    return lines - 1  # minus header


def audit(output: Path = METADATA_DIR / "raw_audit.json") -> dict:
    files = discover_raw_files()
    started = time.time()

    report: dict = {"files": [], "columns": {}, "duplicates": {}}
    feature_cols: list[str] | None = None
    col_stats: dict[str, dict] = {}
    hashes, label_ids, file_ids = [], [], []
    label_vocab: dict[str, int] = {}

    for file_idx, path in enumerate(files):
        print(f"[{time.time() - started:6.0f}s] auditing {path.name}")
        raw_header = read_raw_header(path)
        headers = normalize_headers(raw_header)
        dup_cols = [h for h in headers if DUPLICATE_SUFFIX in h]
        this_features = [h for h in headers if h != LABEL_COLUMN and DUPLICATE_SUFFIX not in h]
        if feature_cols is None:
            feature_cols = this_features
            col_stats = {
                c: {"missing": 0, "infinite": 0, "unparseable": 0, "negative": 0,
                    "min": np.inf, "max": -np.inf}
                for c in feature_cols
            }
        elif this_features != feature_cols:
            raise ValueError(f"{path.name}: feature columns differ from first file")

        info = {
            "file": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_of(path),
            "column_count": len(raw_header),
            "raw_header_has_leading_spaces": sum(h != h.strip() for h in raw_header),
            "duplicate_columns": {d: {"differing_rows": 0} for d in dup_cols},
            "data_lines": count_data_lines(path),
            "rows_parsed": 0,
            "rows_missing_label": 0,
            "raw_labels": Counter(),
            "normalized_labels": Counter(),
            "rows_with_any_missing": 0,
            "rows_with_any_infinite": 0,
        }

        for chunk in iter_raw_chunks(path):
            info["rows_parsed"] += len(chunk)
            labels_raw = chunk[LABEL_COLUMN]
            info["rows_missing_label"] += int((labels_raw.str.strip() == "").sum())
            info["raw_labels"].update(labels_raw.str.strip().tolist())
            norm = labels_raw.map(normalize_raw_label)
            info["normalized_labels"].update(norm.tolist())

            numeric = {}
            for c in feature_cols + dup_cols:
                values, counts = to_numeric_with_report(chunk[c])
                numeric[c] = values
                if c in col_stats:
                    s = col_stats[c]
                    for k in ("missing", "infinite", "unparseable"):
                        s[k] += counts[k]
                    finite = values[np.isfinite(values)]
                    if finite.size:
                        s["min"] = min(s["min"], float(finite.min()))
                        s["max"] = max(s["max"], float(finite.max()))
                        s["negative"] += int((finite < 0).sum())
            for d in dup_cols:
                base = d.split(DUPLICATE_SUFFIX)[0]
                a, b = numeric[base], numeric[d]
                same = (a == b) | (np.isnan(a) & np.isnan(b))
                info["duplicate_columns"][d]["differing_rows"] += int((~same).sum())

            feats = pd.DataFrame({c: numeric[c] for c in feature_cols})
            arr = feats.to_numpy()
            info["rows_with_any_missing"] += int(np.isnan(arr).any(axis=1).sum())
            info["rows_with_any_infinite"] += int(np.isinf(arr).any(axis=1).sum())

            hashes.append(pd.util.hash_pandas_object(feats, index=False).to_numpy())
            ids = norm.map(lambda x: label_vocab.setdefault(x, len(label_vocab)))
            label_ids.append(ids.to_numpy(dtype=np.int16))
            file_ids.append(np.full(len(chunk), file_idx, dtype=np.int8))

        info["line_count_matches_parsed_rows"] = info["data_lines"] == info["rows_parsed"]
        info["raw_labels"] = dict(info["raw_labels"].most_common())
        info["normalized_labels"] = dict(info["normalized_labels"].most_common())
        report["files"].append(info)

    # ---- global column statistics -------------------------------------------
    for c, s in col_stats.items():
        s["constant"] = bool(s["min"] == s["max"] and s["missing"] == 0 and s["infinite"] == 0)
        s["min"] = None if np.isinf(s["min"]) else s["min"]
        s["max"] = None if np.isinf(s["max"]) else s["max"]
    report["columns"] = col_stats
    report["feature_columns"] = feature_cols

    # ---- duplicate-record analysis ------------------------------------------
    print(f"[{time.time() - started:6.0f}s] duplicate analysis")
    h = np.concatenate(hashes)
    lab = np.concatenate(label_ids)
    fid = np.concatenate(file_ids)
    inv_vocab = {v: k for k, v in label_vocab.items()}

    # Exact duplicates of (features + label): combine hashes.
    combined = h ^ (lab.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15))
    uniq_c, first_c, counts_c = np.unique(combined, return_index=True, return_counts=True)
    is_first = np.zeros(len(combined), dtype=bool)
    is_first[first_c] = True
    dup_mask = ~is_first

    # Feature vectors (ignoring label) shared by more than one label.
    order = np.argsort(h, kind="stable")
    hs, ls = h[order], lab[order]
    boundaries = np.flatnonzero(np.diff(hs)) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(hs)]])
    group_min = np.minimum.reduceat(ls, starts)
    group_max = np.maximum.reduceat(ls, starts)
    conflict_groups = np.flatnonzero(group_min != group_max)
    conflict_rows = int(sum(ends[g] - starts[g] for g in conflict_groups))
    conflict_pairs: Counter = Counter()
    for g in conflict_groups:
        labs = sorted({inv_vocab[x] for x in ls[starts[g]:ends[g]]})
        conflict_pairs[" | ".join(labs)] += 1

    # Cross-file duplicates: same features+label appear in more than one file.
    sort_c = np.argsort(combined, kind="stable")
    cs, fs = combined[sort_c], fid[sort_c]
    b2 = np.flatnonzero(np.diff(cs)) + 1
    st2 = np.concatenate([[0], b2])
    fmin = np.minimum.reduceat(fs, st2)
    fmax = np.maximum.reduceat(fs, st2)

    dup_by_label = Counter(inv_vocab[x] for x in lab[dup_mask])
    total_by_label = Counter(inv_vocab[x] for x in lab)
    report["duplicates"] = {
        "total_rows": int(len(h)),
        "unique_feature_label_rows": int(len(uniq_c)),
        "redundant_exact_duplicate_rows": int(dup_mask.sum()),
        "duplicate_groups_spanning_multiple_files": int((fmin != fmax).sum()),
        "redundant_duplicates_by_label": {
            k: {"duplicates": v, "total": total_by_label[k],
                "unique_after_dedup": total_by_label[k] - v}
            for k, v in sorted(total_by_label.items(), key=lambda kv: -kv[1])
            for v in [dup_by_label.get(k, 0)]
        },
        "feature_vectors_with_conflicting_labels": {
            "groups": int(len(conflict_groups)),
            "rows_involved": conflict_rows,
            "label_combinations": dict(conflict_pairs.most_common()),
        },
        "note": "Hash-based (64-bit); collision probability is negligible at this scale.",
    }
    report["elapsed_seconds"] = round(time.time() - started, 1)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Audit written to {output}")
    return report


if __name__ == "__main__":
    audit()
