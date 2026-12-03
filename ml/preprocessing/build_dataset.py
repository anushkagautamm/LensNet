"""Build the processed, split LensNet dataset from the raw CICIDS2017 CSVs.

Pipeline (every step is counted in the row ledger):

  1. Stream each raw file in chunks; normalise headers; verify and drop the
     duplicate ``Fwd Header Length`` column; convert values to numbers;
     normalise and map labels.
  2. Set aside Infiltration and Heartbleed rows (decision D1) - saved intact.
  3. Quarantine rows with physically impossible negative values (D5, Option A).
  4. Remove *all* occurrences of feature vectors that carry more than one
     class label (D3 + safeguard 1).
  5. Remove exact duplicate feature vectors, keeping the first occurrence in
     capture order (D2).
  6. Ordered block split 70/15/15 inside each (capture file, raw label) group (D4).
  7. Verify: no identical vector in two partitions; class / file balance.

Raw files are only ever read. Outputs go to ``data/processed/<version>/``.

Run from the project root:

    python -m ml.preprocessing.build_dataset
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import (
    CHUNK_SIZE,
    CLASS_ORDER,
    EXPECTED_COLUMN_COUNT,
    EXPECTED_RAW_FILES,
    RAW_DIR,
    LABEL_COLUMN,
    PROCESSED_DIR,
    RANDOM_SEED,
    RAW_TO_CLASS,
)
from ml.preprocessing.cleaning import (
    PARTITIONS,
    SENTINEL_VALUES,
    block_split,
    conflicting_vector_mask,
    cross_partition_overlap,
    duplicate_mask,
    feature_hashes,
    impossible_negative_mask,
)
from ml.preprocessing.io import discover_raw_files, iter_raw_chunks, to_numeric_with_report
from ml.preprocessing.labels import map_to_class, normalize_raw_label
from ml.preprocessing.schema import DUPLICATE_SUFFIX, count_differences

DATASET_VERSION = "cicids2017_v1"
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
EXCLUDED = "EXCLUDED"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while data := fh.read(1 << 20):
            h.update(data)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Step 1: stream raw files
# --------------------------------------------------------------------------
def load_raw(files: list[Path], expected_columns: int | None = EXPECTED_COLUMN_COUNT,
             chunk_size: int = CHUNK_SIZE) -> dict:
    X_parts, file_ids, rows, raw_labels = [], [], [], []
    feature_names = None
    conversion = {}
    dup_check = {}
    for fid, path in enumerate(files):
        print(f"  reading {path.name}")
        offset = 0
        for chunk in iter_raw_chunks(path, chunk_size=chunk_size, expected_columns=expected_columns):
            cols = [c for c in chunk.columns if c != LABEL_COLUMN and DUPLICATE_SUFFIX not in c]
            dups = [c for c in chunk.columns if DUPLICATE_SUFFIX in c]
            if feature_names is None:
                feature_names = cols
                conversion = {c: {"missing": 0, "infinite": 0, "unparseable": 0} for c in cols}
            elif cols != feature_names:
                raise ValueError(f"{path.name}: feature columns differ from the first file")
            block = np.empty((len(chunk), len(cols)), dtype=np.float64)
            for j, c in enumerate(cols):
                block[:, j], counts = to_numeric_with_report(chunk[c])
                for k, v in counts.items():
                    conversion[c][k] += v
            for d in dups:
                base = d.split(DUPLICATE_SUFFIX)[0]
                diff = count_differences(block[:, cols.index(base)], to_numeric_with_report(chunk[d])[0])
                dup_check.setdefault(path.name, {}).setdefault(d, 0)
                dup_check[path.name][d] += diff
                if diff:
                    raise ValueError(f"{path.name}: '{d}' differs from '{base}' in {diff} rows")
            if any(v["unparseable"] for v in conversion.values()):
                raise ValueError(f"{path.name}: unparseable numeric values found; aborting")
            X_parts.append(block.astype(np.float32))
            # keep sign information exactly: values that are negative in
            # float64 stay negative in float32
            file_ids.append(np.full(len(chunk), fid, dtype=np.int8))
            rows.append(np.arange(offset, offset + len(chunk), dtype=np.int32))
            raw_labels.append(chunk[LABEL_COLUMN].map(normalize_raw_label).to_numpy(dtype=object))
            offset += len(chunk)
    return {
        "X": np.concatenate(X_parts),
        "file_id": np.concatenate(file_ids),
        "source_row": np.concatenate(rows),
        "raw_label": np.concatenate(raw_labels),
        "feature_names": feature_names,
        "conversion": conversion,
        "duplicate_column_check": dup_check,
    }


# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------
def write_meta_csv(path: Path, data: dict, idx: np.ndarray, files: list[Path], extra: dict | None = None):
    df = pd.DataFrame({
        "row_id": idx,
        "source_file": np.array([f.name for f in files], dtype=object)[data["file_id"][idx]],
        "source_row": data["source_row"][idx],
        "raw_csv_line": data["source_row"][idx].astype(np.int64) + 2,  # 1-based, header is line 1
        "raw_label": data["raw_label"][idx],
        "class": data["class"][idx],
    })
    for k, v in (extra or {}).items():
        df[k] = v
    df.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def write_npz(path: Path, data: dict, idx: np.ndarray, with_y: bool = True):
    payload = {"X": data["X"][idx], "row_id": idx.astype(np.int64)}
    if with_y:
        payload["y"] = np.array([CLASS_ORDER.index(c) for c in data["class"][idx]], dtype=np.int8)
    np.savez_compressed(path, **payload)


def counts(series_like) -> dict:
    return {str(k): int(v) for k, v in pd.Series(series_like).value_counts().items()}


def class_by_file(data: dict, idx: np.ndarray, files: list[Path]) -> dict:
    df = pd.DataFrame({"file": data["file_id"][idx], "cls": data["class"][idx]})
    out = {}
    for (fid, cls), n in df.groupby(["file", "cls"]).size().items():
        out.setdefault(files[fid].name, {})[cls] = int(n)
    return out


# --------------------------------------------------------------------------
# Main build
# --------------------------------------------------------------------------
def build(
    out_dir: Path = PROCESSED_DIR / DATASET_VERSION,
    *,
    raw_dir: Path = RAW_DIR,
    expected_files: tuple[str, ...] = EXPECTED_RAW_FILES,
    expected_columns: int | None = EXPECTED_COLUMN_COUNT,
    chunk_size: int = CHUNK_SIZE,
) -> dict:
    """Build the processed dataset. Parameters exist so tests can use tiny synthetic CSVs."""
    t0 = time.time()
    files = discover_raw_files(raw_dir, expected=expected_files)
    hashes_before = {f.name: sha256_of(f) for f in files}

    print("Step 1: reading raw files")
    data = load_raw(files, expected_columns=expected_columns, chunk_size=chunk_size)
    X, names = data["X"], data["feature_names"]
    n_total = len(X)
    data["class"] = np.array(
        [c if c is not None else EXCLUDED for c in map(map_to_class, data["raw_label"])], dtype=object
    )
    ledger = [{"step": "raw rows read", "removed": 0, "remaining": n_total,
               "by_class_remaining": counts(data["class"])}]
    alive = np.ones(n_total, dtype=bool)

    def record(step: str, removed_mask: np.ndarray, note: str):
        nonlocal alive
        removed_idx = np.flatnonzero(removed_mask)
        alive &= ~removed_mask
        ledger.append({
            "step": step, "note": note,
            "removed": int(len(removed_idx)),
            "remaining": int(alive.sum()),
            "removed_by_raw_label": counts(data["raw_label"][removed_idx]),
            "removed_by_file": counts(np.array([files[i].name for i in data["file_id"][removed_idx]], dtype=object)),
            "by_class_remaining": counts(data["class"][alive]),
        })
        return removed_idx

    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Step 2: excluded labels -------------------------------------------
    print("Step 2: setting aside excluded labels")
    excl_mask = data["class"] == EXCLUDED
    excl_invalid, _ = impossible_negative_mask(X[excl_mask], names)
    excl_idx = record("set aside excluded labels (Infiltration, Heartbleed)", excl_mask,
                      "Saved intact to excluded_labels.*; not used for training or evaluation (D1)")
    write_npz(out_dir / "excluded_labels.npz", data, excl_idx, with_y=False)
    write_meta_csv(out_dir / "excluded_labels.csv", data, excl_idx, files,
                   {"has_impossible_negative": excl_invalid})

    # ---- Step 3: quarantine impossible values -------------------------------
    print("Step 3: quarantining impossible negative values")
    bad_rows, per_feature = impossible_negative_mask(X, names)
    q_mask = bad_rows & alive
    reasons = np.array(["; ".join(f for f, m in per_feature.items() if m[i]) for i in np.flatnonzero(q_mask)], dtype=object)
    q_idx = record("quarantine physically impossible negative values", q_mask,
                   "Saved intact to quarantine_invalid_values.* (D5 Option A)")
    write_npz(out_dir / "quarantine_invalid_values.npz", data, q_idx, with_y=False)
    write_meta_csv(out_dir / "quarantine_invalid_values.csv", data, q_idx, files, {"reason_features": reasons})

    # ---- Step 4: ambiguous vectors ------------------------------------------
    print("Step 4: removing ambiguous (conflicting-label) vectors")
    h = feature_hashes(X)
    alive_idx = np.flatnonzero(alive)
    conflict_local = conflicting_vector_mask(h[alive_idx], data["class"][alive_idx])
    conflict_mask = np.zeros(n_total, dtype=bool)
    conflict_mask[alive_idx[conflict_local]] = True
    n_conflict_vectors = int(len(np.unique(h[conflict_mask])))
    c_idx = record("remove all occurrences of ambiguous feature vectors", conflict_mask,
                   f"{n_conflict_vectors} distinct vectors appeared with more than one class (D3)")
    write_meta_csv(out_dir / "removed_ambiguous.csv", data, c_idx, files,
                   {"feature_hash": h[c_idx].astype(str)})

    # ---- Step 5: exact duplicates -------------------------------------------
    print("Step 5: removing exact duplicates")
    alive_idx = np.flatnonzero(alive)  # already in capture order (file, row)
    dup_local = duplicate_mask(h[alive_idx])
    dup_mask = np.zeros(n_total, dtype=bool)
    dup_mask[alive_idx[dup_local]] = True
    first_of = pd.Series(alive_idx, index=h[alive_idx]).groupby(level=0).first()
    d_idx = record("remove exact duplicate feature vectors (keep first in capture order)", dup_mask,
                   "Identity = equal float32 feature values (D2)")
    write_meta_csv(out_dir / "removed_duplicates.csv", data, d_idx, files,
                   {"duplicate_of_row_id": first_of.loc[h[d_idx]].to_numpy()})

    # ---- Step 6: split --------------------------------------------------------
    print("Step 6: ordered block split")
    keep = np.flatnonzero(alive)
    group = np.array([f"{fid}|{lab}" for fid, lab in zip(data["file_id"][keep], data["raw_label"][keep])], dtype=object)
    part = block_split(group, data["source_row"][keep], SPLIT_FRACTIONS)
    split_idx = {p: keep[part == i] for i, p in enumerate(PARTITIONS)}
    for p, idx in split_idx.items():
        write_npz(out_dir / f"{p}.npz", data, idx)
        write_meta_csv(out_dir / f"{p}_rows.csv", data, idx, files)

    # ---- Step 7: validation ---------------------------------------------------
    print("Step 7: validating split")
    overlap = cross_partition_overlap(X[keep], part, h[keep])
    full_before = np.flatnonzero(~excl_mask & ~q_mask & ~conflict_mask)  # before dedup
    bias = {}
    for cls in CLASS_ORDER:
        before = int((data["class"][full_before] == cls).sum())
        after = int((data["class"][keep] == cls).sum())
        bias[cls] = {"before_dedup": before, "after_dedup": after,
                     "retained_percent": round(100 * after / before, 2) if before else None}
    share = {
        "before_dedup": {k: round(100 * v / len(full_before), 3) for k, v in counts(data["class"][full_before]).items()},
        "after_dedup": {k: round(100 * v / len(keep), 3) for k, v in counts(data["class"][keep]).items()},
    }
    per_part = {p: counts(data["class"][idx]) for p, idx in split_idx.items()}
    missing_classes = {p: [c for c in CLASS_ORDER if c not in per_part[p]] for p in PARTITIONS}
    group_check = []
    gdf = pd.DataFrame({"g": group, "p": part})
    for g, sub in gdf.groupby("g"):
        fid, lab = g.split("|", 1)
        n = len(sub)
        group_check.append({
            "file": files[int(fid)].name, "raw_label": lab, "rows": n,
            "train": int((sub.p == 0).sum()), "val": int((sub.p == 1).sum()), "test": int((sub.p == 2).sum()),
        })

    hashes_after = {f.name: sha256_of(f) for f in files}
    validation = {
        "identical_vectors_across_partitions": overlap,
        "no_overlap": all(v == 0 for v in overlap.values()),
        "classes_missing_from_partition": missing_classes,
        "raw_files_unchanged": hashes_before == hashes_after,
        "dedup_retention_by_class": bias,
        "class_share_percent": share,
        "dedup_retention_by_file_and_class": {
            "before": class_by_file(data, full_before, files),
            "after": class_by_file(data, keep, files),
        },
        "split_groups": group_check,
    }

    manifest = {
        "dataset_version": DATASET_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "CICIDS2017 MachineLearningCSV (8 files)",
        "raw_files": [{"file": f.name, "sha256": hashes_before[f.name]} for f in files],
        "config": {
            "random_seed": RANDOM_SEED,
            "split_fractions": dict(zip(PARTITIONS, SPLIT_FRACTIONS)),
            "split_method": "ordered block split within (capture file, raw label) groups",
            "identity": "float32 feature equality (NaN==NaN, -0.0==0.0)",
            "raw_to_class": RAW_TO_CLASS,
            "class_order": list(CLASS_ORDER),
            "sentinel_values": dict(SENTINEL_VALUES),
        },
        "feature_names": names,
        "numeric_conversion": data["conversion"],
        "duplicate_column_check": data["duplicate_column_check"],
        "ledger": ledger,
        "partitions": {p: {"rows": int(len(idx)), "by_class": per_part[p]} for p, idx in split_idx.items()},
        "validation": validation,
        "files": sorted(p.name for p in out_dir.iterdir()),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    write_report(out_dir / "preprocessing_report.md", manifest)
    print(f"Done in {manifest['elapsed_seconds']}s -> {out_dir}")
    return manifest


# --------------------------------------------------------------------------
# Human-readable report
# --------------------------------------------------------------------------
def write_report(path: Path, m: dict) -> None:
    v = m["validation"]
    L = [f"# Preprocessing report — {m['dataset_version']}", "",
         f"Generated {m['created_utc']} by `python -m ml.preprocessing.build_dataset`.", "",
         "## Row ledger", "", "| Step | Removed | Remaining |", "|---|---:|---:|"]
    for s in m["ledger"]:
        L.append(f"| {s['step']} | {s['removed']:,} | {s['remaining']:,} |")
    L += ["", "### Rows removed per step, by raw label", ""]
    for s in m["ledger"][1:]:
        L.append(f"- **{s['step']}**: " + ", ".join(f"{k} {n:,}" for k, n in s["removed_by_raw_label"].items()))
    L += ["", "## Partitions", "", "| Class | Train | Validation | Test | Total |", "|---|---:|---:|---:|---:|"]
    for c in CLASS_ORDER:
        r = [m["partitions"][p]["by_class"].get(c, 0) for p in PARTITIONS]
        L.append(f"| {c} | {r[0]:,} | {r[1]:,} | {r[2]:,} | {sum(r):,} |")
    tot = [m["partitions"][p]["rows"] for p in PARTITIONS]
    L.append(f"| **Total** | {tot[0]:,} | {tot[1]:,} | {tot[2]:,} | {sum(tot):,} |")
    L += ["", "## Split validation", "",
          f"- Identical feature vectors across partitions: {v['identical_vectors_across_partitions']} "
          f"→ **{'PASS' if v['no_overlap'] else 'FAIL'}**",
          f"- Classes missing from a partition: {v['classes_missing_from_partition']}",
          f"- Raw files unchanged (SHA-256 before = after): **{v['raw_files_unchanged']}**",
          "", "### Duplicate-removal effect by class", "",
          "| Class | Before dedup | After dedup | Retained % | Share before % | Share after % |",
          "|---|---:|---:|---:|---:|---:|"]
    for c in CLASS_ORDER:
        b = v["dedup_retention_by_class"][c]
        L.append(f"| {c} | {b['before_dedup']:,} | {b['after_dedup']:,} | {b['retained_percent']} | "
                 f"{v['class_share_percent']['before_dedup'].get(c, 0)} | {v['class_share_percent']['after_dedup'].get(c, 0)} |")
    L += ["", "### Duplicate-removal effect by capture file and class", "",
          "| File | Class | Before | After | Retained % |", "|---|---|---:|---:|---:|"]
    before, after = v["dedup_retention_by_file_and_class"]["before"], v["dedup_retention_by_file_and_class"]["after"]
    for f in before:
        for c, n in before[f].items():
            a = after.get(f, {}).get(c, 0)
            L.append(f"| {f} | {c} | {n:,} | {a:,} | {round(100 * a / n, 2)} |")
    L += ["", "### Split per (capture file, raw label) group", "",
          "| File | Raw label | Rows | Train | Val | Test |", "|---|---|---:|---:|---:|---:|"]
    for g in v["split_groups"]:
        L.append(f"| {g['file']} | {g['raw_label']} | {g['rows']:,} | {g['train']:,} | {g['val']:,} | {g['test']:,} |")
    L += ["", "## Numeric conversion (raw values)", "",
          "| Feature | Missing | Infinite |", "|---|---:|---:|"]
    for f, c in m["numeric_conversion"].items():
        if c["missing"] or c["infinite"]:
            L.append(f"| {f} | {c['missing']:,} | {c['infinite']:,} |")
    L.append("")
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    build()
