"""Validation select / calibrate halves (approved decision D7).

The validation partition is cut **inside every (source file, raw label) group**,
in capture order (``source_row``):

* ``val_select``    = the first ⌊n/2⌋ rows of each group: model selection,
  iteration counts, feature-set choice;
* ``val_calibrate`` = the remaining rows: calibration and thresholds (S2b),
  and held-out reporting in S1. Nothing is selected on it.

The halves are stored as an index file next to the dataset
(``<dataset>/splits/val_halves_v1.npz`` + ``.json``). The dataset files are
never modified. The JSON records the SHA-256 of ``val.npz`` and
``val_rows.csv``, so a rebuilt dataset cannot silently reuse stale indices.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ml.artifacts import sha256_file

SPLITS_SUBDIR = "splits"
VAL_HALVES_NAME = "val_halves_v1"
GROUP_COLUMNS = ("source_file", "raw_label")
ORDER_COLUMN = "source_row"


class SplitIntegrityError(RuntimeError):
    """The stored split does not belong to the current dataset files."""


def compute_validation_halves(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted row indices (into the partition) for (select, calibrate).

    Within each group, rows are ordered by ``source_row``; the first ⌊n/2⌋ go to
    select. A group of one row goes entirely to calibrate (⌊1/2⌋ = 0).
    """
    missing = [c for c in (*GROUP_COLUMNS, ORDER_COLUMN) if c not in rows.columns]
    if missing:
        raise ValueError(f"rows is missing columns {missing}")
    if rows[ORDER_COLUMN].isna().any():
        raise ValueError(f"{ORDER_COLUMN} contains missing values")
    sel, cal = [], []
    pos = np.arange(len(rows))
    for _, grp in rows.assign(_pos=pos).groupby(list(GROUP_COLUMNS), sort=False):
        ordered = grp.sort_values(ORDER_COLUMN, kind="mergesort")["_pos"].to_numpy()
        half = len(ordered) // 2
        sel.append(ordered[:half])
        cal.append(ordered[half:])
    sel_idx = np.sort(np.concatenate(sel)) if sel else np.array([], dtype=np.int64)
    cal_idx = np.sort(np.concatenate(cal)) if cal else np.array([], dtype=np.int64)
    return sel_idx.astype(np.int64), cal_idx.astype(np.int64)


def halves_paths(dataset_dir: Path) -> tuple[Path, Path]:
    d = Path(dataset_dir) / SPLITS_SUBDIR
    return d / f"{VAL_HALVES_NAME}.npz", d / f"{VAL_HALVES_NAME}.json"


def write_validation_halves(dataset_dir: Path) -> dict:
    """Create the index file. Refuses to overwrite an existing, different split."""
    dataset_dir = Path(dataset_dir)
    rows = pd.read_csv(dataset_dir / "val_rows.csv", usecols=[*GROUP_COLUMNS, ORDER_COLUMN])
    sel, cal = compute_validation_halves(rows)
    npz_path, meta_path = halves_paths(dataset_dir)
    meta = {
        "name": VAL_HALVES_NAME,
        "rule": "within each (source_file, raw_label) group of val, ordered by source_row: "
                "first floor(n/2) rows -> val_select, rest -> val_calibrate",
        "source_sha256": {"val.npz": sha256_file(dataset_dir / "val.npz"),
                          "val_rows.csv": sha256_file(dataset_dir / "val_rows.csv")},
        "rows": {"val": int(len(rows)), "val_select": int(len(sel)), "val_calibrate": int(len(cal))},
    }
    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as d:
            same = np.array_equal(d["val_select"], sel) and np.array_equal(d["val_calibrate"], cal)
        if not same:
            raise FileExistsError(f"{npz_path} exists with a different split; refusing to overwrite")
        return json.loads(meta_path.read_text(encoding="utf-8"))
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, val_select=sel, val_calibrate=cal)
    meta["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta["sha256"] = sha256_file(npz_path)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_validation_half(dataset_dir: Path, name: str) -> np.ndarray:
    """Indices of ``val_select`` or ``val_calibrate``, after integrity checks."""
    if name not in ("val_select", "val_calibrate"):
        raise ValueError(f"Unknown validation half {name!r}")
    dataset_dir = Path(dataset_dir)
    npz_path, meta_path = halves_paths(dataset_dir)
    if not npz_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"No validation split at {npz_path}; create it with "
                                "`python -m ml.training.s1_reliability split`")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if sha256_file(npz_path) != meta.get("sha256"):
        raise SplitIntegrityError(f"{npz_path.name} does not match its recorded SHA-256")
    if sha256_file(dataset_dir / "val.npz") != meta["source_sha256"]["val.npz"]:
        raise SplitIntegrityError("val.npz changed since the split was created")
    with np.load(npz_path, allow_pickle=False) as d:
        return d[name]
