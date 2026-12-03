"""Single entry point for loading processed dataset partitions.

The **test partition is locked**. It can only be read with
``final_evaluation=True`` and a written ``purpose``, and every such read is
appended to ``data/metadata/test_access_log.jsonl`` (time, purpose, caller).
This makes it visible, and reviewable, whenever test data has been touched,
so that test results cannot quietly be used for tuning.

Two further partitions are derived from ``val`` without changing any dataset
file (decision D7, see ``ml.splits``): ``val_select`` and ``val_calibrate``.

Every successful load is also noted in an in-process **access record**
(``partition_access_record()``), so a training run can save exactly which
partitions it read (for example, to show that selection used only ``train``
and ``val_select``).
"""

from __future__ import annotations

import inspect
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import METADATA_DIR, PROCESSED_DIR

DEFAULT_DATASET = "cicids2017_v1"
LOCKED_PARTITIONS = {"test"}
VAL_HALVES = {"val_select", "val_calibrate"}
OPEN_PARTITIONS = {"train", "val"} | VAL_HALVES
TEST_ACCESS_LOG = METADATA_DIR / "test_access_log.jsonl"

_ACCESS_RECORD: list[dict] = []


def partition_access_record() -> list[dict]:
    """Partitions read in this process so far (copy), oldest first."""
    return [dict(e) for e in _ACCESS_RECORD]


def reset_access_record() -> None:
    _ACCESS_RECORD.clear()


def _record(name: str, kind: str, dataset_dir: Path) -> None:
    _ACCESS_RECORD.append({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "partition": name, "kind": kind, "dataset": dataset_dir.name})


class TestPartitionLockedError(PermissionError):
    """Raised when locked test data is requested outside a declared final evaluation."""

    __test__ = False  # not a pytest test class despite the name


def _check_access(name: str, final_evaluation: bool, purpose: str | None, dataset_dir: Path, log_path: Path) -> None:
    if name in OPEN_PARTITIONS:
        return
    if name not in LOCKED_PARTITIONS:
        raise ValueError(f"Unknown partition {name!r}")
    if not final_evaluation or not purpose or not purpose.strip():
        raise TestPartitionLockedError(
            "The test partition is locked. Pass final_evaluation=True and a purpose; "
            "the access will be logged.")
    caller = inspect.stack()[2]
    entry = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partition": name,
        "dataset": dataset_dir.name,
        "purpose": purpose.strip(),
        "caller": f"{Path(caller.filename).name}:{caller.function}",
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def load_partition(
    name: str,
    *,
    final_evaluation: bool = False,
    purpose: str | None = None,
    dataset: str = DEFAULT_DATASET,
    processed_dir: Path = PROCESSED_DIR,
    log_path: Path = TEST_ACCESS_LOG,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(X, y)`` for a partition (features as stored: 77 raw columns, float32)."""
    dataset_dir = processed_dir / dataset
    _check_access(name, final_evaluation, purpose, dataset_dir, log_path)
    if name in VAL_HALVES:
        from ml.splits import load_validation_half
        idx = load_validation_half(dataset_dir, name)
        with np.load(dataset_dir / "val.npz", allow_pickle=False) as d:
            X, y = d["X"][idx], d["y"][idx]
    else:
        with np.load(dataset_dir / f"{name}.npz", allow_pickle=False) as d:
            X, y = d["X"], d["y"]
    _record(name, "features", dataset_dir)
    return X, y


def load_partition_rows(
    name: str,
    *,
    columns: list[str] | None = None,
    final_evaluation: bool = False,
    purpose: str | None = None,
    dataset: str = DEFAULT_DATASET,
    processed_dir: Path = PROCESSED_DIR,
    log_path: Path = TEST_ACCESS_LOG,
) -> pd.DataFrame:
    """Return the provenance rows (source file, row, label) of a partition."""
    dataset_dir = processed_dir / dataset
    _check_access(name, final_evaluation, purpose, dataset_dir, log_path)
    if name in VAL_HALVES:
        from ml.splits import load_validation_half
        idx = load_validation_half(dataset_dir, name)
        rows = pd.read_csv(dataset_dir / "val_rows.csv", usecols=columns).iloc[idx].reset_index(drop=True)
    else:
        rows = pd.read_csv(dataset_dir / f"{name}_rows.csv", usecols=columns)
    _record(name, "rows", dataset_dir)
    return rows
