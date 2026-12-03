"""Read-only, chunked access to the raw CICIDS2017 CSV files.

Nothing in this module ever writes to ``data/raw``. Files are opened in
read mode and parsed in chunks of ``CHUNK_SIZE`` rows so that at most one
chunk of one file is held in memory at a time.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from ml.config import CHUNK_SIZE, EXPECTED_COLUMN_COUNT, EXPECTED_RAW_FILES, LABEL_COLUMN, RAW_DIR
from ml.preprocessing.schema import normalize_headers

NAN_TOKENS = {"", "nan", "na", "null", "none"}
INF_TOKENS = {"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}


def discover_raw_files(
    raw_dir: Path = RAW_DIR, strict: bool = True, expected: tuple[str, ...] = EXPECTED_RAW_FILES
) -> list[Path]:
    """List the raw CSV files, checking them against the expected file set.

    ``expected`` also defines the processing order (capture-day order).
    """
    found = sorted(raw_dir.glob("*.csv"))
    names = {p.name for p in found}
    missing = sorted(set(expected) - names)
    unexpected = sorted(names - set(expected))
    if strict and (missing or unexpected):
        raise FileNotFoundError(
            f"Raw dataset mismatch. Missing: {missing}. Unexpected: {unexpected}."
        )
    # Keep chronological (capture-day) order rather than alphabetical order.
    order = {name: i for i, name in enumerate(expected)}
    return sorted(found, key=lambda p: order.get(p.name, len(order)))


def read_raw_header(path: Path) -> list[str]:
    """Return the raw (un-normalised) header row of a CSV file."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        return next(csv.reader(fh))


def iter_raw_chunks(
    path: Path, chunk_size: int = CHUNK_SIZE, expected_columns: int | None = EXPECTED_COLUMN_COUNT
) -> Iterator[pd.DataFrame]:
    """Yield the file as string-typed DataFrame chunks with normalised headers.

    Everything is read as text first so that we can see *exactly* which tokens
    fail numeric conversion instead of letting the parser guess silently.
    Rows with too many fields raise a parser error (fail loudly); rows with
    too few fields show up as missing values and are caught by validation.
    """
    raw_header = read_raw_header(path)
    if expected_columns is not None and len(raw_header) != expected_columns:
        raise ValueError(
            f"{path.name}: expected {expected_columns} columns, found {len(raw_header)}"
        )
    headers = normalize_headers(raw_header)
    if headers.count(LABEL_COLUMN) != 1:
        raise ValueError(f"{path.name}: expected exactly one '{LABEL_COLUMN}' column")

    reader = pd.read_csv(
        path,
        header=None,
        skiprows=1,
        names=headers,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8",
        chunksize=chunk_size,
        engine="c",
    )
    for chunk in reader:
        yield chunk


def to_numeric_with_report(col: pd.Series) -> tuple[np.ndarray, dict[str, int]]:
    """Convert a text column to float64 and count what had to be interpreted.

    Returns the float array (NaN for missing/unparseable, +/-inf kept as inf)
    and counts of ``missing`` (empty/NaN tokens), ``infinite`` and
    ``unparseable`` values. Unparseable values become NaN and are reported.
    """
    stripped = col.str.strip()
    values = pd.to_numeric(stripped, errors="coerce").to_numpy(dtype="float64")
    bad = np.isnan(values)
    counts = {"missing": 0, "infinite": 0, "unparseable": 0}
    if bad.any():
        tokens = stripped[bad].str.lower()
        is_nan_token = tokens.isin(NAN_TOKENS).to_numpy()
        is_inf_token = tokens.isin(INF_TOKENS).to_numpy()
        counts["missing"] = int(is_nan_token.sum())
        counts["unparseable"] = int((~is_nan_token & ~is_inf_token).sum())
        # to_numeric normally parses "Infinity" itself; handle it if it didn't.
        if is_inf_token.any():
            idx = np.flatnonzero(bad)[is_inf_token]
            values[idx] = np.where(tokens[is_inf_token].str.startswith("-"), -np.inf, np.inf)
    counts["infinite"] = int(np.isinf(values).sum())
    return values, counts
