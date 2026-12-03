"""Header normalisation and duplicate-column handling.

The raw CICIDS2017 CSV headers contain leading spaces (e.g. " Destination Port")
and one column name that appears twice ("Fwd Header Length" at zero-based
indices 34 and 55). This module turns raw headers into clean, unique names and
verifies that duplicated columns really are identical before one is removed.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np
import pandas as pd

DUPLICATE_SUFFIX = "__dup"


def normalize_header(name: str) -> str:
    """Strip surrounding whitespace, a UTF-8 BOM, and collapse inner whitespace.

    >>> normalize_header("  Flow   Bytes/s ")
    'Flow Bytes/s'
    """
    name = name.replace("﻿", "")
    return " ".join(name.split())


def normalize_headers(raw_headers: Iterable[str]) -> list[str]:
    """Normalise every header and make repeated names unique.

    The first occurrence keeps its name; later occurrences get a
    ``__dup<n>`` suffix (e.g. ``Fwd Header Length__dup1``) so that they can be
    compared against the original and then dropped.
    """
    seen: dict[str, int] = defaultdict(int)
    result = []
    for raw in raw_headers:
        name = normalize_header(raw)
        if not name:
            raise ValueError("Empty column header found in raw file")
        count = seen[name]
        result.append(name if count == 0 else f"{name}{DUPLICATE_SUFFIX}{count}")
        seen[name] += 1
    return result


def duplicate_groups(headers: list[str]) -> dict[str, list[str]]:
    """Return ``{original_name: [duplicate_names...]}`` for normalised headers."""
    groups: dict[str, list[str]] = {}
    for name in headers:
        if DUPLICATE_SUFFIX in name:
            base = name.split(DUPLICATE_SUFFIX)[0]
            groups.setdefault(base, []).append(name)
    return groups


def count_differences(a: np.ndarray, b: np.ndarray) -> int:
    """Number of positions where two numeric arrays differ (NaN == NaN)."""
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    return int((~same).sum())


def drop_verified_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop duplicate columns of a *numeric* frame, only after checking them.

    Returns the frame without the duplicates and ``{dropped_column: 0}``.
    Raises ``ValueError`` if any duplicate differs from its original in even
    one row, because silently dropping a non-identical column would lose
    information.
    """
    checked: dict[str, int] = {}
    for base, dups in duplicate_groups(list(df.columns)).items():
        for dup in dups:
            diff = count_differences(df[base].to_numpy(), df[dup].to_numpy())
            if diff:
                raise ValueError(
                    f"Column '{dup}' differs from '{base}' in {diff} rows; refusing to drop it"
                )
            checked[dup] = diff
    return df.drop(columns=list(checked)), checked
