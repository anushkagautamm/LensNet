"""Pure, testable cleaning and splitting functions.

These functions operate on NumPy arrays only. They never read or write files,
so they can be unit-tested with small synthetic data. The orchestration
(reading raw files, writing outputs) lives in ``build_dataset.py``.

Identity of feature vectors
---------------------------
Two flows are considered *identical* when their feature values are equal
after conversion to float32 - the precision the models actually use
(scikit-learn trees convert input to float32 internally). NaN is treated as
equal to NaN and -0.0 as equal to 0.0. Equality is checked with a 64-bit hash
and, where it matters for the leakage guarantee, confirmed byte-for-byte.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

# CICFlowMeter writes -1 when no TCP window was observed. This is a
# legitimate "not available" marker, not an error.
SENTINEL_VALUES: Mapping[str, float] = {
    "Init_Win_bytes_forward": -1.0,
    "Init_Win_bytes_backward": -1.0,
}

PARTITIONS = ("train", "val", "test")


# ------------------------------------------------------------ validity -----
def impossible_negative_mask(
    X: np.ndarray, feature_names: Sequence[str], sentinels: Mapping[str, float] = SENTINEL_VALUES
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Find rows holding physically impossible negative values.

    Every CICIDS2017 feature is a count, size, duration, rate or flag and so
    cannot be negative, except the documented sentinel values. NaN and +inf
    are *not* flagged here (they are handled by imputation); -inf is.

    Returns ``(row_mask, per_feature_masks)`` where ``per_feature_masks`` only
    contains features that have at least one impossible value.
    """
    row_mask = np.zeros(X.shape[0], dtype=bool)
    per_feature: dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore"):
        for j, name in enumerate(feature_names):
            col = X[:, j]
            neg = col < 0
            if name in sentinels:
                neg &= col != sentinels[name]
            if neg.any():
                per_feature[name] = neg
                row_mask |= neg
    return row_mask, per_feature


# ------------------------------------------------------------- identity ----
def canonical_float32(X: np.ndarray) -> np.ndarray:
    """Float32 copy with a single NaN bit pattern and -0.0 turned into 0.0."""
    Xc = np.asarray(X, dtype=np.float32) + np.float32(0.0)  # -0.0 + 0.0 == +0.0
    Xc[np.isnan(Xc)] = np.float32(np.nan)
    return Xc


def feature_hashes(X: np.ndarray) -> np.ndarray:
    """64-bit hash per row of the canonical float32 feature matrix."""
    Xc = canonical_float32(X)
    return pd.util.hash_pandas_object(pd.DataFrame(Xc), index=False).to_numpy(dtype=np.uint64)


def conflicting_vector_mask(hashes: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Rows whose feature vector occurs with more than one label.

    *All* occurrences of an ambiguous vector are flagged (approved
    safeguard 1), not just the minority-label ones.
    """
    df = pd.DataFrame({"h": hashes, "y": labels})
    n_labels = df.groupby("h")["y"].transform("nunique").to_numpy()
    return n_labels > 1


def duplicate_mask(hashes: np.ndarray) -> np.ndarray:
    """Rows that repeat an earlier row's feature vector (first one is kept).

    Input order defines "first", so callers pass rows in capture order.
    """
    return pd.Series(hashes).duplicated(keep="first").to_numpy()


# ------------------------------------------------------------- splitting ---
def block_split(
    group_keys: np.ndarray,
    order_keys: np.ndarray,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> np.ndarray:
    """Ordered block split inside every group.

    Within each group (e.g. capture file + raw label), rows are sorted by
    ``order_keys`` (their original row position). The first ``fractions[0]``
    go to train, the next ``fractions[1]`` to validation, the rest to test.
    Returns an int8 array: 0=train, 1=val, 2=test.

    Groups with at least 3 rows always get at least one row in each
    partition, so every class is present in train, validation and test.
    """
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("Split fractions must sum to 1")
    assignment = np.full(len(group_keys), -1, dtype=np.int8)
    df = pd.DataFrame({"g": group_keys, "o": order_keys, "i": np.arange(len(group_keys))})
    for _, grp in df.groupby("g", sort=False):
        idx = grp.sort_values("o")["i"].to_numpy()
        n = len(idx)
        n_train = int(round(n * fractions[0]))
        n_val = int(round(n * fractions[1]))
        if n >= 3:
            n_train = min(max(n_train, 1), n - 2)
            n_val = min(max(n_val, 1), n - n_train - 1)
        else:
            n_train, n_val = n, 0
        assignment[idx[:n_train]] = 0
        assignment[idx[n_train:n_train + n_val]] = 1
        assignment[idx[n_train + n_val:]] = 2
    assert (assignment >= 0).all()
    return assignment


def cross_partition_overlap(
    X: np.ndarray, partition: np.ndarray, hashes: np.ndarray | None = None
) -> dict[str, int]:
    """Count feature vectors shared between partitions (should all be 0).

    Uses hashes to find candidates and confirms each candidate byte-for-byte,
    so a hash collision can never hide or invent an overlap.
    """
    if hashes is None:
        hashes = feature_hashes(X)
    Xc = canonical_float32(X)
    result = {}
    names = dict(enumerate(PARTITIONS))
    for a, b in ((0, 1), (0, 2), (1, 2)):
        ia = np.flatnonzero(partition == a)
        ib = np.flatnonzero(partition == b)
        common = np.intersect1d(hashes[ia], hashes[ib])
        confirmed = 0
        if common.size:
            lookup_a: dict[int, list[int]] = {}
            for i in ia[np.isin(hashes[ia], common)]:
                lookup_a.setdefault(int(hashes[i]), []).append(i)
            for j in ib[np.isin(hashes[ib], common)]:
                if any(Xc[i].tobytes() == Xc[j].tobytes() for i in lookup_a[int(hashes[j])]):
                    confirmed += 1
        result[f"{names[a]}-{names[b]}"] = confirmed
    return result


def count_table(*keys: Iterable) -> dict:
    """Small helper: nested-dict counts for reporting."""
    s = pd.Series(1, index=pd.MultiIndex.from_arrays([np.asarray(k) for k in keys]))
    return s.groupby(level=list(range(len(keys)))).sum().to_dict()
