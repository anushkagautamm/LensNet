"""Impossible-value detection, duplicate/ambiguity removal and leakage safeguards."""

import numpy as np

from ml.preprocessing.cleaning import (
    block_split,
    conflicting_vector_mask,
    cross_partition_overlap,
    duplicate_mask,
    feature_hashes,
    impossible_negative_mask,
)

NAMES = ["Flow Duration", "Init_Win_bytes_forward", "Flow Bytes/s"]


# ------------------------------------------------------- impossible values --
def test_sentinel_minus_one_is_allowed_but_other_negatives_are_not():
    X = np.array([
        [10, -1, 5.0],      # valid: -1 sentinel
        [10, -2, 5.0],      # invalid: -2 is not the sentinel
        [-1, 100, 5.0],     # invalid: negative duration
        [10, 100, np.inf],  # +inf is not "negative" (handled by imputation)
        [10, 100, np.nan],  # NaN is not "negative"
        [10, 100, -np.inf], # -inf is impossible
    ])
    rows, per_feature = impossible_negative_mask(X, NAMES)
    assert rows.tolist() == [False, True, True, False, False, True]
    assert set(per_feature) == {"Flow Duration", "Init_Win_bytes_forward", "Flow Bytes/s"}


# -------------------------------------------------------------- identity ----
def test_hash_treats_nan_equal_and_negative_zero_equal():
    X = np.array([[1.0, np.nan], [1.0, np.nan], [0.0, 2.0], [-0.0, 2.0], [1.0, 2.0]])
    h = feature_hashes(X)
    assert h[0] == h[1]
    assert h[2] == h[3]
    assert h[0] != h[4]


def test_conflicting_vectors_flag_all_occurrences():
    h = np.array([1, 1, 1, 2, 2, 3], dtype=np.uint64)
    y = np.array(["Benign", "Benign", "PortScan", "DoS", "DoS", "Bot"], dtype=object)
    assert conflicting_vector_mask(h, y).tolist() == [True, True, True, False, False, False]


def test_duplicate_mask_keeps_first_occurrence():
    h = np.array([5, 6, 5, 5, 7, 6], dtype=np.uint64)
    assert duplicate_mask(h).tolist() == [False, False, True, True, False, True]


# ------------------------------------------------------------- splitting ---
def test_block_split_is_ordered_and_per_group():
    groups = np.array(["A"] * 20 + ["B"] * 10, dtype=object)
    order = np.concatenate([np.arange(20)[::-1], np.arange(10)])  # A given in reverse order
    part = block_split(groups, order, (0.7, 0.15, 0.15))
    a_part = part[:20][::-1]  # back to capture order
    assert a_part.tolist() == [0] * 14 + [1] * 3 + [2] * 3
    b_part = part[20:]
    assert b_part.tolist() == [0] * 7 + [1] * 2 + [2] * 1 or b_part.tolist() == [0] * 7 + [1] * 1 + [2] * 2
    # contiguous blocks: train rows always precede val rows, which precede test rows
    assert (np.diff(a_part) >= 0).all() and (np.diff(b_part) >= 0).all()


def test_block_split_small_group_still_reaches_every_partition():
    part = block_split(np.array(["g"] * 3, dtype=object), np.arange(3))
    assert sorted(part.tolist()) == [0, 1, 2]


def test_block_split_is_deterministic():
    g = np.array(list("ABABABABAB" * 5), dtype=object)
    o = np.arange(50)
    assert (block_split(g, o) == block_split(g, o)).all()


# ------------------------------------------------------ leakage safeguards --
def test_cross_partition_overlap_detects_shared_vectors():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [1.0, 2.0], [5.0, 6.0]])
    part = np.array([0, 0, 2, 1])
    assert cross_partition_overlap(X, part) == {"train-val": 0, "train-test": 1, "val-test": 0}


def test_dedup_then_split_has_no_overlap():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 5, size=(200, 3)).astype(float)  # many repeats on purpose
    h = feature_hashes(base)
    keep = ~duplicate_mask(h)
    Xk = base[keep]
    part = block_split(np.zeros(len(Xk), dtype=object), np.arange(len(Xk)))
    assert set(cross_partition_overlap(Xk, part).values()) == {0}
