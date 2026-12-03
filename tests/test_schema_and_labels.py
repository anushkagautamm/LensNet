"""Header normalisation, duplicate-column handling and label mapping."""

import numpy as np
import pandas as pd
import pytest

from ml.config import CLASS_ORDER, RAW_TO_CLASS
from ml.preprocessing.labels import UnknownLabelError, map_to_class, normalize_raw_label
from ml.preprocessing.schema import (
    drop_verified_duplicates,
    duplicate_groups,
    normalize_header,
    normalize_headers,
)


# ---------------------------------------------------------------- headers --
@pytest.mark.parametrize(
    "raw, expected",
    [
        (" Destination Port", "Destination Port"),
        ("Flow Bytes/s", "Flow Bytes/s"),
        ("  Fwd   Header Length ", "Fwd Header Length"),
        ("﻿Destination Port", "Destination Port"),
        (" Label", "Label"),
    ],
)
def test_normalize_header(raw, expected):
    assert normalize_header(raw) == expected


def test_normalize_headers_makes_duplicates_unique():
    raw = [" A", "Fwd Header Length", " B", " Fwd Header Length", "Label"]
    out = normalize_headers(raw)
    assert out == ["A", "Fwd Header Length", "B", "Fwd Header Length__dup1", "Label"]
    assert duplicate_groups(out) == {"Fwd Header Length": ["Fwd Header Length__dup1"]}


def test_normalize_headers_rejects_empty_header():
    with pytest.raises(ValueError):
        normalize_headers(["A", "  ", "Label"])


# ------------------------------------------------------- duplicate columns --
def test_identical_duplicate_column_is_dropped():
    df = pd.DataFrame({"X": [1.0, np.nan, 3.0], "X__dup1": [1.0, np.nan, 3.0], "Y": [0, 0, 1]})
    out, checked = drop_verified_duplicates(df)
    assert list(out.columns) == ["X", "Y"]
    assert checked == {"X__dup1": 0}


def test_non_identical_duplicate_column_is_refused():
    df = pd.DataFrame({"X": [1.0, 2.0, 3.0], "X__dup1": [1.0, 2.0, 4.0]})
    with pytest.raises(ValueError, match="differs"):
        drop_verified_duplicates(df)


# ------------------------------------------------------------------ labels --
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("BENIGN", "BENIGN"),
        ("  DoS Hulk ", "DoS Hulk"),
        ("Web Attack � Brute Force", "Web Attack - Brute Force"),  # bytes EF BF BD in raw file
        ("Web Attack – XSS", "Web Attack - XSS"),  # en dash
        ("Web Attack - Sql Injection", "Web Attack - Sql Injection"),
        ("Web Attack-XSS", "Web Attack - XSS"),
    ],
)
def test_normalize_raw_label(raw, expected):
    assert normalize_raw_label(raw) == expected


@pytest.mark.parametrize("bad", ["", "   "])
def test_empty_label_rejected(bad):
    with pytest.raises(UnknownLabelError):
        normalize_raw_label(bad)


@pytest.mark.parametrize(
    "raw, cls",
    [
        ("BENIGN", "Benign"),
        ("DoS Hulk", "DoS"),
        ("DoS GoldenEye", "DoS"),
        ("DoS slowloris", "DoS"),
        ("DoS Slowhttptest", "DoS"),
        ("DDoS", "DDoS"),
        ("PortScan", "PortScan"),
        ("FTP-Patator", "BruteForce"),
        ("SSH-Patator", "BruteForce"),
        ("Web Attack � Brute Force", "WebAttack"),
        ("Web Attack � XSS", "WebAttack"),
        ("Web Attack � Sql Injection", "WebAttack"),
        ("Bot", "Bot"),
    ],
)
def test_label_mapping(raw, cls):
    assert map_to_class(normalize_raw_label(raw)) == cls


@pytest.mark.parametrize("raw", ["Infiltration", "Heartbleed"])
def test_excluded_labels_map_to_none_not_to_another_class(raw):
    assert map_to_class(normalize_raw_label(raw)) is None


def test_unknown_label_raises():
    with pytest.raises(UnknownLabelError):
        map_to_class("Some New Attack")


def test_mapping_targets_are_exactly_the_approved_classes():
    targets = {c for c in RAW_TO_CLASS.values() if c is not None}
    assert targets == set(CLASS_ORDER)
    assert len(CLASS_ORDER) == 7
