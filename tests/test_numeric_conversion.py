"""Missing and infinite value detection during numeric conversion."""

import numpy as np
import pandas as pd

from ml.preprocessing.io import iter_raw_chunks, to_numeric_with_report


def test_to_numeric_counts_missing_infinite_and_unparseable():
    col = pd.Series(["1", " 2.5 ", "", "NaN", "Infinity", "-Infinity", "inf", "abc"])
    values, counts = to_numeric_with_report(col)
    assert values[0] == 1.0 and values[1] == 2.5
    assert np.isnan(values[2]) and np.isnan(values[3]) and np.isnan(values[7])
    assert values[4] == np.inf and values[5] == -np.inf and values[6] == np.inf
    assert counts == {"missing": 2, "infinite": 3, "unparseable": 1}


def test_iter_raw_chunks_normalises_headers_and_reads_text(tmp_path):
    p = tmp_path / "sample.csv"
    p.write_text(
        " Destination Port, Flow Bytes/s, Fwd Header Length, Fwd Header Length, Label\n"
        "80,Infinity,20,20,BENIGN\n"
        "443,NaN,40,40,DDoS\n",
        encoding="utf-8",
    )
    chunks = list(iter_raw_chunks(p, chunk_size=1, expected_columns=5))
    assert len(chunks) == 2
    assert list(chunks[0].columns) == [
        "Destination Port", "Flow Bytes/s", "Fwd Header Length", "Fwd Header Length__dup1", "Label"
    ]
    assert chunks[0]["Flow Bytes/s"].iloc[0] == "Infinity"  # kept as text for transparent conversion


def test_iter_raw_chunks_rejects_wrong_column_count(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("A,B,Label\n1,2,BENIGN\n", encoding="utf-8")
    import pytest

    with pytest.raises(ValueError, match="expected 79 columns"):
        list(iter_raw_chunks(p))
