"""End-to-end test of the dataset build on tiny synthetic CSV files.

Checks the orchestration that unit tests of individual functions cannot:
row ledger, every raw row ending up in exactly one output file, removal
rules, label normalisation, split overlap and raw-file immutability.
"""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from ml.preprocessing.build_dataset import build
from ml.preprocessing.labels import UnknownLabelError

HEADER = [" Destination Port", " Flow Duration", " Fwd Header Length", " Init_Win_bytes_forward",
          " Flow Bytes/s", " Fwd Header Length", " Label"]
FILES = ("day1.csv", "day2.csv")


def row(port, dur, label, init_win=100, rate="5.0", hdr=20, hdr_dup=None):
    return [str(port), str(dur), str(hdr), str(init_win), rate, str(hdr if hdr_dup is None else hdr_dup), label]


def write(path, rows):
    lines = [",".join(HEADER)] + [",".join(r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def raw(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    day1 = [row(80, 1000 + i, "BENIGN") for i in range(30)]                    # rows 0-29
    day1.append(row(80, 1000, "BENIGN"))                                       # 30: duplicate of row 0
    day1 += [row(9999, 7, "BENIGN"), row(9999, 7, "PortScan")]                 # 31,32: ambiguous pair
    day1.append(row(80, -1, "BENIGN"))                                         # 33: impossible negative
    day1.append(row(443, 5, "BENIGN", init_win=-1))                            # 34: valid -1 sentinel
    day1.append(row(443, 6, "BENIGN", rate="Infinity"))                        # 35: infinite rate (kept)
    day1.append(row(443, 8, "Heartbleed"))                                     # 36: excluded label
    day1 += [row(22, 50 + i, "PortScan") for i in range(10)]                   # 37-46
    write(d / "day1.csv", day1)
    day2 = [row(8080, 2000 + i, "Web Attack � XSS") for i in range(6)]    # 0-5
    day2.append(row(80, 1001, "BENIGN"))                                       # 6: cross-file duplicate of day1 row 1
    day2 += [row(8080, 3000 + i, "Bot") for i in range(5)]                     # 7-11
    day2 += [row(53, 4000 + i, "BENIGN") for i in range(9)]                    # 12-20
    write(d / "day2.csv", day2)
    return d


def run(raw, tmp_path):
    return build(tmp_path / "out", raw_dir=raw, expected_files=FILES, expected_columns=len(HEADER), chunk_size=7)


def all_output_rows(out):
    frames = {f: pd.read_csv(out / f) for f in (
        "train_rows.csv", "val_rows.csv", "test_rows.csv", "excluded_labels.csv",
        "quarantine_invalid_values.csv", "removed_ambiguous.csv", "removed_duplicates.csv")}
    return frames


def test_ledger_and_every_row_accounted_for_once(raw, tmp_path):
    m = run(raw, tmp_path)
    removed = {s["step"].split(" (")[0]: s["removed"] for s in m["ledger"][1:]}
    assert m["ledger"][0]["remaining"] == 47 + 21
    assert list(removed.values()) == [1, 1, 2, 2]  # excluded, quarantine, ambiguous, duplicates
    frames = all_output_rows(tmp_path / "out")
    ids = np.concatenate([f["row_id"].to_numpy() for f in frames.values()])
    assert len(ids) == 68 and len(np.unique(ids)) == 68  # every raw row exactly once
    assert sum(p["rows"] for p in m["partitions"].values()) == m["ledger"][-1]["remaining"]


def test_removal_rules_hit_the_intended_rows(raw, tmp_path):
    run(raw, tmp_path)
    f = all_output_rows(tmp_path / "out")
    assert f["excluded_labels.csv"]["raw_label"].tolist() == ["Heartbleed"]
    q = f["quarantine_invalid_values.csv"]
    assert q["source_row"].tolist() == [33] and "Flow Duration" in q["reason_features"].iloc[0]
    amb = f["removed_ambiguous.csv"]
    assert sorted(amb["source_row"].tolist()) == [31, 32]  # BOTH occurrences removed
    dup = f["removed_duplicates.csv"].sort_values("source_file")
    assert list(zip(dup.source_file, dup.source_row)) == [("day1.csv", 30), ("day2.csv", 6)]
    kept = pd.concat([f["train_rows.csv"], f["val_rows.csv"], f["test_rows.csv"]])
    day1 = kept[kept.source_file == "day1.csv"].source_row
    assert {34, 35}.issubset(set(day1))  # sentinel -1 and +inf rows are kept
    assert "Web Attack - XSS" in set(kept.raw_label)  # U+FFFD normalised


def test_split_has_no_overlap_and_raw_files_unchanged(raw, tmp_path):
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.iterdir()}
    m = run(raw, tmp_path)
    v = m["validation"]
    assert v["no_overlap"] and v["raw_files_unchanged"]
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.iterdir()}
    for g in v["split_groups"]:  # ordered blocks: every group reaches all partitions
        assert g["train"] >= 1 and g["val"] >= 1 and g["test"] >= 1
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["feature_names"] == ["Destination Port", "Flow Duration", "Fwd Header Length",
                                         "Init_Win_bytes_forward", "Flow Bytes/s"]


def test_block_order_is_preserved(raw, tmp_path):
    run(raw, tmp_path)
    f = all_output_rows(tmp_path / "out")
    g = lambda name: f[name][(f[name].source_file == "day1.csv") & (f[name].raw_label == "BENIGN")].source_row
    assert g("train_rows.csv").max() < g("val_rows.csv").min() <= g("val_rows.csv").max() < g("test_rows.csv").min()


def test_non_identical_duplicate_column_aborts(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    write(d / "day1.csv", [row(80, 1, "BENIGN", hdr=20, hdr_dup=21)] + [row(80, 2 + i, "BENIGN") for i in range(5)])
    write(d / "day2.csv", [row(80, 100 + i, "BENIGN") for i in range(5)])
    with pytest.raises(ValueError, match="differs"):
        run(d, tmp_path)


def test_unknown_label_aborts(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    write(d / "day1.csv", [row(80, 1 + i, "BENIGN") for i in range(5)] + [row(80, 99, "Brand New Attack")])
    write(d / "day2.csv", [row(80, 100 + i, "BENIGN") for i in range(5)])
    with pytest.raises(UnknownLabelError):
        run(d, tmp_path)
