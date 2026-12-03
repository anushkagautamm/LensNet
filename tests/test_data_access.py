"""The test partition is locked and every access is logged."""

import json

import numpy as np
import pytest

from ml.data_access import TestPartitionLockedError, load_partition, load_partition_rows


@pytest.fixture
def dataset(tmp_path):
    d = tmp_path / "processed" / "ds"
    d.mkdir(parents=True)
    for p in ("train", "val", "test"):
        np.savez(d / f"{p}.npz", X=np.zeros((2, 3), np.float32), y=np.zeros(2, np.int8))
        (d / f"{p}_rows.csv").write_text("row_id,raw_label\n0,BENIGN\n1,BENIGN\n")
    return tmp_path / "processed", tmp_path / "log.jsonl"


def test_train_and_val_load_without_logging(dataset):
    processed, log = dataset
    for p in ("train", "val"):
        X, y = load_partition(p, dataset="ds", processed_dir=processed, log_path=log)
        assert X.shape == (2, 3)
    assert not log.exists()


@pytest.mark.parametrize("kwargs", [{}, {"final_evaluation": True}, {"purpose": "x"},
                                    {"final_evaluation": True, "purpose": "   "}])
def test_test_partition_is_locked(dataset, kwargs):
    processed, log = dataset
    with pytest.raises(TestPartitionLockedError):
        load_partition("test", dataset="ds", processed_dir=processed, log_path=log, **kwargs)
    with pytest.raises(TestPartitionLockedError):
        load_partition_rows("test", dataset="ds", processed_dir=processed, log_path=log, **kwargs)
    assert not log.exists()


def test_declared_final_evaluation_is_logged(dataset):
    processed, log = dataset
    X, _ = load_partition("test", final_evaluation=True, purpose="final report",
                          dataset="ds", processed_dir=processed, log_path=log)
    assert X.shape == (2, 3)
    entry = json.loads(log.read_text().strip().splitlines()[-1])
    assert entry["partition"] == "test" and entry["purpose"] == "final report"
    assert entry["caller"].startswith("test_data_access.py")


def test_unknown_partition_rejected(dataset):
    processed, log = dataset
    with pytest.raises(ValueError):
        load_partition("holdout", dataset="ds", processed_dir=processed, log_path=log)
