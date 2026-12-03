"""S1 building blocks: validation halves, access record, feature exclusion,
extra artefact files, confusion-matrix metrics, calibration and block bootstrap.

Synthetic data only.
"""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from ml.artifacts import MANIFEST, save_model_artifacts
from ml.config import CLASS_ORDER
from ml.data_access import (TestPartitionLockedError, load_partition, load_partition_rows,
                            partition_access_record, reset_access_record)
from ml.inference.predictor import LensNetPredictor
from ml.preprocessing.transform import FeaturePreprocessor
from ml.splits import (SplitIntegrityError, compute_validation_halves, halves_paths, load_validation_half,
                       write_validation_halves)
from ml.training.metrics import (block_bootstrap_paired, calibration_metrics, cm_counts, evaluate,
                                 summary_from_cm)


# ------------------------------------------------------------------ halves --
def _rows():
    # Interleaved groups, rows deliberately not sorted by source_row inside group "a".
    return pd.DataFrame({
        "source_file": ["f1", "f1", "f2", "f1", "f1", "f2", "f2", "f1", "f3"],
        "raw_label":   ["a",  "b",  "a",  "a",  "a",  "a",  "a",  "b",  "x"],
        "source_row":  [30,   5,    1,    10,   20,   2,    3,    6,    7],
    })


def test_halves_take_first_half_of_each_group_in_capture_order():
    sel, cal = compute_validation_halves(_rows())
    # group (f1,a): positions 0,3,4 with source_row 30,10,20 -> order 3,4,0 -> select [3]
    # group (f1,b): positions 1,7 -> select [1]
    # group (f2,a): positions 2,5,6 -> select [2]
    # group (f3,x): one row -> calibrate
    assert sel.tolist() == [1, 2, 3]
    assert cal.tolist() == [0, 4, 5, 6, 7, 8]


def test_halves_are_disjoint_and_complete():
    rng = np.random.default_rng(0)
    n = 500
    rows = pd.DataFrame({"source_file": rng.choice(["a", "b", "c"], n), "raw_label": rng.choice(["x", "y"], n),
                         "source_row": rng.permutation(n)})
    sel, cal = compute_validation_halves(rows)
    assert len(np.intersect1d(sel, cal)) == 0
    assert np.array_equal(np.sort(np.concatenate([sel, cal])), np.arange(n))
    # every selected row is earlier in capture order than every calibrate row of its group
    r = rows.assign(part=np.where(np.isin(np.arange(n), sel), "s", "c"))
    for _, g in r.groupby(["source_file", "raw_label"]):
        if (g.part == "s").any() and (g.part == "c").any():
            assert g[g.part == "s"].source_row.max() < g[g.part == "c"].source_row.min()


def test_halves_reject_missing_columns():
    with pytest.raises(ValueError):
        compute_validation_halves(pd.DataFrame({"source_file": ["a"], "raw_label": ["x"]}))


@pytest.fixture
def dataset(tmp_path):
    d = tmp_path / "processed" / "ds"
    d.mkdir(parents=True)
    rows = _rows()
    n = len(rows)
    X = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    for p in ("train", "val", "test"):
        np.savez(d / f"{p}.npz", X=X, y=np.arange(n, dtype=np.int8) % 2)
        rows.assign(row_id=np.arange(n)).to_csv(d / f"{p}_rows.csv", index=False)
    return tmp_path / "processed", d, tmp_path / "log.jsonl"


def test_write_and_load_halves_through_data_access(dataset):
    processed, d, log = dataset
    meta = write_validation_halves(d)
    assert meta["rows"] == {"val": 9, "val_select": 3, "val_calibrate": 6}
    assert write_validation_halves(d)["sha256"] == meta["sha256"]  # idempotent
    reset_access_record()
    Xs, _ = load_partition("val_select", dataset="ds", processed_dir=processed, log_path=log)
    Xv, _ = load_partition("val", dataset="ds", processed_dir=processed, log_path=log)
    assert np.array_equal(Xs, Xv[[1, 2, 3]])
    rows = load_partition_rows("val_calibrate", dataset="ds", processed_dir=processed, log_path=log)
    assert rows.row_id.tolist() == [0, 4, 5, 6, 7, 8]
    assert [(e["partition"], e["kind"]) for e in partition_access_record()] == [
        ("val_select", "features"), ("val", "features"), ("val_calibrate", "rows")]
    assert not log.exists()  # halves are not the locked test partition


def test_test_partition_still_locked_and_failed_access_not_recorded(dataset):
    processed, d, log = dataset
    reset_access_record()
    with pytest.raises(TestPartitionLockedError):
        load_partition("test", dataset="ds", processed_dir=processed, log_path=log)
    assert partition_access_record() == []


def test_halves_refuse_changed_dataset_and_tampered_index(dataset):
    _, d, _ = dataset
    write_validation_halves(d)
    np.savez(d / "val.npz", X=np.zeros((9, 3), np.float32), y=np.zeros(9, np.int8))
    with pytest.raises(SplitIntegrityError):
        load_validation_half(d, "val_select")


def test_halves_detect_tampered_index_and_refuse_overwrite(dataset):
    _, d, _ = dataset
    write_validation_halves(d)
    npz, _ = halves_paths(d)
    np.savez(npz, val_select=np.array([0]), val_calibrate=np.arange(1, 9))
    with pytest.raises(SplitIntegrityError):
        load_validation_half(d, "val_select")
    with pytest.raises(FileExistsError):
        write_validation_halves(d)


def test_unknown_half_name_rejected(dataset):
    _, d, _ = dataset
    write_validation_halves(d)
    with pytest.raises(ValueError):
        load_validation_half(d, "test")


# ------------------------------------------------------- feature exclusion --
NAMES = ["Destination Port", "Flow Duration", "Init_Win_bytes_forward", "Const"]


def _X(n=50, seed=0):
    rng = np.random.default_rng(seed)
    X = np.abs(rng.normal(size=(n, 4))) * 100
    X[:, 3] = 0.0
    return X


def test_exclude_removes_features_from_model_input_but_not_from_input_schema():
    pp = FeaturePreprocessor().fit(_X(), NAMES, exclude=["Destination Port", "Init_Win_bytes_forward"])
    assert pp.kept_features == ["Flow Duration"]
    assert pp.excluded_by_design == ["Destination Port", "Init_Win_bytes_forward"]
    assert pp.dropped_constant == ["Const"]
    assert pp.input_features == NAMES
    assert pp.transform(_X(5, 1)).shape == (5, 1)
    with pytest.raises(Exception):
        pp.transform(_X(5, 1)[:, :3])  # all 4 inputs still required


def test_exclude_unknown_feature_raises():
    with pytest.raises(ValueError):
        FeaturePreprocessor().fit(_X(), NAMES, exclude=["nope"])


def test_exclude_round_trip_and_old_json_still_loads(tmp_path):
    pp = FeaturePreprocessor().fit(_X(), NAMES, exclude=["Destination Port"])
    pp.save(tmp_path / "p.json")
    back = FeaturePreprocessor.load(tmp_path / "p.json")
    assert back.excluded_by_design == ["Destination Port"]
    assert np.array_equal(back.transform(_X(7, 2)), pp.transform(_X(7, 2)))
    d = json.loads((tmp_path / "p.json").read_text())
    del d["excluded_by_design"]  # Phase 1 files have no such key
    (tmp_path / "old.json").write_text(json.dumps(d))
    assert FeaturePreprocessor.load(tmp_path / "old.json").excluded_by_design == []


def test_reduced_feature_model_loads_through_predictor_with_extra_files(tmp_path):
    rng = np.random.default_rng(0)
    X = np.abs(rng.normal(size=(140, 4))) * 10
    X[:, 3] = 0
    y = np.repeat(np.arange(len(CLASS_ORDER)), 20)
    X[:, 1] += y * 50
    pp = FeaturePreprocessor().fit(X, NAMES, exclude=["Destination Port"])
    model = HistGradientBoostingClassifier(max_iter=5, random_state=0).fit(pp.transform(X), y)
    out = save_model_artifacts(
        tmp_path / "models" / "v-reduced", model_version="v-reduced", model=model, preprocessor=pp,
        label_mapping={"class_order": list(CLASS_ORDER), "benign_class": "Benign"},
        model_config={"feature_order": pp.kept_features}, metrics={}, training_metadata={},
        extra_files={"selection_log.json": {"partitions_read": ["train", "val_select"]}})
    manifest = json.loads((out / MANIFEST).read_text())
    assert "selection_log.json" in manifest["files"]
    pred = LensNetPredictor(out, trusted_root=tmp_path / "models")
    assert pred.predict(list(X[0]))["predicted_class"] in CLASS_ORDER
    (out / "selection_log.json").write_text("{}")  # tampering with an extra file is detected
    with pytest.raises(Exception):
        LensNetPredictor(out, trusted_root=tmp_path / "models")


@pytest.mark.parametrize("bad", ["manifest.json", "model.joblib", "../x.json", "sub/x.json", ".hidden.json", "x.txt"])
def test_extra_file_names_are_restricted(tmp_path, bad):
    pp = FeaturePreprocessor().fit(_X(), NAMES)
    with pytest.raises(ValueError):
        save_model_artifacts(tmp_path / "v", model_version="v", model=object(), preprocessor=pp,
                             label_mapping={}, model_config={}, metrics={}, training_metadata={},
                             extra_files={bad: {}})
    assert not (tmp_path / "v").exists()


# ---------------------------------------------------------------- metrics --
def _preds(n=3000, seed=0, err=0.1):
    rng = np.random.default_rng(seed)
    y = rng.choice(7, n, p=[.7, .1, .08, .06, .03, .02, .01])
    p = np.where(rng.random(n) < err, rng.integers(0, 7, n), y)
    return y, p


def test_summary_from_cm_matches_evaluate():
    y, p = _preds()
    s = summary_from_cm(cm_counts(y, p, 7))
    e = evaluate(y, p, CLASS_ORDER)
    assert s["macro_f1"] == pytest.approx(e["macro_f1"])
    assert s["attack_recall"] == pytest.approx(e["binary_view"]["attack_detection_recall"])
    assert s["benign_fpr"] == pytest.approx(e["binary_view"]["benign_false_positive_rate"])
    assert s["missed_attacks"] == e["binary_view"]["attack_false_negatives"]
    assert s["benign_false_alarms"] == e["binary_view"]["benign_false_positives"]


def test_calibration_metrics_perfect_and_overconfident():
    y = np.array([0, 1, 2, 1])
    perfect = np.eye(3)[y]
    c = calibration_metrics(y, perfect)
    assert c["ece_top_label"] == pytest.approx(0) and c["brier_multiclass"] == pytest.approx(0)
    wrong = np.eye(3)[[1, 1, 2, 1]] * 0.98 + 0.01  # one confident mistake
    c2 = calibration_metrics(y, wrong)
    # all four rows fall in one bin: confidence 0.99, accuracy 0.75
    assert c2["ece_top_label"] == pytest.approx(abs(0.75 - 0.99), abs=1e-9)
    assert c2["log_loss"] > 1.0


def test_block_bootstrap_identical_models_gives_zero_interval():
    y, p = _preds()
    r = block_bootstrap_paired(y, p, p, 7, block=100, n_boot=200)
    for m in r["metrics"].values():
        assert m["diff_b_minus_a"] == 0 and m["ci95"] == [0.0, 0.0] and not m["ci_excludes_0"]


def test_block_bootstrap_detects_clear_improvement_and_is_reproducible():
    y, worse = _preds(err=0.3, seed=1)
    _, better = _preds(err=0.02, seed=1)
    r1 = block_bootstrap_paired(y, worse, better, 7, block=100, n_boot=300, seed=5)
    r2 = block_bootstrap_paired(y, worse, better, 7, block=100, n_boot=300, seed=5)
    assert r1 == r2
    m = r1["metrics"]["macro_f1"]
    assert m["diff_b_minus_a"] > 0 and m["ci_excludes_0"] and m["ci95"][0] > 0
    assert r1["n_blocks"] == 30
