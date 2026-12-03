"""FeaturePreprocessor: fit on train only, feature order, missing/inf handling, validation."""

import numpy as np
import pytest

from ml.preprocessing.transform import FeaturePreprocessor, InvalidFeatureVectorError

NAMES = ["Flow Duration", "Bwd PSH Flags", "Flow Bytes/s", "Init_Win_bytes_forward"]


@pytest.fixture
def train():
    return np.array([
        [10.0, 0.0, 100.0, -1.0],
        [20.0, 0.0, np.inf, 50.0],
        [30.0, 0.0, 300.0, 60.0],
        [40.0, 0.0, np.nan, 70.0],
    ])


def test_fit_drops_constant_and_learns_train_medians(train):
    pp = FeaturePreprocessor().fit(train, NAMES)
    assert pp.dropped_constant == ["Bwd PSH Flags"]
    assert pp.kept_features == ["Flow Duration", "Flow Bytes/s", "Init_Win_bytes_forward"]
    assert pp.medians["Flow Bytes/s"] == 200.0  # median of finite train values 100, 300
    assert pp.medians["Flow Duration"] == 25.0


def test_transform_imputes_inf_and_nan_with_train_median(train):
    pp = FeaturePreprocessor().fit(train, NAMES)
    out = pp.transform(np.array([[5.0, 0.0, np.inf, -1.0], [5.0, 0.0, np.nan, 10.0]]))
    assert out.shape == (2, 3)
    assert out[:, 1].tolist() == [200.0, 200.0]
    assert out[0, 2] == -1.0  # sentinel preserved
    assert out.dtype == np.float32


def test_statistics_come_from_training_data_only(train):
    pp = FeaturePreprocessor().fit(train, NAMES)
    medians_before = dict(pp.medians)
    pp.transform(np.full((3, 4), 1e9))  # transforming other data must not change fitted state
    assert pp.medians == medians_before


def test_transform_rejects_impossible_negative(train):
    pp = FeaturePreprocessor().fit(train, NAMES)
    with pytest.raises(InvalidFeatureVectorError, match="Flow Duration"):
        pp.transform(np.array([[-1.0, 0.0, 10.0, 5.0]]))


@pytest.mark.parametrize("bad", [np.zeros((1, 3)), np.zeros((1, 5)), [["a", "b", "c", "d"]]])
def test_transform_rejects_wrong_shape_or_type(train, bad):
    pp = FeaturePreprocessor().fit(train, NAMES)
    with pytest.raises(InvalidFeatureVectorError):
        pp.transform(bad)


def test_save_load_roundtrip_gives_identical_output(train, tmp_path):
    pp = FeaturePreprocessor().fit(train, NAMES)
    pp.save(tmp_path / "pp.json")
    loaded = FeaturePreprocessor.load(tmp_path / "pp.json")
    x = np.array([[12.0, 0.0, np.nan, 55.0]])
    assert np.array_equal(pp.transform(x), loaded.transform(x))
    assert loaded.kept_features == pp.kept_features  # feature order preserved
