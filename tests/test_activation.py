"""Safe activation and rollback (ml/activation.py). Synthetic models in a temp directory only."""

import json

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from ml.activation import activate_version, current_active_version
from ml.artifacts import ACTIVE_POINTER, save_model_artifacts, set_active_version
from ml.config import CLASS_ORDER
from ml.inference.predictor import ArtifactIntegrityError, load_active_predictor
from ml.preprocessing.transform import FeaturePreprocessor

NAMES = ["a", "b", "c", "d"]


def _save(models, version, seed):
    rng = np.random.default_rng(seed)
    X = np.abs(rng.normal(size=(140, 4))) * 10
    y = np.repeat(np.arange(len(CLASS_ORDER)), 20)
    X[:, 1] += y * 50
    pp = FeaturePreprocessor().fit(X, NAMES)
    m = HistGradientBoostingClassifier(max_iter=5, random_state=seed).fit(pp.transform(X), y)
    save_model_artifacts(models / version, model_version=version, model=m, preprocessor=pp,
                         label_mapping={"class_order": list(CLASS_ORDER), "benign_class": "Benign"},
                         model_config={"feature_order": pp.kept_features}, metrics={}, training_metadata={})
    return X


@pytest.fixture
def models(tmp_path):
    d = tmp_path / "models"
    _save(d, "v-old", 0)
    _save(d, "v-new", 1)
    set_active_version(d, "v-old")
    return d, tmp_path / "activation_log.jsonl"


def _hashes(d):
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in d.rglob("*") if p.is_file()
            and p.parent != d}


def test_activate_then_rollback(models):
    d, log = models
    before = _hashes(d)
    e1 = activate_version("v-new", "test", models_dir=d, log_path=log)
    assert current_active_version(d) == "v-new" and load_active_predictor(d).model_version == "v-new"
    assert e1["previous_version"] == "v-old"
    backup = d / e1["backup_file"]
    assert json.loads(backup.read_text())["model_version"] == "v-old"
    e2 = activate_version("v-old", "rollback", models_dir=d, log_path=log)
    assert load_active_predictor(d).model_version == "v-old" and e2["previous_version"] == "v-new"
    assert e1["backup_file"] != e2["backup_file"]
    assert _hashes(d) == before  # no model directory file touched
    assert [json.loads(x)["new_version"] for x in log.read_text().splitlines()] == ["v-new", "v-old"]


def test_tampered_target_is_never_activated(models):
    d, log = models
    (d / "v-new" / "metrics.json").write_text('{"tampered": true}')
    with pytest.raises(ArtifactIntegrityError):
        activate_version("v-new", "test", models_dir=d, log_path=log)
    assert current_active_version(d) == "v-old"
    assert not log.exists() and not list(d.glob(f"{ACTIVE_POINTER}.bak-*"))


@pytest.mark.parametrize("bad", ["", "..", "../v-new", "v/new"])
def test_bad_names_and_missing_reason_rejected(models, bad):
    d, log = models
    with pytest.raises((ArtifactIntegrityError, ValueError)):
        activate_version(bad, "x", models_dir=d, log_path=log)
    with pytest.raises(ValueError):
        activate_version("v-new", "  ", models_dir=d, log_path=log)
    assert current_active_version(d) == "v-old"
