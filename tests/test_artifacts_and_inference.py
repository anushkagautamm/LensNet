"""Model saving/loading, single-flow inference and invalid-input handling.

Uses a tiny synthetic dataset and model - never the real 884 MB dataset.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from ml.artifacts import MANIFEST, MODEL_FILE, PREPROCESSOR_FILE, save_model_artifacts, set_active_version
from ml.config import CLASS_ORDER, RAW_TO_CLASS
from ml.inference.predictor import ArtifactIntegrityError, LensNetPredictor, load_active_predictor
from ml.preprocessing.transform import FeaturePreprocessor, InvalidFeatureVectorError

NAMES = ["Destination Port", "Flow Duration", "Bwd PSH Flags", "Flow Bytes/s", "Init_Win_bytes_forward"]
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def synthetic_data(n_per_class=40, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(len(CLASS_ORDER)):
        block = rng.normal(loc=c * 10, scale=1.0, size=(n_per_class, len(NAMES)))
        block = np.abs(block)
        block[:, 2] = 0.0  # constant feature -> must be dropped
        block[:, 4] = -1.0 if c % 2 else 100.0  # sentinel value
        X.append(block)
        y += [c] * n_per_class
    X = np.vstack(X)
    X[3, 3] = np.inf
    X[5, 3] = np.nan
    return X, np.array(y)


def make_artifacts(tmp_path: Path, estimator) -> tuple[Path, FeaturePreprocessor, np.ndarray]:
    X, y = synthetic_data()
    pp = FeaturePreprocessor().fit(X, NAMES)
    model = estimator.fit(pp.transform(X), y)
    version = f"test-{type(estimator).__name__.lower()}"
    out = save_model_artifacts(
        tmp_path / version, model_version=version, model=model, preprocessor=pp,
        label_mapping={"class_order": list(CLASS_ORDER), "benign_class": "Benign", "raw_to_class": RAW_TO_CLASS},
        model_config={"estimator": type(model).__name__, "feature_order": pp.kept_features},
        metrics={}, training_metadata={})
    set_active_version(tmp_path, version)
    return out, pp, X


@pytest.fixture(params=["rf", "hgb"])
def artifacts(request, tmp_path):
    est = (RandomForestClassifier(n_estimators=10, random_state=0) if request.param == "rf"
           else HistGradientBoostingClassifier(max_iter=20, random_state=0))
    return make_artifacts(tmp_path, est)


# ---------------------------------------------------------- save and load --
def test_saved_artifacts_reload_with_identical_predictions(artifacts, tmp_path):
    out, pp, X = artifacts
    predictor = load_active_predictor(tmp_path)
    assert predictor.feature_names == NAMES
    assert predictor.preprocessor.kept_features == pp.kept_features
    import joblib
    original = joblib.load(out / MODEL_FILE)
    expected = original.predict_proba(pp.transform(X[:20]))
    got = np.array([[predictor.predict(list(r))["scores"][c] for c in CLASS_ORDER] for r in X[:20]])
    assert np.allclose(expected, got, atol=1e-6)


def test_versions_are_immutable(artifacts, tmp_path):
    out, pp, _ = artifacts
    with pytest.raises(FileExistsError):
        save_model_artifacts(out, model_version="x", model=None, preprocessor=pp, label_mapping={},
                             model_config={}, metrics={}, training_metadata={})


def test_tampered_model_file_is_refused(artifacts, tmp_path):
    out, _, _ = artifacts
    with (out / MODEL_FILE).open("ab") as fh:
        fh.write(b"tampered")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256"):
        LensNetPredictor(out, trusted_root=tmp_path)


def test_tampered_preprocessor_is_refused(artifacts, tmp_path):
    out, _, _ = artifacts
    d = json.loads((out / PREPROCESSOR_FILE).read_text())
    d["medians"]["Flow Duration"] = 0.0
    (out / PREPROCESSOR_FILE).write_text(json.dumps(d))
    with pytest.raises(ArtifactIntegrityError):
        LensNetPredictor(out, trusted_root=tmp_path)


def test_model_outside_trusted_root_is_refused(artifacts, tmp_path):
    out, _, _ = artifacts
    with pytest.raises(ArtifactIntegrityError, match="trusted"):
        LensNetPredictor(out, trusted_root=tmp_path / "somewhere_else")


@pytest.mark.parametrize("bad", ["../../etc", "..", ".", "", "a..b", ".hidden", "a/b", "a\\b",
                                 "C:evil", "x" * 201, "-dash-first"])
def test_active_pointer_bad_version_names_rejected(tmp_path, bad):
    (tmp_path / "active.json").write_text(json.dumps({"model_version": bad}))
    with pytest.raises(ArtifactIntegrityError, match="Invalid model version"):
        load_active_predictor(tmp_path)


@pytest.mark.parametrize("good", ["lensnet-hgb-cicids2017_v1-20261113-035212", "v1.2.3", "a_b"])
def test_version_pattern_accepts_normal_names(good):
    from ml.inference.predictor import _VERSION_PATTERN
    assert _VERSION_PATTERN.match(good)


# ------------------------------------------------------------ batch API ----
def test_predict_batch_equals_single_predictions(artifacts, tmp_path):
    _, _, X = artifacts
    predictor = load_active_predictor(tmp_path)
    flows = [dict(zip(NAMES, r.tolist())) for r in X]
    batch = predictor.predict_batch(flows)
    single = [predictor.predict(f) for f in flows]
    assert [b["scores"] for b in batch] == [s["scores"] for s in single]
    assert [b["predicted_class"] for b in batch] == [s["predicted_class"] for s in single]
    assert predictor.predict_batch([]) == []


def test_predict_batch_names_the_invalid_flow(artifacts, tmp_path):
    _, _, X = artifacts
    predictor = load_active_predictor(tmp_path)
    flows = [dict(zip(NAMES, r.tolist())) for r in X[:5]]
    flows[3]["Flow Duration"] = -1.0
    with pytest.raises(InvalidFeatureVectorError, match="flow 3"):
        predictor.predict_batch(flows)
    with pytest.raises(InvalidFeatureVectorError):
        predictor.predict_batch(flows[0])  # a single mapping is not a batch


def test_missing_manifest_is_refused(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ArtifactIntegrityError, match=MANIFEST):
        LensNetPredictor(tmp_path / "empty", trusted_root=tmp_path)


# ------------------------------------------------------- single-flow input --
def test_single_flow_prediction_output_contract(artifacts, tmp_path):
    _, _, X = artifacts
    predictor = load_active_predictor(tmp_path)
    result = predictor.predict(dict(zip(NAMES, X[0].tolist())))
    assert set(result) == {"predicted_class", "is_attack", "scores", "score_type",
                           "model_version", "prediction_timestamp_utc"}
    assert result["predicted_class"] in CLASS_ORDER
    assert set(result["scores"]) == set(CLASS_ORDER)
    assert abs(sum(result["scores"].values()) - 1.0) < 1e-4
    assert "not a calibrated probability" in result["score_type"].lower()
    assert result["model_version"].startswith("test-")


def test_mapping_input_order_does_not_matter(artifacts, tmp_path):
    _, _, X = artifacts
    predictor = load_active_predictor(tmp_path)
    flow = dict(zip(NAMES, X[50].tolist()))
    reversed_flow = dict(reversed(list(flow.items())))
    assert predictor.predict(flow)["scores"] == predictor.predict(reversed_flow)["scores"]


def test_none_and_infinity_are_imputed_not_rejected(artifacts, tmp_path):
    _, _, X = artifacts
    predictor = load_active_predictor(tmp_path)
    flow = dict(zip(NAMES, X[0].tolist()))
    flow["Flow Bytes/s"] = None
    assert predictor.predict(flow)["predicted_class"] in CLASS_ORDER
    flow["Flow Bytes/s"] = float("inf")
    assert predictor.predict(flow)["predicted_class"] in CLASS_ORDER


# --------------------------------------------------------- invalid inputs --
@pytest.mark.parametrize("mutate, match", [
    (lambda f: f.pop("Flow Duration"), "Missing"),
    (lambda f: f.update({"Unknown Feature": 1.0}), "unexpected"),
    (lambda f: f.update({"Flow Duration": "fast"}), "numeric"),
    (lambda f: f.update({"Flow Duration": True}), "numeric"),
    (lambda f: f.update({"Flow Duration": -5.0}), "impossible negative"),
    (lambda f: f.update({"Init_Win_bytes_forward": -2.0}), "impossible negative"),
])
def test_invalid_mapping_input_rejected(artifacts, tmp_path, mutate, match):
    _, _, X = artifacts
    predictor = load_active_predictor(tmp_path)
    flow = dict(zip(NAMES, X[0].tolist()))
    mutate(flow)
    with pytest.raises(InvalidFeatureVectorError, match=match):
        predictor.predict(flow)


@pytest.mark.parametrize("bad", [[1.0, 2.0], list(range(10)), "not a vector", 42])
def test_invalid_sequence_input_rejected(artifacts, tmp_path, bad):
    predictor = load_active_predictor(tmp_path)
    with pytest.raises(InvalidFeatureVectorError):
        predictor.predict(bad)


def test_sentinel_minus_one_is_accepted(artifacts, tmp_path):
    _, _, X = artifacts
    predictor = load_active_predictor(tmp_path)
    flow = dict(zip(NAMES, X[0].tolist()))
    flow["Init_Win_bytes_forward"] = -1
    assert predictor.predict(flow)["predicted_class"] in CLASS_ORDER


# ------------------------------------------------- training/inference split --
def test_importing_inference_does_not_import_training():
    code = ("import sys, ml.inference; "
            "bad=[m for m in sys.modules if m.startswith('ml.training') or m=='ml.preprocessing.build_dataset']; "
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
