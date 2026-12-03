"""S2 components on synthetic data: open-set scorers, calibration, conformal sets, tier policy,
drift detectors, bundle integrity and the decision pipeline."""

import json

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from ml.artifacts import save_model_artifacts
from ml.config import CLASS_ORDER
from ml.decision.bundle import BundleIntegrityError, load_bundle, save_bundle
from ml.decision.pipeline import DecisionPipeline
from ml.decision.policy import (BENIGN, INVALID, KNOWN_ATTACK, OUTCOMES, UNCERTAIN, UNKNOWN, TierThresholds,
                                assign_tiers, fit_thresholds)
from ml.drift import FeatureReference, PowerMartingale, benjamini_hochberg, prediction_mix_pvalue, unknown_rate_pvalue
from ml.inference.predictor import LensNetPredictor
from ml.openset import (FeatureSpace, IsolationForestScorer, KNNScorer, MahalanobisScorer, auroc,
                        conformal_pvalue_score, energy_score, fpr_at_unknown_recall, msp_score, stratified_reference,
                        threshold_for_rate)
from ml.preprocessing.transform import FeaturePreprocessor
from ml.uncertainty import (ConformalSets, TemperatureScaler, TopLabelIsotonic, brier, classwise_ece,
                            conformal_quantile, coverage_report, risk_coverage_auc, top_label_ece)

rng0 = np.random.default_rng(0)


# ------------------------------------------------------------------ open set --
def test_feature_space_excludes_and_round_trips():
    names = ["a", "Destination Port", "c"]
    X = np.abs(rng0.normal(size=(50, 3))) * 100
    fs = FeatureSpace(names, ["Destination Port"]).fit(X)
    Z = fs.transform(X)
    assert Z.shape == (50, 2) and np.allclose(Z.mean(0), 0, atol=1e-9)
    back = FeatureSpace.from_dict(json.loads(json.dumps(fs.to_dict())))
    assert np.array_equal(back.transform(X), Z)
    with pytest.raises(ValueError):
        FeatureSpace(names, ["nope"]).fit(X)
    with pytest.raises(ValueError):
        fs.transform(X[:, :2])


def test_stratified_reference_caps_excludes_and_is_deterministic():
    y = np.repeat([0, 1, 2], [100, 30, 5])
    a = stratified_reference(y, {0: 50, -1: 10}, seed=0, exclude_classes=(2,))
    assert np.sum(y[a] == 0) == 50 and np.sum(y[a] == 1) == 10 and np.sum(y[a] == 2) == 0
    assert np.array_equal(a, stratified_reference(y, {0: 50, -1: 10}, seed=0, exclude_classes=(2,)))


def test_knn_matches_bruteforce():
    ref, q = rng0.normal(size=(300, 5)), rng0.normal(size=(40, 5))
    d = np.sqrt(((q[:, None, :] - ref[None]) ** 2).sum(-1))
    d.sort(1)
    out = KNNScorer(1).fit(ref).kth_distances(q, (1, 10))
    assert np.allclose(out[1], d[:, 0], atol=1e-6) and np.allclose(out[10], d[:, 9], atol=1e-6)
    assert np.allclose(KNNScorer(1).fit(ref).score(ref), 0, atol=1e-5)


def test_mahalanobis_small_at_class_means_and_round_trips():
    Z = np.r_[rng0.normal(0, 1, (200, 3)), rng0.normal(5, 1, (200, 3))]
    y = np.repeat([0, 1], 200)
    m = MahalanobisScorer().fit(Z, y)
    s = m.score(np.array([[0, 0, 0], [5, 5, 5], [20, -20, 20.0]]))
    assert s[0] < 0.5 and s[1] < 0.5 and s[2] > 10
    assert np.allclose(MahalanobisScorer.from_arrays(m.to_arrays()).score(Z[:5]), m.score(Z[:5]))


def test_isolation_forest_deterministic_and_flags_outliers():
    Z = rng0.normal(size=(1000, 4))
    a = IsolationForestScorer(seed=0).fit(Z)
    b = IsolationForestScorer(seed=0).fit(Z)
    q = np.r_[Z[:10], np.full((1, 4), 8.0)]
    assert np.array_equal(a.score(q), b.score(q)) and a.score(q)[-1] > a.score(q)[:10].max()


def test_classifier_scores():
    proba = np.array([[0.9, 0.1], [0.5, 0.5]])
    assert np.allclose(msp_score(proba), [0.1, 0.5])
    raw = np.array([[10.0, 0.0], [0.1, 0.0]])
    assert energy_score(raw)[1] > energy_score(raw)[0]
    cal = np.array([[0.99, 0.01]] * 50 + [[0.6, 0.4]] * 50)
    s = conformal_pvalue_score(np.array([[0.995, 0.005], [0.55, 0.45], [0.2, 0.8]]), cal)
    assert s[0] < s[1] and 0 <= s.min() and s.max() < 1 and s[2] == 0  # class 1 has no calibration flows


def test_threshold_rate_auroc_fpr():
    s = np.r_[np.arange(1000.0), np.full(50, 999.0)]
    t = threshold_for_rate(s, 0.01)
    assert np.mean(s > t) <= 0.01
    assert auroc(np.zeros(5), np.ones(5)) == 1.0
    known, unknown = np.arange(100.0), np.arange(50.0, 150.0)
    # 95 of the 100 unknowns (50..149) must be flagged -> threshold 55 -> knowns 55..99 flagged
    assert fpr_at_unknown_recall(known, unknown, 0.95) == pytest.approx(np.mean(known >= 55))


# --------------------------------------------------------------- uncertainty --
def _logits(n=6000, K=4, seed=0):
    r = np.random.default_rng(seed)
    true_logits = r.normal(0, 2, (n, K))
    p = np.exp(true_logits) / np.exp(true_logits).sum(1, keepdims=True)
    y = np.array([r.choice(K, p=pi) for pi in p])
    return true_logits, y


def test_temperature_recovers_overconfidence_and_keeps_argmax():
    logits, y = _logits()
    ts = TemperatureScaler().fit(logits * 3.0, y)
    assert ts.T == pytest.approx(3.0, rel=0.15)
    assert np.array_equal(ts.proba(logits * 3).argmax(1), logits.argmax(1))
    raw_ece = top_label_ece(TemperatureScaler(1).proba(logits * 3).max(1), (logits.argmax(1) == y))
    cal_ece = top_label_ece(ts.proba(logits * 3).max(1), (logits.argmax(1) == y))
    assert cal_ece < raw_ece


def test_isotonic_monotone_and_bounded():
    conf = rng0.random(500)
    correct = (rng0.random(500) < conf ** 2).astype(float)
    iso = TopLabelIsotonic().fit(conf, correct)
    out = iso.confidence(np.linspace(0, 1, 50))
    assert np.all(np.diff(out) >= -1e-12) and out.min() >= 0 and out.max() <= 1
    assert np.allclose(TopLabelIsotonic.from_dict(iso.to_dict()).confidence(conf), iso.confidence(conf))


def test_conformal_quantile_small_class_rule():
    assert conformal_quantile(np.arange(50.0), 0.01) == float("inf")   # rank 51 > 50
    assert conformal_quantile(np.arange(99.0), 0.01) == 98.0            # rank 99 = n
    assert conformal_quantile(np.arange(200.0), 0.05) == 190.0          # ceil(201*.95)=191 -> 190


def test_conformal_coverage_on_exchangeable_data_and_insufficient_flag():
    logits, y = _logits(8000)
    p = TemperatureScaler(1).proba(logits)
    cs = ConformalSets(0.05, mondrian=False, n_classes=4).fit(p[:4000], y[:4000])
    rep = coverage_report(cs.sets(p[4000:]), y[4000:], ["a", "b", "c", "d"])
    assert abs(rep["coverage"] - 0.95) < 0.02
    small_y = np.r_[y[:4000], np.full(10, 3)]
    m = ConformalSets(0.05, mondrian=True, n_classes=5).fit(np.c_[p[:4000], np.zeros(4000)][np.r_[np.arange(4000),
                                                                                                    np.arange(10)]],
                                                            np.r_[y[:4000], np.full(10, 4)])
    assert m.insufficient_ == [4] and m.sets(np.c_[p[:3], np.zeros(3)])[:, 4].all()
    assert ConformalSets.from_dict(json.loads(json.dumps(m.to_dict()))).insufficient_ == [4]
    del small_y


def test_uncertainty_metrics():
    y = np.array([0, 1, 1, 0])
    perfect = np.eye(2)[y]
    assert top_label_ece(perfect.max(1), np.ones(4)) == 0 and brier(perfect, y) == 0
    assert classwise_ece(perfect, y) == 0
    assert risk_coverage_auc(np.array([0.9, 0.8, 0.7]), np.array([1, 1, 0])) == pytest.approx((0 + 0 + 1 / 3) / 3)


# ------------------------------------------------------------------- policy --
def test_assign_tiers_rules_in_order():
    th = TierThresholds(tau_unk=1.0, tau_atk=0.8, tau_low=0.3)
    sets = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0]], bool)
    A = np.array([0.1, 0.9, 0.5, 0.5, 0.5, 0.5, 0.95])
    ood = np.array([0, 0, 0, 0, 0, 0, 2.0])
    t = assign_tiers(ood, sets, A, th).tolist()
    assert t == [BENIGN, KNOWN_ATTACK, UNCERTAIN, UNCERTAIN, UNCERTAIN, UNCERTAIN, UNKNOWN]
    assert set(OUTCOMES) == {INVALID, UNKNOWN, UNCERTAIN, BENIGN, KNOWN_ATTACK}


def test_fit_thresholds_respects_caps():
    r = np.random.default_rng(1)
    n = 20000
    ood_k = r.random(n)
    A = r.beta(0.5, 20, n)
    sets = np.zeros((n, 3), bool)
    sets[:, 0] = A < 0.2
    sets[A >= 0.2, 1] = True
    th = fit_thresholds(ood_k, ood_k, sets, A)
    tiers = assign_tiers(ood_k, sets, A, th)
    assert np.mean(tiers == UNKNOWN) <= 0.01
    assert np.mean(tiers == KNOWN_ATTACK) <= 0.0005
    assert np.mean(A >= th.tau_low) <= 0.01 and th.tau_low <= th.tau_atk


# -------------------------------------------------------------------- drift --
def test_psi_ks_bh_mix_unknown_rate():
    ref = FeatureReference().fit(rng0.normal(size=(20000, 3)))
    same, shifted = rng0.normal(size=(2000, 3)), rng0.normal(size=(2000, 3)) + [0, 0, 1.0]
    assert ref.psi(same).max() < 0.05 and ref.psi(shifted)[2] > 0.25
    assert ref.ks_pvalues(shifted)[2] < 1e-6 and ref.ks_pvalues(same).min() > 1e-4
    assert benjamini_hochberg(np.array([0.001, 0.02, 0.5]), 0.05).tolist() == [True, True, False]
    assert prediction_mix_pvalue(np.r_[np.zeros(240, int), np.ones(10, int)], np.array([0.95, 0.05, 0])) > 0.01
    assert prediction_mix_pvalue(np.r_[np.zeros(150, int), np.ones(100, int)], np.array([0.95, 0.05, 0])) < 1e-6
    assert prediction_mix_pvalue(np.full(250, 2), np.array([0.95, 0.05, 0])) == 0.0
    assert unknown_rate_pvalue(2, 250, 0.01) > 0.05 and unknown_rate_pvalue(30, 250, 0.01) < 1e-6


def test_power_martingale_null_vs_shift_and_determinism():
    r = np.random.default_rng(3)
    refs = r.normal(size=5000)
    null_alarms = sum(PowerMartingale(refs, seed=s).update(r.normal(size=2000)) for s in range(50))
    assert null_alarms <= 3  # nominal <= 1% per stream; generous bound for 50 streams
    assert PowerMartingale(refs).update(r.normal(size=500) + 2.0)
    x = r.normal(size=300)
    assert PowerMartingale(refs, seed=7).pvalues(x).tolist() == PowerMartingale(refs, seed=7).pvalues(x).tolist()


# ------------------------------------------------------- bundle and pipeline --
NAMES = ["Destination Port", "Flow Duration", "Init_Win_bytes_forward", "Const"]


@pytest.fixture
def model_and_bundle(tmp_path):
    r = np.random.default_rng(0)
    X = np.abs(r.normal(size=(700, 4))) * 10
    X[:, 3] = 0
    y = np.repeat(np.arange(len(CLASS_ORDER)), 100)
    X[:, 1] += y * 50
    pp = FeaturePreprocessor().fit(X, NAMES)
    model = HistGradientBoostingClassifier(max_iter=20, random_state=0).fit(pp.transform(X), y)
    mdir = save_model_artifacts(tmp_path / "models" / "m1", model_version="m1", model=model, preprocessor=pp,
                                label_mapping={"class_order": list(CLASS_ORDER), "benign_class": "Benign"},
                                model_config={"feature_order": pp.kept_features}, metrics={}, training_metadata={})
    Xm = pp.transform(X)
    fs = FeatureSpace(pp.kept_features).fit(Xm)
    pred = LensNetPredictor(mdir, trusted_root=tmp_path / "models")
    p_cal = TemperatureScaler(1.0).proba(model.decision_function(Xm))
    conf = ConformalSets(0.05, False, len(CLASS_ORDER)).fit(p_cal, y)
    ood = KNNScorer(1).fit(fs.transform(Xm)).score(fs.transform(Xm))
    th = fit_thresholds(ood, ood[y == 0], conf.sets(p_cal)[y == 0], 1 - p_cal[y == 0, 0])
    cfg = {"scorer": {"kind": "KNN", "k": 1, "feature_space": fs.to_dict()},
           "calibration": {"T": 1.0, "isotonic": None}, "conformal": conf.to_dict(), "thresholds": th.to_dict()}
    bdir = save_bundle(tmp_path / "models" / "s2_bundles" / "b1", bundle_version="b1", base_model_dir=mdir,
                       config=cfg, arrays={"knn_reference": fs.transform(Xm)})
    return pred, mdir, bdir, X


def test_bundle_integrity(model_and_bundle, tmp_path):
    pred, mdir, bdir, _ = model_and_bundle
    cfg, arrays, obj = load_bundle(bdir, mdir)
    assert cfg["base_model_version"] == "m1" and obj is None and "knn_reference" in arrays
    with pytest.raises(FileExistsError):
        save_bundle(bdir, bundle_version="b1", base_model_dir=mdir, config={}, arrays={})
    (bdir / "bundle.json").write_text((bdir / "bundle.json").read_text().replace('"k": 1', '"k": 2'))
    with pytest.raises(BundleIntegrityError):
        load_bundle(bdir, mdir)


def test_bundle_refuses_other_classifier(model_and_bundle, tmp_path):
    pred, mdir, bdir, _ = model_and_bundle
    other = tmp_path / "other"
    other.mkdir()
    (other / "manifest.json").write_text(json.dumps({"model_version": "x", "files": {}}))
    with pytest.raises(BundleIntegrityError):
        load_bundle(bdir, other)


def test_pipeline_keeps_classifier_output_and_handles_invalid_per_flow(model_and_bundle):
    pred, mdir, bdir, X = model_and_bundle
    dp = DecisionPipeline(pred, bdir, mdir)
    flows = [list(X[0]), list(X[150]), [1.0, 2.0], list(X[650]), [float("nan")] * 3 + ["x"]]
    out = dp.decide(flows)
    assert [o["decision"] for o in out].count(INVALID) == 2
    assert out[2]["decision"] == INVALID and "reason" in out[2]
    for i in (0, 1, 3):
        assert out[i]["decision"] in OUTCOMES and out[i]["known_class"] == pred.predict(flows[i])["predicted_class"]
        assert out[i]["class_scores"] == pred.predict(flows[i])["scores"]
    far = list(X[0])
    far[1] = 1e9
    assert dp.decide([far])[0]["decision"] == UNKNOWN


def test_fit_thresholds_amendment1_vs_prereg_when_budget_does_not_bind():
    # no benign flow ever gets a single-attack set -> the 0.05% known_attack budget cannot bind
    r = np.random.default_rng(2)
    n = 20000
    ood = r.random(n)
    A = r.beta(0.5, 20, n)
    sets = np.zeros((n, 3), bool)
    sets[:, 0] = True
    pre = fit_thresholds(ood, ood, sets, A, rule="prereg")
    a1 = fit_thresholds(ood, ood, sets, A)
    assert pre.tau_atk == 0.0 and pre.tau_low == 0.0 and not pre.atk_budget_binds
    assert np.sum(assign_tiers(ood, sets, A, pre) == BENIGN) == 0  # the defect Amendment 1 fixes
    assert a1.rule == "A1" and a1.tau_atk == 0.0 and a1.tau_low > 0 and np.mean(A >= a1.tau_low) <= 0.01
    assert np.mean(assign_tiers(ood, sets, A, a1) == BENIGN) > 0.97
    with pytest.raises(ValueError):
        fit_thresholds(ood, ood, sets, A, rule="other")


def test_tier_thresholds_load_old_dicts():
    th = TierThresholds(**{"tau_unk": 1.0, "tau_atk": 0.5, "tau_low": 0.1, "benign_index": 0})
    assert th.rule == "A1" and th.to_dict()["atk_budget_binds"] is True


def test_precomputed_cp_scorer_matches_function():
    from ml.openset import ConformalPValueScorer
    r = np.random.default_rng(5)
    cal = r.dirichlet(np.ones(4) * 0.3, size=3000)
    cal[:, 3] = 0  # class 3 is never predicted on calibration -> p = 1
    cal /= cal.sum(1, keepdims=True)
    new = r.dirichlet(np.ones(4) * 0.3, size=500)
    np.testing.assert_array_equal(ConformalPValueScorer(cal).score(new), conformal_pvalue_score(new, cal))
