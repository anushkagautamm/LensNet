"""S2-F (docs/S2F_FUSION_PROTOCOL.md, frozen): fusion p-values, index-set rules, bootstrap, gates.

All synthetic; no partition is read."""

import re

import numpy as np
import pandas as pd
import pytest

from ml.artifacts import sha256_file
from ml.config import CLASS_ORDER
from ml.decision.pipeline import DecisionPipeline
from ml.decision.policy import INVALID, OUTCOMES
from ml.openset import FeatureSpace, KNNScorer, conformal_pvalue_score, msp_score, threshold_for_rate
from ml.openset.fusion import (FusedOpenSetScorer, MarginalPValue, cp_pvalue, marginal_pvalue, merge_avg, merge_min,
                               score_from_pvalue)
from ml.training import s2f_fusion as F
from ml.training.s2_experiments import _cp_crossfit, fast_auroc
from tests.test_s2_components import model_and_bundle  # noqa: F401 - pytest fixture

K = len(CLASS_ORDER)


# ------------------------------------------------------------- p-values --
def test_marginal_pvalue_hand_cases_and_conservative_ties():
    ref = np.array([1.0, 2.0, 2.0, 3.0])
    p = marginal_pvalue(np.array([0.0, 2.0, 2.5, 3.0, 9.0]), ref)
    # (1 + #{ref >= s}) / (n + 1); ties count as ">="
    assert np.allclose(p, [5 / 5, 4 / 5, 2 / 5, 2 / 5, 1 / 5])
    assert p.min() >= 1 / (len(ref) + 1) and p.max() <= 1


def test_precomputed_marginal_matches_function_and_rejects_bad_reference():
    r = np.random.default_rng(0)
    ref, s = r.normal(size=500), r.normal(size=2000)
    assert np.array_equal(MarginalPValue(ref).pvalue(s), marginal_pvalue(s, ref))
    with pytest.raises(ValueError):
        MarginalPValue(np.array([]))
    with pytest.raises(ValueError):
        MarginalPValue(np.array([1.0, np.nan]))


def test_merge_rules():
    p1, p2 = np.array([0.01, 0.4, 0.9]), np.array([0.2, 0.3, 0.8])
    assert np.allclose(merge_min(p1, p2), [0.02, 0.6, 1.0])
    assert np.allclose(merge_avg(p1, p2), [0.21, 0.7, 1.0])
    assert np.allclose(score_from_pvalue(merge_min(p1, p2)), [0.98, 0.4, 0.0])


def test_super_uniform_with_strongly_correlated_components():
    """Exchangeable known flows: P(p <= a) <= a for each component and for both merges."""
    r = np.random.default_rng(1)
    cov = [[1, 0.95], [0.95, 1]]
    cal, test = r.multivariate_normal([0, 0], cov, 5000), r.multivariate_normal([0, 0], cov, 60000)
    p1, p2 = marginal_pvalue(test[:, 0], cal[:, 0]), marginal_pvalue(test[:, 1], cal[:, 1])
    for a in (0.01, 0.05):
        se = np.sqrt(a * (1 - a) / len(test))
        for p in (p1, p2, merge_min(p1, p2), merge_avg(p1, p2)):
            assert np.mean(p <= a) <= a + 4 * se


def test_cp_pvalue_is_the_s2_cp_score_complement():
    r = np.random.default_rng(2)
    pr, ref = r.dirichlet(np.ones(K), 300), r.dirichlet(np.ones(K), 400)
    assert np.allclose(cp_pvalue(pr, ref), 1 - conformal_pvalue_score(pr, ref))


def test_fused_scorer_matches_reference_functions_and_reports_memory():
    r = np.random.default_rng(3)
    names = [f"f{i}" for i in range(5)]
    Xref, Xcal, Xq = (np.abs(r.normal(size=(n, 5))) * 10 for n in (300, 200, 50))
    fs = FeatureSpace(names).fit(Xref)
    knn = KNNScorer(10).fit(fs.transform(Xref))
    pc, pq = r.dirichlet(np.ones(K), 200), r.dirichlet(np.ones(K), 50)
    fused = FusedOpenSetScorer(fs, knn, msp_score(pc), knn.score(fs.transform(Xcal)))
    ref = score_from_pvalue(merge_min(marginal_pvalue(msp_score(pq), msp_score(pc)),
                                      marginal_pvalue(knn.score(fs.transform(Xq)), knn.score(fs.transform(Xcal)))))
    assert np.array_equal(fused.score(Xq, pq), ref)
    assert fused.nbytes >= knn.ref.nbytes + 2 * 200 * 8


# ------------------------------------------------------ index-set rules --
def _rows(n_per_group=40):
    files, labels = ["f1", "f2"], ["BENIGN", "X"]
    rows = [{"source_file": f, "raw_label": l, "source_row": int(i)} for f in files for l in labels
            for i in np.random.default_rng(len(f) + len(l)).permutation(n_per_group)]
    return pd.DataFrame(rows)


def test_half_structure_subfolds_follow_capture_order():
    from ml.splits import compute_validation_halves
    rows = _rows()
    folds = compute_validation_halves(rows)
    st = F.half_structure(rows, folds)
    for fold, s1, s2 in ((st["A"], st["A1"], st["A2"]), (st["B"], st["B1"], st["B2"])):
        assert set(s1) | set(s2) == set(fold) and not set(s1) & set(s2)
        for _, g in rows.iloc[fold].groupby(["source_file", "raw_label"]):
            first, second = g.index.intersection(s1), g.index.intersection(s2)
            assert rows.loc[first, "source_row"].max() < rows.loc[second, "source_row"].min()
    assert sorted(np.unique(st["subfold"])) == [0, 1, 2, 3]


def test_e2_sets_exclude_scored_flows_and_the_evaluated_fold():
    rows = _rows()
    from ml.splits import compute_validation_halves
    st = F.half_structure(rows, compute_validation_halves(rows))
    unknown = (np.arange(len(rows)) % 7) == 0
    known = ~unknown
    for d in F.direction_sets(st).values():
        for raw in (True, False):
            s = F.e2_index_sets(d, known, raw)
            ev = set(s["eval"])
            assert ev == set(d["E"]) and not ev & set(s["thr"])
            assert not unknown[s["thr"]].any()
            if raw:
                assert s["ref"] is None and set(s["thr"]) <= set(d["F"])
            else:
                assert not ev & set(s["ref"]) and not set(s["thr"]) & set(s["ref"])
                assert set(s["ref"]) <= set(d["F1"]) and set(s["thr"]) <= set(d["F2"])
                assert not unknown[s["ref"]].any()


def test_e2_threshold_ignores_the_evaluated_fold_and_e1_uses_other_fold():
    rows = _rows(60)
    from ml.splits import compute_validation_halves
    folds = compute_validation_halves(rows)
    st = F.half_structure(rows, folds)
    r = np.random.default_rng(4)
    n = len(rows)
    proba = r.dirichlet(np.ones(K), n)
    d69, d65 = r.random(n), r.random(n)
    unknown = (np.arange(n) % 9) == 0
    auc, op = F.build_scores(proba, d69, d65, unknown, st, folds, _cp_crossfit(proba, unknown, folds))
    tau = {sid: threshold_for_rate(op["A_to_B"][sid][0][op["A_to_B"][sid][1]["thr"]], 0.01) for sid in F.SCORERS}
    d69b, prb = d69.copy(), proba.copy()
    d69b[st["B"]] = r.random(len(st["B"])) * 100          # change everything about the evaluated fold B
    prb[st["B"]] = r.dirichlet(np.ones(K), len(st["B"]))
    auc2, op2 = F.build_scores(prb, d69b, d65, unknown, st, folds, _cp_crossfit(prb, unknown, folds))
    for sid in F.SCORERS:
        assert threshold_for_rate(op2["A_to_B"][sid][0][op2["A_to_B"][sid][1]["thr"]], 0.01) == tau[sid]
    # E1: fold A's scores depend on fold B (its reference), so they change; fold B scored against A
    assert np.isfinite(auc["FUSE-MIN"]).all() and np.isfinite(auc2["FUSE-MIN"]).all()


def test_e3_direction_sets_are_disjoint_and_swap():
    other = np.array([0, 1, 2, 5, 6, 9])
    s = F.e3_direction_sets(other, np.array([0, 1, 2, 3, 4]), np.array([5, 6, 7, 8, 9]))
    assert list(s["dir1"]["thr"]) == [0, 1, 2] and list(s["dir1"]["ref"]) == [5, 6, 9]
    assert list(s["dir2"]["thr"]) == [5, 6, 9] and list(s["dir2"]["ref"]) == [0, 1, 2]


# ------------------------------------------------------------ bootstrap --
def test_block_length_rule():
    assert [F.block_length(n) for n in (1, 19, 20, 40, 45, 399, 20000, 10 ** 6)] == [1, 1, 1, 2, 2, 19, 1000, 1000]


def test_strata_blocks_cover_rows_once_keep_partial_block_and_never_mix():
    sub = np.repeat([0, 1, 2, 3], 45)
    y = np.tile(np.r_[np.zeros(40, int), np.ones(5, int)], 4)
    strata = F.make_strata(sub, y, n_classes=2)
    assert [s["key"] for s in strata] == [(sf, c) for sf in range(4) for c in range(2)]
    for s in strata:
        covered = np.concatenate([s["rows"][lo:hi] for lo, hi in s["bounds"]])
        assert np.array_equal(covered, s["rows"])                  # each row exactly once, stored order
        assert len(set(sub[s["rows"]])) == 1 and len(set(y[s["rows"]])) == 1
    s40 = strata[0]
    assert s40["L"] == 2 and len(s40["bounds"]) == 20
    sub2, y2 = np.r_[np.zeros(45, int), np.ones(1, int), np.full(1, 2), np.full(1, 3)], np.zeros(48, int)
    s45 = F.make_strata(sub2, y2, n_classes=1)[0]
    assert s45["L"] == 2 and s45["bounds"][-1][1] - s45["bounds"][-1][0] == 1   # partial final block kept


def test_empty_stratum_stops():
    with pytest.raises(F.ProtocolStop):
        F.make_strata(np.zeros(10, int), np.zeros(10, int), n_classes=2)


def test_resampler_is_seeded_and_keeps_strata_sizes_close():
    sub = np.repeat([0, 1, 2, 3], 300)
    y = np.tile(np.r_[np.zeros(250, int), np.ones(50, int)], 4)
    strata = F.make_strata(sub, y, n_classes=2)
    rs = F.Resampler(strata, len(y))
    w1, w2 = rs.weights(np.random.default_rng(42)), rs.weights(np.random.default_rng(42))
    assert np.array_equal(w1, w2)
    for s in strata:
        assert abs(int(w1[s["rows"]].sum()) - len(s["rows"])) < s["L"]


def test_weighted_auroc_and_recall_equal_plain_functions_on_materialised_resample():
    r = np.random.default_rng(5)
    n = 3000
    score = np.round(r.normal(size=n), 1)                     # many ties
    unknown = r.random(n) < 0.05
    w = r.integers(0, 4, n)
    idx = np.repeat(np.arange(n), w)
    assert F.WeightedAUROC(score, unknown)(w) == pytest.approx(fast_auroc(score[idx], unknown[idx]), abs=1e-12)
    thr = np.flatnonzero(~unknown & (np.arange(n) < n // 2))
    eu = np.flatnonzero(unknown & (np.arange(n) >= n // 2))
    ones = np.ones(n, int)
    for weights in (ones, w):
        m = np.repeat(thr, weights[thr])
        tau = threshold_for_rate(score[m], 0.01)
        o = thr[np.argsort(score[thr], kind="mergesort")]
        assert F.weighted_threshold(score[o], weights[o], 0.01) == tau
        rec = F.WeightedRecall([(score, thr, eu)], 0.01)(weights)
        me = np.repeat(eu, weights[eu])
        assert rec == pytest.approx(np.mean(score[me] > tau), abs=1e-12)


def test_undefined_metric_stops_and_family_weights_are_equal():
    with pytest.raises(F.UndefinedMetricError):
        F.check_defined([0.5, np.nan], "x")
    assert F.family_mean([0.0, 0.0, 0.0, 0.0, 0.0, 1.2]) == pytest.approx(0.2)
    with pytest.raises(F.UndefinedMetricError):
        F.family_mean([0.0] * 5 + [np.nan])
    assert np.isnan(F.WeightedAUROC(np.arange(5.0), np.zeros(5, bool))(np.ones(5, int)))


def test_percentile_interval_levels():
    x = np.arange(1001.0)
    assert F.pct_interval(x, 0.95) == pytest.approx([25.0, 975.0])
    assert F.pct_interval(x, F.BONF_LEVEL) == pytest.approx([1000 * 0.05 / 6, 1000 * (1 - 0.05 / 6)])


# ---------------------------------------------------------------- gates --
def test_overall_verdict():
    allp = {k: True for k in ("G0", "P1", "P2", "G1", "G2a", "G3", "G4", "G5", "G6", "G7")}
    assert F.overall_verdict(allp) == "ACCEPT as candidate"
    assert F.overall_verdict({**allp, "P2": False}) == "PARTIAL"
    assert F.overall_verdict({**allp, "G3": False}) == "REJECT"
    assert F.overall_verdict({**allp, "P1": False, "P2": False}) == "REJECT"


def test_protocol_hash_is_frozen_and_recorded(tmp_path):
    assert F.check_protocol() == F.FROZEN_SHA256 == sha256_file(F.PROTOCOL_DOC)
    log = (F.PROJECT / "docs" / "DECISIONS_LOG.md").read_text(encoding="utf-8")
    assert F.FROZEN_SHA256 in log
    other = tmp_path / "p.md"
    other.write_text("changed", encoding="utf-8")
    with pytest.raises(F.ProtocolStop):
        F.check_protocol(other)


def test_code_constants_match_the_frozen_protocol():
    t = F.PROTOCOL_DOC.read_text(encoding="utf-8")
    for phrase in ("min(1, 2 · min(p_conf, p_dist))", "min(1, 2 · mean(p_conf, p_dist))",
                   "L_s = min(1,000, max(1, ⌊n_s / 20⌋))", "`numpy.random.default_rng(42)`", "1,000 replicates",
                   "**98.33%**", "to within 1e-6", "**0.02**", "**5 percentage points**", "**2×**", "**250 MB**",
                   "≤ **5%** (the S2 line) **in each of the two cross-fit directions for every one of the 8",
                   "Known→`unknown` ≤ 1% **and** benign→`known_attack` ≤ 0.05%", "budgets of 0.5% and 2%",
                   "**DoS, DDoS, PortScan, BruteForce, WebAttack and Bot**"):
        assert phrase in t, phrase
    assert (F.BLOCK_MAX, F.MIN_BLOCKS, F.BOOT_N, F.BOOT_SEED) == (1000, 20, 1000, 42)
    assert F.BONF_LEVEL == pytest.approx(0.98333, abs=1e-5) and F.CI_LEVEL == 0.95
    assert (F.G0_TOL, F.G1_MARGIN, F.G2A_MARGIN, F.G3_LINE) == (1e-6, 0.02, 0.05, 0.05)
    assert (F.G4_UNK, F.G4_ATK, F.G5_RATIO, F.G5_MEM_MB, F.UNK_RATE) == (0.01, 0.0005, 2.0, 250.0, 0.01)
    assert F.SENS_RATES == (0.005, 0.02)
    assert F.COMPARATORS == ("MSP", "CP", "KNN10-F69") and F.PRIMARY == "FUSE-MIN"
    assert F.ABLATIONS == ("FUSE-AVG", "FUSE-MIN-CP", "FUSE-MIN-F65")
    assert re.search(r"A1 FUSE-AVG.*A2 FUSE-MIN-CP.*A3 FUSE-MIN-F65", t, re.S)


# ------------------------------------------------- compatibility (G6) --
def test_fused_pipeline_keeps_classifier_output_and_handles_invalid(model_and_bundle):  # noqa: F811
    pred, mdir, bdir, X = model_and_bundle
    base = DecisionPipeline(pred, bdir, mdir)
    Xm = pred.preprocessor.transform(X)
    fs = FeatureSpace(pred.preprocessor.kept_features).fit(Xm)
    knn = KNNScorer(10).fit(fs.transform(Xm))
    proba = pred.model.predict_proba(Xm)
    fused = FusedOpenSetScorer(fs, knn, msp_score(proba), knn.score(fs.transform(Xm)))
    dp = F.make_fused_pipeline(pred, bdir, mdir, fused, base.temperature, base.conformal, base.thresholds)
    flows = [list(X[0]), list(X[150]), [1.0, 2.0], list(X[650]), [float("nan")] * 3 + ["x"]]
    out = dp.decide(flows)
    assert [o["decision"] for o in out].count(INVALID) == 2 and "ood_score" not in out[2]
    for i in (0, 1, 3):
        assert out[i]["decision"] in OUTCOMES
        assert out[i]["class_scores"] == pred.predict(flows[i])["scores"]
        assert out[i]["known_class"] == pred.predict(flows[i])["predicted_class"]
    r = dp.decide_model_input(Xm)
    assert np.array_equal(r["class_scores"], proba) and np.array_equal(r["ood"], fused.score(Xm, proba))
    assert base.bundle_version == "b1"            # the saved bundle object is untouched


# --------------------------------------------------- E5 reporting only --
def test_timing_stats_reports_median_and_flags_drift():
    flat = F.timing_stats([10.0] * 500)
    assert flat["median_ms"] == 10.0 and not flat["drift_anomaly"] and flat["outliers_over_3x_median"] == 0
    rising = F.timing_stats([10.0] * 250 + [20.0] * 250)
    assert rising["drift_last_over_first"] == 2.0 and rising["drift_anomaly"]


def test_machine_conditions_never_raises():
    c = F.machine_conditions(idle_window_s=0.05)
    assert c["logical_cores"] and "thread_pools" in c and "on_ac_power" in c


# ------------------------------------------- Amendment 1 (E5 timing) --
def test_amendment_1_hash_is_checked_and_recorded():
    assert F.check_protocol(F.AMENDMENT_DOC, F.AMENDMENT_SHA256) == F.AMENDMENT_SHA256
    assert F.AMENDMENT_SHA256 in (F.PROJECT / "docs" / "DECISIONS_LOG.md").read_text(encoding="utf-8")
    t = F.AMENDMENT_DOC.read_text(encoding="utf-8")
    for phrase in ("flow i ≡ 0 (mod 3): S69, CP, FUSE-MIN", "flow i ≡ 1 (mod 3): CP, FUSE-MIN, S69",
                   "flow i ≡ 2 (mod 3): FUSE-MIN, S69, CP", "at least **4 GB**", "**Order fixed as CP → FUSE-MIN → S69**",
                   "same interleaved, rotating order", "**500 measured calls per configuration**"):
        assert phrase in t, phrase
    assert F.PREFLIGHT_MIN_AVAILABLE_GB == 4.0 and F.N_WARMUP == 20
    assert F.BATCH_ORDER == ("cp_pipeline", "fuse_pipeline", "s69")


def test_rotation_order_matches_amendment():
    assert F.rotation_order(0) == ("s69", "cp_pipeline", "fuse_pipeline")
    assert F.rotation_order(1) == ("cp_pipeline", "fuse_pipeline", "s69")
    assert F.rotation_order(2) == ("fuse_pipeline", "s69", "cp_pipeline")
    assert F.rotation_order(3) == F.rotation_order(0)


def test_interleaved_timing_counts_order_and_untimed_warmup():
    log, ticks = [], iter(range(10 ** 6))
    calls = {n: (lambda i, n=n: log.append((n, i))) for n in F.TIMING_CONFIGS}
    samples = F.interleaved_timing(calls, n_warmup=20, n_measured=500, clock=lambda: next(ticks))
    assert {k: len(v) for k, v in samples.items()} == {n: 500 for n in F.TIMING_CONFIGS}
    warm, meas = log[:60], log[60:]
    assert [i for _, i in warm] == [i for i in range(20) for _ in range(3)]          # same 20 flows for all three
    for i in range(500):
        assert tuple(n for n, _ in meas[3 * i:3 * i + 3]) == F.rotation_order(i)
        assert {j for _, j in meas[3 * i:3 * i + 3]} == {i}                            # identical input per flow
    for i in range(20):
        assert tuple(n for n, _ in warm[3 * i:3 * i + 3]) == F.rotation_order(i)       # warm-up uses the same rotation
    assert all(v == [1000.0] * 500 for v in samples.values())                          # only measured calls are timed


def test_preflight_rule():
    assert not F.preflight_ok(None) and not F.preflight_ok(3.99) and F.preflight_ok(4.0) and F.preflight_ok(8.0)
    g = F.available_memory_gb()
    assert g is None or g > 0
