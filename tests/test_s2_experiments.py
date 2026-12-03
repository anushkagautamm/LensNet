"""S2 experiment logic (docs/S2_PROTOCOL.md) on synthetic inputs."""

import numpy as np
import pytest

from ml.openset import auroc
from ml.training import s2_experiments as s2


def test_constants_match_protocol():
    text = s2.PROTOCOL_DOC.read_text(encoding="utf-8")
    assert s2.LOCO_PARAMS["max_iter"] == 70 and s2.LOCO_PARAMS["l2_regularization"] == 1.0
    assert s2.LOCO_PARAMS["random_state"] == 42 and s2.LOCO_PARAMS["class_weight"] == "balanced"
    assert s2.REF_PER_CLASS == {0: 50_000, -1: 10_000} and s2.UNK_RATE == 0.01 and s2.TIE_AUROC == 0.005
    assert s2.COST_ORDER == ("MAHA", "IF", "CP", "KNN1", "KNN10")
    assert s2.BOOT == {"block": 1000, "n_boot": 1000, "seed": 42}
    for sid in (*s2.BASELINES, *s2.NON_BASELINES):
        assert sid in text
    assert "**MAHA < IF < CP < KNN1 < KNN10**" in text


def test_choose_scorer_tie_breaks():
    m = {"MSP": 0.99, "KNN1-F69": 0.90, "KNN1-F65": 0.897, "MAHA-F69": 0.899, "IF-F65": 0.80}
    w, _ = s2.choose_scorer(m)
    assert w == "KNN1-F65"  # F65 preferred within tie, baselines ignored
    w, _ = s2.choose_scorer({"KNN1-F69": 0.90, "MAHA-F69": 0.899, "KNN10-F69": 0.9})
    assert w == "MAHA-F69"  # same feature space -> cheaper family
    w, _ = s2.choose_scorer({"KNN1-F69": 0.95, "MAHA-F65": 0.90, "CP": 0.951})
    assert w == "CP"  # F65 is outside the tie, so the cost order decides between CP and KNN1


def test_openset_metrics_fate_and_f1():
    y = np.array([0, 0, 1, 1, 2, 2])
    unknown = y == 2
    pred = np.array([0, 0, 1, 1, 0, 1])
    score = np.array([0.1, 0.9, 0.1, 0.1, 0.95, 0.2])
    m = s2.openset_metrics(score, unknown, y, pred, tau=0.5, known_classes=[0, 1])
    assert m["fate"] == {"flagged_unknown": 1, "alerted_as_other_attack": 1, "silent_benign": 0}
    assert m["unknown_recall"] == 0.5 and m["known_flag_rate"] == 0.25 and m["benign_false_flag_rate"] == 0.5
    assert m["known_macro_f1_before"] == 1.0 and m["known_macro_f1_drop"] > 0
    m2 = s2.openset_metrics(np.zeros(6), unknown, y, np.array([0, 0, 1, 1, 0, 0]), 0.5, [0, 1])
    assert m2["silent_miss_rate"] == 1.0 and m2["known_flag_rate"] == 0


def test_fast_auroc_matches_sklearn_with_ties():
    r = np.random.default_rng(0)
    s = np.round(r.normal(size=500), 1)
    pos = r.random(500) < 0.2
    assert s2.fast_auroc(s, pos) == pytest.approx(auroc(s[~pos], s[pos]))


def test_bootstrap_reproducible_and_detects_difference():
    r = np.random.default_rng(1)
    n = 6000
    u = [r.random(n) < 0.1 for _ in range(2)]
    weak = [r.normal(size=n) + 0.3 * x for x in u]
    strong = [r.normal(size=n) + 2.0 * x for x in u]
    a = s2.bootstrap_mean_auroc_diff(weak, strong, u, block=500, n_boot=100, seed=3)
    assert a == s2.bootstrap_mean_auroc_diff(weak, strong, u, block=500, n_boot=100, seed=3)
    assert a["diff_b_minus_a"] > 0 and a["ci_excludes_0"]
    same = s2.bootstrap_mean_auroc_diff(weak, weak, u, block=500, n_boot=50, seed=3)
    assert same["diff_b_minus_a"] == 0 and not same["ci_excludes_0"]


def test_crossfit_uses_other_fold_for_threshold():
    y = np.zeros(200, int)
    score = np.r_[np.zeros(100), np.full(100, 10.0)]  # fold B scores far higher than fold A
    unknown = np.zeros(200, bool)
    out = s2.crossfit_metrics(score, unknown, y, y, np.arange(100), np.arange(100, 200), [0])
    assert out["A_to_B"]["known_flag_rate"] == 1.0 and out["B_to_A"]["known_flag_rate"] == 0.0


# ------------------------------------------------------------ later stages --
from ml.decision.policy import BENIGN, KNOWN_ATTACK, UNCERTAIN, UNKNOWN  # noqa: E402
from ml.training import s2_stages as st  # noqa: E402


def test_stage_constants_match_protocol():
    assert st.WINDOW == 250 and st.DRIFT_REF_ROWS == 20_000 and st.ECE_TIE == 0.0005
    assert (st.INJ_START, st.INJ_ATK_SHARE, st.LAT_FACTOR) == (75, 0.05, 1.5)
    assert (st.PSI_FIXED, st.KS_Q, st.P_NOMINAL, st.MART_EPS, st.MART_THR) == (0.25, 0.01, 0.01, 0.92, 100.0)
    assert st.ALPHAS == (0.05, 0.01)


def test_choose_calibrator():
    assert st.choose_calibrator({"C0": 0.01, "C1": 0.004, "C2": 0.003}) == "C2"
    assert st.choose_calibrator({"C0": 0.01, "C1": 0.0034, "C2": 0.003}) == "C1"
    assert st.choose_calibrator({"C0": 0.001, "C1": 0.004, "C2": 0.003}) == "C0"


def test_choose_conformal():
    cov = {"marginal@0.01": {"coverage": 0.991, "singleton_share": 0.95},
           "mondrian@0.01": {"coverage": 0.985, "singleton_share": 0.97},
           "marginal@0.05": {"coverage": 0.95, "singleton_share": 0.99}}
    w, why = st.choose_conformal(cov)
    assert w == "mondrian@0.01" and "marginal@0.01" in why  # closest-coverage reading recorded
    cov["mondrian@0.01"]["coverage"] = 0.97
    assert st.choose_conformal(cov)[0] == "marginal@0.01"
    cov["marginal@0.01"]["coverage"] = 0.95
    assert st.choose_conformal(cov)[0] == "marginal@0.01"  # fallback


def test_tier_summary_counts():
    y = np.array([0, 0, 0, 1, 1, 2])
    tiers = np.array([BENIGN, KNOWN_ATTACK, UNKNOWN, KNOWN_ATTACK, BENIGN, UNCERTAIN], dtype=object)
    s69 = np.array([0, 1, 0, 1, 0, 2])
    s = st.tier_summary(tiers, y, s69)
    assert s["benign_known_attack_rate"] == pytest.approx(1 / 3) and s["attack_silent_benign"] == 1
    assert s["attack_surfaced_rate"] == pytest.approx(2 / 3) and s["s69_attack_silent_benign"] == 1
    assert st.tier_table(tiers, y)["Benign"]["unknown"] == 1


def test_latency_shift_scales_timing_and_rates_only():
    names = ["Flow Duration", "Flow IAT Mean", "Flow Bytes/s", "Total Fwd Packets", "Idle Max", "Active Mean"]
    X = np.ones((2, 6))
    Y = st.latency_shift(X, names, 1.5)
    assert Y[0].tolist() == [1.5, 1.5, 1 / 1.5, 1.0, 1.5, 1.5] and X[0, 0] == 1.0


def test_windows_and_detection_delay():
    assert [(w.start, w.stop) for w in st.windows(760, 250)] == [(0, 250), (250, 500), (500, 750)]
    d = st.detection_delay([False, True, False, False, True, True], onset=3)
    assert d["false_alarms_before_onset"] == 1 and d["delay_windows"] == 1
    assert st.detection_delay([False] * 5, 2)["detected"] is False


def test_monitor_quiet_on_null_and_loud_on_shift():
    r = np.random.default_rng(0)
    ref = r.normal(size=(5000, 3))
    ref_pred = np.zeros(5000, int)
    ref_ood = r.random(5000)
    mon = st.Monitor(ref, ref_pred, ref_ood, tau_unk=0.99, d1_threshold=0.2)
    null = st.run_stream(mon, r.normal(size=(2500, 3)), np.zeros(2500, int), r.random(2500), np.zeros(2500, int))
    s = st.summarise(null)
    assert s["D0"]["alarms"] == 0 and s["D3"]["alarms"] == 0
    mon2 = st.Monitor(ref, ref_pred, ref_ood, tau_unk=0.99, d1_threshold=0.2)
    shifted = r.normal(size=(2500, 3)) + [0, 0, 2]
    w = st.run_stream(mon2, shifted, np.ones(2500, int), r.random(2500) + 0.5, np.zeros(2500, int))
    s2_ = st.summarise(w, onset=0)
    for d in ("D0", "D1", "D2", "D3", "D4", "D5"):
        assert s2_[d]["delay_windows"] == 0, d
    assert s2_["oracle"]["oracle_error_rate"]["post"] == 1.0


def test_supplementary_picks_best_feature_space_scorer_only():
    from ml.training.s2_supplementary import pick_feature_space_scorer
    m = {"MSP": 0.99, "CP": 0.95, "ENERGY": 0.97, "KNN10-F69": 0.90, "MAHA-F65": 0.89, "IF-F69": 0.896}
    assert pick_feature_space_scorer(m) == "KNN10-F69"
