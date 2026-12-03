"""S1 pre-registered selection logic (docs/S1_PROTOCOL.md §2-§4) on synthetic inputs."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from ml.training import s1_reliability as s1


def test_protocol_constants_match_document():
    text = s1.PROTOCOL_DOC.read_text(encoding="utf-8")
    assert s1.MAX_ITER == 300 and s1.STAGE_STEP == 10 and s1.ITER_TOL == 0.002
    assert s1.SEEDS == (42, 43, 44)
    assert (s1.G1_TOL, s1.G2_MAX_RAW, s1.G3_MAX_RANGE, s1.TIE_MARGIN) == (0.005, 100.0, 0.01, 0.005)
    assert s1.STABLE_PARAMS["l2_regularization"] == 1.0 and s1.STABLE_PARAMS["early_stopping"] is False
    assert s1.FEATURE_SETS["F65"] == s1.SHORTCUTS and len(s1.SHORTCUTS) == 4
    for f in s1.SHORTCUTS:
        assert f in text


def test_select_iteration_prefers_smallest_within_tolerance():
    curve = {10: 0.80, 20: 0.915, 30: 0.9165, 40: 0.917, 50: 0.910}
    assert s1.select_iteration(curve, tol=0.002) == 20
    assert s1.select_iteration(curve, tol=0.0) == 40
    with pytest.raises(ValueError):
        s1.select_iteration({})


def test_reliability_gates():
    good = s1.reliability_gates({10: 0.9, 300: 0.898}, max_abs_raw=40.0, seed_f1=[0.90, 0.905, 0.899])
    assert good["all_pass"]
    diverged = s1.reliability_gates({10: 0.92, 300: 0.12}, 40.0, [0.9, 0.9, 0.9])
    assert not diverged["G1"]["pass"] and not diverged["all_pass"]
    exploding = s1.reliability_gates({10: 0.9, 300: 0.9}, 100.0, [0.9, 0.9, 0.9])
    assert not exploding["G2"]["pass"]  # strict "< 100"
    unstable = s1.reliability_gates({10: 0.9, 300: 0.9}, 5.0, [0.90, 0.88, 0.905])
    assert not unstable["G3"]["pass"]


def _c(ok, f1, rec=0.99, fpr=0.001):
    return {"gates_pass": ok, "mean_f1": f1, "attack_recall": rec, "benign_fpr": fpr}


def test_select_candidate_prefers_fewer_shortcuts_within_tie():
    w, why = s1.select_candidate({"F69": _c(True, 0.920), "F68": _c(True, 0.917), "F65": _c(True, 0.9155)})
    assert w == "F65" and "F65" in why


def test_select_candidate_outside_tie_takes_best():
    w, _ = s1.select_candidate({"F69": _c(True, 0.920), "F68": _c(True, 0.912), "F65": _c(True, 0.90)})
    assert w == "F69"


def test_select_candidate_ignores_failed_gates_and_handles_none():
    w, _ = s1.select_candidate({"F69": _c(True, 0.92), "F65": _c(False, 0.95)})
    assert w == "F69"
    w, why = s1.select_candidate({"F69": _c(False, 0.92)})
    assert w is None and "no recommendation" in why.lower()


def test_select_candidate_tie_break_on_recall_then_fpr_with_custom_preference():
    cands = {"A": _c(True, 0.92, rec=0.98), "B": _c(True, 0.92, rec=0.99)}
    w, _ = s1.select_candidate(cands, preference=["A", "B"])
    assert w == "A"  # preference order comes first
    w, _ = s1.select_candidate({"F69": _c(True, 0.92, rec=0.99)}, preference=s1.PREFERENCE)
    assert w == "F69"


def test_group_summaries_and_chronological_recall():
    y = np.array([0, 0, 1, 1, 1, 1, 0, 6])
    p = np.array([0, 3, 1, 0, 1, 1, 0, 0])
    files = np.array(["a", "a", "a", "a", "b", "b", "b", "b"])
    g = s1.group_summaries(y, p, files)
    assert g["a"]["rows"] == 4 and g["a"]["benign_false_alarms"] == 1 and g["a"]["benign_fp_to"] == {"PortScan": 1}
    assert g["a"]["recall_by_class"]["DoS"] == 0.5 and g["b"]["recall_by_class"]["Bot"] == 0.0
    rows = pd.DataFrame({"source_file": files, "raw_label": ["BENIGN", "BENIGN", "DoS Hulk", "DoS Hulk",
                                                             "DoS Hulk", "DoS Hulk", "BENIGN", "Bot"],
                         "source_row": [1, 2, 4, 3, 1, 2, 3, 4]})
    cr = s1.chronological_recall(y, p, rows, n_blocks=2)
    assert cr["a | DoS Hulk"] == [0.0, 1.0]  # source_row 3 (wrong) comes before 4 (right)
    assert cr["b | DoS Hulk"] == [1.0, 1.0] and cr["b | Bot"] == [0.0]
    assert not any("BENIGN" in k for k in cr)


def test_max_abs_leaf_by_iteration_shape():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(300, 4)), rng.integers(0, 3, 300)
    m = HistGradientBoostingClassifier(max_iter=7, random_state=0).fit(X, y)
    leaf = s1.max_abs_leaf_by_iteration(m)
    assert len(leaf) == m.n_iter_ and all(v >= 0 for v in leaf)
