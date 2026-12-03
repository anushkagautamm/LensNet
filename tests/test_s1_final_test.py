"""S1 final-test acceptance rule (docs/S1_MODEL_COMPARISON.md §10.3) and one-shot guard. Synthetic only."""

import pytest

from ml.training import s1_final_test as ft


def _c(f1=0.8220, missed=988, fa=100):
    return {"macro_f1": f1, "missed_attacks": missed, "benign_false_alarms": fa}


def test_constants_match_report():
    text = ft.REPORT_DOC.read_text(encoding="utf-8")
    assert "within 0.005 of B0's recorded 0.8220" in text and "(988 and 100)" in text
    assert ft.B0_RECORDED["missed_attacks"] == 988 and ft.B0_RECORDED["benign_false_alarms"] == 100
    assert round(ft.B0_RECORDED["macro_f1"], 4) == 0.8220
    assert (ft.F1_TOL, ft.REL_INCREASE, ft.ABS_INCREASE) == (0.005, 0.10, 20)


def test_equal_to_baseline_is_accepted():
    assert ft.acceptance_decision(_c())["accept"]


def test_f1_boundary():
    base = ft.B0_RECORDED["macro_f1"]
    assert ft.acceptance_decision(_c(f1=base - 0.005))["accept"]
    assert not ft.acceptance_decision(_c(f1=base - 0.0051))["accept"]


def test_false_alarm_regression_needs_both_relative_and_absolute():
    assert ft.acceptance_decision(_c(fa=119))["accept"]        # +19: below 20 flows
    assert not ft.acceptance_decision(_c(fa=120))["accept"]    # +20 and +20%
    small = {"macro_f1": 0.9, "missed_attacks": 10, "benign_false_alarms": 10}
    assert ft.acceptance_decision(_c(fa=29), base=small)["checks"]["benign_false_alarms"]["pass"]  # +19 flows
    assert not ft.acceptance_decision(_c(fa=30), base=small)["checks"]["benign_false_alarms"]["pass"]


def test_missed_attack_regression_threshold():
    assert ft.acceptance_decision(_c(missed=1086))["accept"]      # +98 < 10% of 988
    assert not ft.acceptance_decision(_c(missed=1087))["accept"]  # +99 >= 98.8 and >= 20
    assert ft.acceptance_decision(_c(missed=500))["accept"]       # improvements always pass


def test_main_refuses_second_run(tmp_path, monkeypatch):
    p = tmp_path / "s1_final_test.json"
    p.write_text("{}")
    monkeypatch.setattr(ft, "RESULT_PATH", p)
    with pytest.raises(SystemExit):
        ft.main()
