"""D12 tier policy: invalid / unknown / known_attack / benign / uncertain.

Protocol: docs/S2_PROTOCOL.md §3.4. Rules, evaluated in order:

1. ``invalid``      feature validation failed (handled by the pipeline; never scored)
2. ``unknown``      open-set score > tau_unk
3. ``known_attack`` conformal set == {one attack class} and attack score A >= tau_atk
4. ``benign``       conformal set == {Benign} and A < tau_low
5. ``uncertain``    everything else

A = 1 - p(Benign). ``unknown`` and ``uncertain`` are **never** labelled malicious.

Threshold rule: docs/S2_PROTOCOL_AMENDMENT_1.md (A1). tau_low is capped at tau_atk only when the
0.05% benign known_attack budget binds; ``rule="prereg"`` reproduces the literal pre-registered rule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

INVALID, UNKNOWN, UNCERTAIN, BENIGN, KNOWN_ATTACK = "invalid", "unknown", "uncertain", "benign", "known_attack"
OUTCOMES = (INVALID, UNKNOWN, UNCERTAIN, BENIGN, KNOWN_ATTACK)

MEANING = {
    INVALID: "Not classified: the flow failed feature validation (data-quality issue).",
    UNKNOWN: "Unfamiliar traffic: not like the training data. Not evidence of an attack.",
    UNCERTAIN: "The model is not sure; review. Not a confirmed attack.",
    BENIGN: "Consistent with known benign traffic.",
    KNOWN_ATTACK: "Matches a known attack class with sufficient confidence.",
}


@dataclass
class TierThresholds:
    tau_unk: float
    tau_atk: float
    tau_low: float
    benign_index: int = 0
    rule: str = "A1"
    atk_budget_binds: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def _smallest_threshold_with_cap(values: np.ndarray, n_total: int, max_rate: float) -> tuple[float, bool]:
    """Smallest t such that count(values >= t) <= floor(max_rate * n_total), and whether the cap binds."""
    v = np.sort(np.asarray(values, dtype=np.float64))[::-1]
    allowed = int(np.floor(max_rate * n_total))
    if len(v) <= allowed:
        return 0.0, False
    return float(np.nextafter(v[allowed], np.inf)), True


def fit_thresholds(ood_known: np.ndarray, ood_benign: np.ndarray, sets_benign: np.ndarray, attack_benign: np.ndarray,
                   benign_index: int = 0, unk_rate: float = 0.01, atk_rate: float = 0.0005,
                   low_rate: float = 0.01, rule: str = "A1") -> TierThresholds:
    """Fit tau_unk, tau_atk, tau_low on calibration data (known flows; benign flows).

    ``rule="A1"`` (default, Amendment 1): cap tau_low at tau_atk only when the tau_atk budget binds.
    ``rule="prereg"``: always cap (literal pre-registered rule; empties ``benign`` when tau_atk = 0)."""
    if rule not in ("A1", "prereg"):
        raise ValueError(f"unknown rule {rule!r}")
    from ml.openset.scorers import threshold_for_rate
    tau_unk = threshold_for_rate(ood_known, unk_rate)
    n_b = len(attack_benign)
    single_attack = (sets_benign.sum(1) == 1) & ~sets_benign[:, benign_index]
    eligible = (np.asarray(ood_benign) <= tau_unk) & single_attack
    tau_atk, binds = _smallest_threshold_with_cap(np.asarray(attack_benign)[eligible], n_b, atk_rate)
    tau_low, _ = _smallest_threshold_with_cap(attack_benign, n_b, low_rate)
    if rule == "prereg" or binds:
        tau_low = min(tau_low, tau_atk)
    return TierThresholds(float(tau_unk), float(tau_atk), float(tau_low), int(benign_index), rule, bool(binds))


def assign_tiers(ood: np.ndarray, sets: np.ndarray, attack_score: np.ndarray, th: TierThresholds) -> np.ndarray:
    """Vectorised tiers for valid flows (rules 2-5)."""
    ood, sets, A = np.asarray(ood), np.asarray(sets, bool), np.asarray(attack_score)
    size = sets.sum(1)
    only_benign = (size == 1) & sets[:, th.benign_index]
    single_attack = (size == 1) & ~sets[:, th.benign_index]
    out = np.full(len(ood), UNCERTAIN, dtype=object)
    out[only_benign & (A < th.tau_low)] = BENIGN
    out[single_attack & (A >= th.tau_atk)] = KNOWN_ATTACK
    out[ood > th.tau_unk] = UNKNOWN
    return out
