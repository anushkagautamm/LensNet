"""Phase 2B · S2-F: fused confidence-and-distance open-set scorer (frozen protocol
docs/S2F_FUSION_PROTOCOL.md, sha256 recorded in DECISIONS_LOG.md). Nothing runs on import.

    python -m ml.training.s2f_fusion openset    # E1/E2 (+ G0 gate, determinism, bootstrap)
    python -m ml.training.s2f_fusion benign     # E3.1 held-out benign traffic evaluation (+ G0 probe gate)
    python -m ml.training.s2f_fusion deploy     # E4 tier policy / workload, E3.2 unseen ports, E3.3 out-of-scope rows
    python -m ml.training.s2f_fusion overhead   # E5 overhead and compatibility, Amendment 1 method
                                                # (run with nothing else heavy)
    python -m ml.training.s2f_fusion verdict    # §8 acceptance gates from the saved results
    add --smoke DIR for a subsample run that writes only to DIR

Rules enforced in code:
- every stage first checks that the protocol file still has its frozen SHA-256;
- the test partition is never read (``ml.data_access`` records reads; a stage aborts if ``test`` appears);
- ``models/`` is hashed before and after each stage and must be unchanged; nothing is saved under ``models/``;
- results go to ``data/metadata/s2f_fusion.json`` (one section per stage) and ``s2f_overhead.json``;
  a section that already exists is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from ml.artifacts import sha256_file  # noqa: E402
from ml.config import CLASS_ORDER, METADATA_DIR, MODELS_DIR  # noqa: E402
from ml.data_access import partition_access_record  # noqa: E402
from ml.openset import msp_score, stratified_reference, threshold_for_rate  # noqa: E402
from ml.openset.fusion import (FusedOpenSetScorer, cp_pvalue, marginal_pvalue, merge_avg, merge_min,  # noqa: E402
                               score_from_pvalue)
from ml.openset.scorers import conformal_pvalue_score  # noqa: E402
from ml.splits import compute_validation_halves  # noqa: E402
from ml.training.s2_experiments import (ATTACKS, LOCO_PARAMS, REF_PER_CLASS, S69, Data, _cp_crossfit, log,  # noqa: E402
                                        openset_metrics, scorer_factory, threshold_free)

PROJECT = Path(__file__).resolve().parents[2]
PROTOCOL_DOC = PROJECT / "docs" / "S2F_FUSION_PROTOCOL.md"
FROZEN_SHA256 = "797b7a1a31d9d3f46edb72a122aa3c5ba459ff98e16b15372333bb05eeb4be75"
AMENDMENT_DOC = PROJECT / "docs" / "S2F_PROTOCOL_AMENDMENT_1.md"     # E5 timing method (approved 2026-11-16)
AMENDMENT_SHA256 = "e41279939f4266076b80c70823acd2a2ba5fd02d52743e1a5b23a41b1597b21e"
K = len(CLASS_ORDER)

# ---- frozen settings (docs/S2F_FUSION_PROTOCOL.md) --------------------------
PRIMARY = "FUSE-MIN"
COMPARATORS = ("MSP", "CP", "KNN10-F69")
ABLATIONS = ("FUSE-AVG", "FUSE-MIN-CP", "FUSE-MIN-F65")
SCORERS = (PRIMARY, *COMPARATORS, *ABLATIONS)
RAW_SCORERS = ("MSP", "KNN10-F69")          # no calibration step (E2 table, row 1)
FOCUS = ("PortScan", "Bot", "WebAttack")
UNK_RATE = 0.01                               # review budget (S2-c unchanged)
SENS_RATES = (0.005, 0.02)                    # descriptive only
BOOT_N, BOOT_SEED = 1000, 42                  # §7.1
BLOCK_MAX, MIN_BLOCKS = 1000, 20              # L_s = min(1000, max(1, n_s // 20))
BONF_LEVEL = 1 - 0.05 / 3                     # 98.33%
CI_LEVEL = 0.95
G0_TOL = 1e-6                                 # AUROC reproduction
PROBE_TOL = 1e-9                              # S2 probe reproduction (deterministic)
G1_MARGIN = 0.02
G2A_MARGIN = 0.05
G3_LINE = 0.05
G4_UNK, G4_ATK = 0.01, 0.0005
G5_RATIO, G5_MEM_MB = 2.0, 250.0
HALVES = ("val_select", "val_calibrate")
DIRECTIONS = ("A_to_B", "B_to_A")


class ProtocolStop(SystemExit):
    """A stop rule of protocol §10 fired."""


class UndefinedMetricError(RuntimeError):
    """A metric was undefined (NaN); protocol §7.1(7) requires the run to stop."""


# ===================================================== pure, tested logic ==
def check_protocol(path: Path = PROTOCOL_DOC, expected: str = FROZEN_SHA256) -> str:
    h = sha256_file(path)
    if h != expected:
        raise ProtocolStop(f"protocol hash {h} != frozen {expected}; stop (protocol §10)")
    return h


def sub_folds(rows, fold_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split one cross-fit fold into sub-folds 1 and 2 by the S2 capture-order rule (protocol E2)."""
    s1, s2 = compute_validation_halves(rows.iloc[fold_idx].reset_index(drop=True))
    return fold_idx[s1], fold_idx[s2]


def half_structure(rows, folds) -> dict:
    """Folds A/B, sub-folds A1/A2/B1/B2, and a per-row sub-fold label (0=A1, 1=A2, 2=B1, 3=B2)."""
    a, b = (np.asarray(f, dtype=np.int64) for f in folds)
    a1, a2 = sub_folds(rows, a)
    b1, b2 = sub_folds(rows, b)
    n = len(rows)
    lab = np.full(n, -1, dtype=np.int64)
    for k, idx in enumerate((a1, a2, b1, b2)):
        lab[idx] = k
    if (lab < 0).any():
        raise ProtocolStop("sub-folds do not cover the half")
    return {"n": n, "A": a, "B": b, "A1": a1, "A2": a2, "B1": b1, "B2": b2, "subfold": lab}


def direction_sets(st: dict) -> dict[str, dict]:
    """E2 directions: F = fit fold, E = evaluated fold, F1 = calibration sub-fold, F2 = threshold sub-fold."""
    return {"A_to_B": {"F": st["A"], "E": st["B"], "F1": st["A1"], "F2": st["A2"]},
            "B_to_A": {"F": st["B"], "E": st["A"], "F1": st["B1"], "F2": st["B2"]}}


def e2_index_sets(d: dict, known: np.ndarray, raw: bool) -> dict:
    """Rows that set tau, the calibration reference (None for raw scores), and the evaluated rows."""
    if raw:
        return {"thr": d["F"][known[d["F"]]], "ref": None, "eval": d["E"]}
    return {"thr": d["F2"][known[d["F2"]]], "ref": d["F1"][known[d["F1"]]], "eval": d["E"]}


def block_length(n_s: int) -> int:
    return min(BLOCK_MAX, max(1, n_s // MIN_BLOCKS))


def make_strata(subfold: np.ndarray, y: np.ndarray, n_classes: int = K) -> list[dict]:
    """(sub-fold, class) strata in fixed order, each cut into contiguous blocks in stored order."""
    out = []
    for sf in range(4):
        for c in range(n_classes):
            rows = np.flatnonzero((subfold == sf) & (y == c))
            if len(rows) == 0:
                raise ProtocolStop(f"empty bootstrap stratum (sub-fold {sf}, class {c}); stop (protocol §7.1(7))")
            L = block_length(len(rows))
            starts = np.arange(0, len(rows), L)
            out.append({"key": (sf, c), "rows": rows, "L": L,
                        "bounds": [(int(s), int(min(s + L, len(rows)))) for s in starts]})
    return out


class Resampler:
    """One replicate draw = one draw per stratum (in fixed order) from a shared generator."""

    def __init__(self, strata: list[dict], n: int):
        self.strata, self.n = strata, n

    def weights(self, rng: np.random.Generator) -> np.ndarray:
        w = np.zeros(self.n, dtype=np.int64)
        for s in self.strata:
            b = len(s["bounds"])
            for j in rng.integers(0, b, size=b):
                lo, hi = s["bounds"][j]
                w[s["rows"][lo:hi]] += 1
        return w


class WeightedAUROC:
    """AUROC of a resample given as row multiplicities ``w`` (Mann-Whitney with average-rank ties)."""

    def __init__(self, score: np.ndarray, positive: np.ndarray):
        score = np.asarray(score, dtype=np.float64)
        self.order = np.argsort(score, kind="mergesort").astype(np.int64)
        sv = score[self.order]
        self.starts = np.flatnonzero(np.r_[True, sv[1:] != sv[:-1]])
        self.pos = np.asarray(positive, bool)[self.order]

    def __call__(self, w: np.ndarray) -> float:
        ws = w[self.order].astype(np.float64)
        wu = np.where(self.pos, ws, 0.0)
        gu = np.add.reduceat(wu, self.starts)
        gk = np.add.reduceat(ws - wu, self.starts)
        tu, tk = gu.sum(), gk.sum()
        if tu == 0 or tk == 0:
            return float("nan")
        below = np.cumsum(gk) - gk
        return float((gu * (below + 0.5 * gk)).sum() / (tu * tk))


def weighted_threshold(vals_sorted: np.ndarray, w_sorted: np.ndarray, rate: float) -> float:
    """``threshold_for_rate`` on the multiset given by sorted values and their multiplicities."""
    cum = np.cumsum(w_sorted)
    N = int(cum[-1]) if len(cum) else 0
    if N == 0:
        return float("nan")
    allowed = int(np.floor(rate * N))
    if allowed >= N:
        return float("-inf")
    return float(vals_sorted[int(np.searchsorted(cum, N - allowed - 1, side="right"))])


class WeightedRecall:
    """Pooled-over-directions unknown recall of a resample (thresholds recomputed from resampled rows)."""

    def __init__(self, parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]], rate: float):
        self.rate, self.parts = rate, []
        for score, thr, eval_unknown in parts:
            o = thr[np.argsort(score[thr], kind="mergesort")]
            self.parts.append((o, score[o], eval_unknown, score[eval_unknown]))

    def __call__(self, w: np.ndarray) -> float:
        num = den = 0
        for o, vals, eu, eu_s in self.parts:
            tau = weighted_threshold(vals, w[o], self.rate)
            if math.isnan(tau):
                return float("nan")
            we = w[eu]
            num += int(we[eu_s > tau].sum())
            den += int(we.sum())
        return num / den if den else float("nan")


def check_defined(values, what: str) -> None:
    a = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise UndefinedMetricError(f"undefined metric in {what}; stop (protocol §7.1(7))")


def family_mean(values) -> float:
    """Equal 1/6 weight per family (protocol §7.1(6))."""
    v = np.asarray(values, dtype=np.float64)
    if v.shape[-1] != len(ATTACKS):
        raise ValueError("expected one value per LOCO family")
    check_defined(v, "family mean")
    return float(v.mean(-1)) if v.ndim == 1 else v.mean(-1)


def pct_interval(samples: np.ndarray, level: float) -> list[float]:
    lo = (1 - level) / 2 * 100
    return [float(x) for x in np.percentile(np.asarray(samples, np.float64), [lo, 100 - lo])]


def overall_verdict(g: dict[str, bool]) -> str:
    """§8: ACCEPT if every criterion passes; PARTIAL if P1 passes and P2 does not; REJECT otherwise."""
    if all(g.values()):
        return "ACCEPT as candidate"
    if g.get("P1") and not g.get("P2"):
        return "PARTIAL"
    return "REJECT"


def e3_direction_sets(other_rows: np.ndarray, fold_a: np.ndarray, fold_b: np.ndarray) -> dict[str, dict]:
    """E3 p-value scorers: C = other-file val_select rows; direction 1 calibrates on C_B, sets tau on C_A."""
    ca = np.intersect1d(other_rows, fold_a)
    cb = np.intersect1d(other_rows, fold_b)
    return {"dir1": {"thr": ca, "ref": cb}, "dir2": {"thr": cb, "ref": ca}}


# ================================================================ helpers ==
def _jd(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def _out_path(smoke: Path | None) -> Path:
    return (smoke / "s2f_fusion_smoke.json") if smoke else METADATA_DIR / "s2f_fusion.json"


def _overhead_path(smoke: Path | None) -> Path:
    return (smoke / "s2f_overhead_smoke.json") if smoke else METADATA_DIR / "s2f_overhead.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _refuse_existing(path: Path, section: str | None) -> None:
    if section is None and path.exists():
        raise SystemExit(f"{path} exists; refusing to overwrite")
    if section is not None and section in _load(path):
        raise SystemExit(f"section '{section}' already in {path}; refusing to overwrite")


def _write_section(path: Path, section: str, payload: dict) -> None:
    d = _load(path)
    if section in d:
        raise SystemExit(f"section '{section}' already in {path}; refusing to overwrite")
    d[section] = payload
    path.write_text(json.dumps(d, indent=1, default=_jd), encoding="utf-8")
    log(f"written {path} [{section}]")


def models_hashes() -> dict[str, str]:
    """SHA-256 of every file under models/ (S69, B0, active.json, the S2 bundle). Never touches data/."""
    return {p.relative_to(MODELS_DIR).as_posix(): sha256_file(p)
            for p in sorted(MODELS_DIR.rglob("*")) if p.is_file()}


def _begin() -> dict:
    proto = check_protocol()
    amend = check_protocol(AMENDMENT_DOC, AMENDMENT_SHA256)
    return {"t0": time.time(), "protocol_sha256": proto, "amendment_1_sha256": amend, "models_before": models_hashes()}


def _finish(ctx: dict, payload: dict, smoke: Path | None) -> dict:
    parts = sorted({e["partition"] for e in partition_access_record()})
    if "test" in parts:
        raise ProtocolStop("the test partition was read; stop")
    after = models_hashes()
    payload.update({"smoke": smoke is not None, "protocol_sha256": ctx["protocol_sha256"],
                    "protocol_sha256_matches_frozen": ctx["protocol_sha256"] == FROZEN_SHA256,
                    "amendment_1_sha256": ctx["amendment_1_sha256"],
                    "partitions_read": parts, "models_unchanged": after == ctx["models_before"],
                    "models_sha256": after, "elapsed_seconds": round(time.time() - ctx["t0"], 1)})
    if after != ctx["models_before"]:
        raise ProtocolStop("models/ changed during the stage; stop")
    return payload


def _loco_params(smoke: Path | None) -> dict:
    return dict(LOCO_PARAMS, max_iter=10) if smoke else dict(LOCO_PARAMS)


# ============================================================ E1 / E2 ==
def build_scores(proba, d69, d65, unknown, st, folds, cp_auc) -> tuple[dict, dict]:
    """E1 score versions (cross-fit against the other fold) and E2 versions per direction (§3.5 table)."""
    msp = msp_score(proba)
    known = ~unknown
    n = len(msp)
    pc, p69, p65 = np.empty(n), np.empty(n), np.empty(n)
    for ev, cal in ((st["A"], st["B"]), (st["B"], st["A"])):
        ck = cal[known[cal]]
        pc[ev] = marginal_pvalue(msp[ev], msp[ck])
        p69[ev] = marginal_pvalue(d69[ev], d69[ck])
        p65[ev] = marginal_pvalue(d65[ev], d65[ck])
    pcp = 1.0 - cp_auc  # identical reference to _cp_crossfit (other fold's known flows)
    auc = {"MSP": msp, "CP": cp_auc, "KNN10-F69": d69,
           "FUSE-MIN": score_from_pvalue(merge_min(pc, p69)), "FUSE-AVG": score_from_pvalue(merge_avg(pc, p69)),
           "FUSE-MIN-CP": score_from_pvalue(merge_min(pcp, p69)),
           "FUSE-MIN-F65": score_from_pvalue(merge_min(pc, p65))}
    op = {}
    for dname, d in direction_sets(st).items():
        sets_p = e2_index_sets(d, known, raw=False)
        sets_r = e2_index_sets(d, known, raw=True)
        ref = sets_p["ref"]
        rows = np.concatenate([d["F2"], d["E"]])
        full = {k: np.full(n, np.nan) for k in ("pc", "p69", "p65", "cp")}
        full["pc"][rows] = marginal_pvalue(msp[rows], msp[ref])
        full["p69"][rows] = marginal_pvalue(d69[rows], d69[ref])
        full["p65"][rows] = marginal_pvalue(d65[rows], d65[ref])
        full["cp"][rows] = conformal_pvalue_score(proba[rows], proba[ref])
        pcp_d = 1.0 - full["cp"]
        scores = {"MSP": msp, "KNN10-F69": d69, "CP": full["cp"],
                  "FUSE-MIN": score_from_pvalue(merge_min(full["pc"], full["p69"])),
                  "FUSE-AVG": score_from_pvalue(merge_avg(full["pc"], full["p69"])),
                  "FUSE-MIN-CP": score_from_pvalue(merge_min(pcp_d, full["p69"])),
                  "FUSE-MIN-F65": score_from_pvalue(merge_min(full["pc"], full["p65"]))}
        op[dname] = {sid: (s, sets_r if sid in RAW_SCORERS else sets_p) for sid, s in scores.items()}
    return auc, op


def _e2_metrics(op, unknown, y, pred, known_classes) -> dict:
    out = {}
    for sid in SCORERS:
        per_dir, pooled = {}, {"flagged_unknown": 0, "unknown_rows": 0, "alerted_as_other_attack": 0,
                               "silent_benign": 0, "known_flagged": 0, "known_rows": 0,
                               **{f"flagged_at_{r}": 0 for r in SENS_RATES}}
        for dname in DIRECTIONS:
            s, sets = op[dname][sid]
            thr, ev = sets["thr"], sets["eval"]
            tau = threshold_for_rate(s[thr], UNK_RATE)
            m = openset_metrics(s[ev], unknown[ev], y[ev], pred[ev], tau, known_classes)
            sens = {}
            for r in SENS_RATES:
                t_r = threshold_for_rate(s[thr], r)
                f = int(np.sum(s[ev][unknown[ev]] > t_r))
                sens[str(r)] = {"tau": t_r, "unknown_recall": f / max(1, int(unknown[ev].sum()))}
                pooled[f"flagged_at_{r}"] += f
            m["sensitivity"] = sens
            m["threshold_rows"] = int(len(thr))
            m["calibration_rows"] = None if sets["ref"] is None else int(len(sets["ref"]))
            per_dir[dname] = m
            k_ev = ~unknown[ev]
            pooled["flagged_unknown"] += m["fate"]["flagged_unknown"]
            pooled["alerted_as_other_attack"] += m["fate"]["alerted_as_other_attack"]
            pooled["silent_benign"] += m["fate"]["silent_benign"]
            pooled["unknown_rows"] += m["unknown_rows"]
            pooled["known_flagged"] += int(np.sum(s[ev][k_ev] > tau))
            pooled["known_rows"] += int(k_ev.sum())
        u = pooled["unknown_rows"]
        pooled["unknown_recall"] = pooled["flagged_unknown"] / u if u else float("nan")
        pooled["silent_miss_rate"] = pooled["silent_benign"] / u if u else float("nan")
        pooled["known_flag_rate"] = pooled["known_flagged"] / pooled["known_rows"]
        for r in SENS_RATES:
            pooled[f"unknown_recall_at_{r}"] = pooled[f"flagged_at_{r}"] / u if u else float("nan")
        check_defined([pooled["unknown_recall"]], f"E2 {sid}")
        out[sid] = {"per_direction": per_dir, "pooled": pooled}
    return out


def _s2_comparable(auc, unknown, y, pred, folds, known_classes, half) -> dict:
    """Descriptive only: the exact S2 operating-point rules (in-sample val_select; S2 cross-fit val_calibrate)."""
    from ml.training.s2_experiments import crossfit_metrics
    out = {}
    for sid in SCORERS:
        s = auc[sid]
        if half == "val_select":
            tau = threshold_for_rate(s[~unknown], UNK_RATE)
            out[sid] = {"in_sample": openset_metrics(s, unknown, y, pred, tau, known_classes)}
        else:
            out[sid] = {"s2_crossfit": crossfit_metrics(s, unknown, y, pred, folds[0], folds[1], known_classes)}
    return out


def cmd_openset(smoke: Path | None, g0_ref_path: Path) -> None:
    ctx = _begin()
    out_path = _out_path(smoke)
    _refuse_existing(out_path, "openset")
    g0_ref = json.loads(g0_ref_path.read_text(encoding="utf-8"))
    D = Data(smoke=smoke is not None)
    params = _loco_params(smoke)
    H = {"val_select": {"X": D.Xs, "y": D.ys, "rows": D.rows_s, "folds": D.fold_s},
         "val_calibrate": {"X": D.Xc, "y": D.yc, "rows": D.rows_c, "folds": D.fold_c}}
    for h, d in H.items():
        d["st"] = half_structure(d["rows"], d["folds"])
        d["strata"] = make_strata(d["st"]["subfold"], d["y"])   # stops if any stratum is empty
    log(f"train {len(D.ytr)}, val_select {len(D.ys)}, val_calibrate {len(D.yc)}; strata non-empty")

    # ---- phase 1: comparators only, then the G0 gate (no fused score exists yet) ----
    cache, g0 = {}, {}
    for c in ATTACKS:
        cname, tf = CLASS_ORDER[c], time.time()
        known_classes = [k for k in range(K) if k != c]
        keep = D.ytr != c
        remap = np.full(K, -1)
        remap[known_classes] = np.arange(len(known_classes))
        clf = HistGradientBoostingClassifier(**params).fit(D.Xtr[keep], remap[D.ytr[keep]])
        back = np.array(known_classes)
        ref = stratified_reference(D.ytr, REF_PER_CLASS, seed=0, exclude_classes=(c,))
        knn69, _ = scorer_factory("KNN10-F69", D.Xtr[ref], D.ytr[ref], D.names)
        cache[c] = {"ref": ref, "known_classes": known_classes}
        for h, d in H.items():
            proba = clf.predict_proba(d["X"])
            unknown = d["y"] == c
            e = {"proba": proba, "pred": back[proba.argmax(1)], "unknown": unknown, "d69": knn69(d["X"]),
                 "cp": _cp_crossfit(proba, unknown, d["folds"])}
            cache[c][h] = e
            for sid, s in (("MSP", msp_score(proba)), ("CP", e["cp"]), ("KNN10-F69", e["d69"])):
                a = threshold_free(s, unknown)["auroc"]
                r = g0_ref["per_fold"][cname][h][sid]["auroc"]
                g0[f"{cname}|{h}|{sid}"] = {"auroc": a, "s2_auroc": r, "abs_diff": abs(a - r)}
        log(f"phase 1 {cname}: " + ", ".join(f"{k.split('|')[2]}@{k.split('|')[1][4:7]} {v['auroc']:.4f}"
                                             for k, v in g0.items() if k.startswith(cname + "|"))
            + f" ({time.time() - tf:.0f}s)")
    g0_pass = all(v["abs_diff"] <= G0_TOL for v in g0.values())
    log(f"G0 reproduction gate: {'PASS' if g0_pass else 'FAIL'} (max diff {max(v['abs_diff'] for v in g0.values()):.2e})")
    if not g0_pass:
        _write_section(out_path, "openset", _finish(ctx, {"status": "STOPPED_AT_G0", "g0": g0}, smoke))
        raise ProtocolStop("G0 failed: comparators do not reproduce S2; stop before any fused score (protocol §10)")

    # ---- phase 2: fused scorer, ablations, metrics, bootstrap inputs ----
    per_family, boot_in, determinism = {}, {h: {} for h in H}, None
    for c in ATTACKS:
        cname, tf = CLASS_ORDER[c], time.time()
        ref = cache[c]["ref"]
        knn65, _ = scorer_factory("KNN10-F65", D.Xtr[ref], D.ytr[ref], D.names)
        res = {}
        for h, d in H.items():
            e = cache[c][h]
            unknown, y = e["unknown"], d["y"]
            d65 = knn65(d["X"])
            auc, op = build_scores(e["proba"], e["d69"], d65, unknown, d["st"], d["folds"], e["cp"])
            if c == ATTACKS[0] and h == "val_select":   # G7 determinism: rebuild kNN, rescore, recompute FUSE-MIN
                knn69b, _ = scorer_factory("KNN10-F69", D.Xtr[ref], D.ytr[ref], D.names)
                d69b = knn69b(d["X"])
                auc_b, _ = build_scores(e["proba"], d69b, d65, unknown, d["st"], d["folds"], e["cp"])
                determinism = {"KNN10-F69": bool(np.array_equal(d69b, e["d69"])),
                               "FUSE-MIN": bool(np.array_equal(auc_b["FUSE-MIN"], auc["FUSE-MIN"]))}
                log(f"determinism check: {determinism}")
            tfree = {sid: threshold_free(auc[sid], unknown) for sid in SCORERS}
            e2 = _e2_metrics(op, unknown, y, e["pred"], cache[c]["known_classes"])
            res[h] = {"threshold_free": tfree, "e2": e2,
                      "s2_comparable_descriptive": _s2_comparable(auc, unknown, y, e["pred"], d["folds"],
                                                                  cache[c]["known_classes"], h)}
            boot_in[h][c] = {}
            for sid in SCORERS:
                wa = WeightedAUROC(auc[sid], unknown)
                parts = [(op[dn][sid][0], op[dn][sid][1]["thr"],
                          op[dn][sid][1]["eval"][unknown[op[dn][sid][1]["eval"]]]) for dn in DIRECTIONS]
                wr = WeightedRecall(parts, UNK_RATE)
                ones = np.ones(len(y), dtype=np.int64)   # implementation check: unit weights = point estimate
                if abs(wa(ones) - tfree[sid]["auroc"]) > 1e-9 or abs(wr(ones) - e2[sid]["pooled"]["unknown_recall"]) > 1e-12:
                    raise ProtocolStop(f"bootstrap point mismatch {cname}/{h}/{sid}: implementation defect")
                boot_in[h][c][sid] = (wa, wr)
        per_family[cname] = res
        cache[c] = None
        log(f"fold {cname}: " + ", ".join(f"{s} {res['val_select']['threshold_free'][s]['auroc']:.3f}/"
                                          f"{res['val_select']['e2'][s]['pooled']['unknown_recall']:.3f}"
                                          for s in SCORERS) + f" ({time.time() - tf:.0f}s)")
    D.Xtr = None

    # ---- bootstrap (§7.1) ----
    n_boot = 50 if smoke else BOOT_N
    tb = time.time()
    rng = np.random.default_rng(BOOT_SEED)
    res_auc = np.empty((n_boot, len(HALVES), len(ATTACKS), len(SCORERS)))
    res_rec = np.empty_like(res_auc)
    samplers = {h: Resampler(H[h]["strata"], len(H[h]["y"])) for h in HALVES}
    for r in range(n_boot):
        for hi, h in enumerate(HALVES):
            w = samplers[h].weights(rng)
            for ci, c in enumerate(ATTACKS):
                for si, sid in enumerate(SCORERS):
                    wa, wr = boot_in[h][c][sid]
                    res_auc[r, hi, ci, si] = wa(w)
                    res_rec[r, hi, ci, si] = wr(w)
        check_defined(res_auc[r], f"bootstrap replicate {r} AUROC")
        check_defined(res_rec[r], f"bootstrap replicate {r} recall")
        if (r + 1) % 100 == 0:
            log(f"bootstrap {r + 1}/{n_boot} ({time.time() - tb:.0f}s)")
    boot = _bootstrap_summary(res_auc, res_rec, n_boot)

    # ---- point estimates and openset gates ----
    gates = _openset_gates(per_family, boot)
    payload = {"status": "COMPLETE", "g0": g0, "g0_pass": g0_pass, "determinism": determinism,
               "settings": {"loco_params": params, "reference_per_class": REF_PER_CLASS, "unk_rate": UNK_RATE,
                            "sensitivity_rates": SENS_RATES, "bootstrap": {"n": n_boot, "seed": BOOT_SEED,
                                                                           "block_max": BLOCK_MAX,
                                                                           "min_blocks": MIN_BLOCKS}},
               "strata_sizes": {h: {f"{s['key'][0]}|{CLASS_ORDER[s['key'][1]]}": [int(len(s["rows"])), s["L"]]
                                    for s in H[h]["strata"]} for h in HALVES},
               "per_family": per_family, "bootstrap": boot, "gates": gates,
               "bootstrap_seconds": round(time.time() - tb, 1)}
    _write_section(out_path, "openset", _finish(ctx, payload, smoke))


def _bootstrap_summary(res_auc, res_rec, n_boot) -> dict:
    si = {s: i for i, s in enumerate(SCORERS)}
    fam = [CLASS_ORDER[c] for c in ATTACKS]
    m_auc, m_rec = res_auc.mean(2), res_rec.mean(2)   # equal family weights
    out = {"n_replicates": n_boot}
    for hi, h in enumerate(HALVES):
        o = {"primary": {}, "per_family": {}, "ablations": {}}
        for comp in COMPARATORS:
            da = m_auc[:, hi, si[PRIMARY]] - m_auc[:, hi, si[comp]]
            dr = m_rec[:, hi, si[PRIMARY]] - m_rec[:, hi, si[comp]]
            o["primary"][comp] = {"P1_mean_auroc_diff": {"ci_bonferroni_98.33": pct_interval(da, BONF_LEVEL),
                                                         "ci95": pct_interval(da, CI_LEVEL)},
                                  "P2_mean_recall_diff": {"ci_bonferroni_98.33": pct_interval(dr, BONF_LEVEL),
                                                          "ci95": pct_interval(dr, CI_LEVEL)}}
            for ci, f in enumerate(fam):
                o["per_family"].setdefault(f, {})[comp] = {
                    "auroc_diff_ci95": pct_interval(res_auc[:, hi, ci, si[PRIMARY]] - res_auc[:, hi, ci, si[comp]], CI_LEVEL),
                    "recall_diff_ci95": pct_interval(res_rec[:, hi, ci, si[PRIMARY]] - res_rec[:, hi, ci, si[comp]], CI_LEVEL)}
        o["scorer_means"] = {s: {"mean_auroc_ci95": pct_interval(m_auc[:, hi, si[s]], CI_LEVEL),
                                 "mean_recall_ci95": pct_interval(m_rec[:, hi, si[s]], CI_LEVEL)} for s in SCORERS}
        for ab in ABLATIONS:   # descriptive only; never tested, never promoted (§3.4, §7.2)
            o["ablations"][ab] = {
                "auroc_diff_vs_fuse_min_ci95": pct_interval(m_auc[:, hi, si[ab]] - m_auc[:, hi, si[PRIMARY]], CI_LEVEL),
                "recall_diff_vs_fuse_min_ci95": pct_interval(m_rec[:, hi, si[ab]] - m_rec[:, hi, si[PRIMARY]], CI_LEVEL)}
        out[h] = o
    return out


def _openset_gates(per_family: dict, boot: dict) -> dict:
    fam = [CLASS_ORDER[c] for c in ATTACKS]

    def mean_auc(h, s):
        return family_mean([per_family[f][h]["threshold_free"][s]["auroc"] for f in fam])

    def mean_rec(h, s):
        return family_mean([per_family[f][h]["e2"][s]["pooled"]["unknown_recall"] for f in fam])

    def mean_rec_dir(h, s, dn):
        return family_mean([per_family[f][h]["e2"][s]["per_direction"][dn]["unknown_recall"] for f in fam])

    point = {h: {s: {"mean_auroc": mean_auc(h, s), "mean_recall_pooled": mean_rec(h, s),
                     **{f"mean_recall_{dn}": mean_rec_dir(h, s, dn) for dn in DIRECTIONS}}
                 for s in SCORERS} for h in HALVES}
    p1, p2 = {}, {}
    for comp in COMPARATORS:
        b = boot["val_select"]["primary"][comp]
        p1[comp] = {"val_select_diff": point["val_select"][PRIMARY]["mean_auroc"] - point["val_select"][comp]["mean_auroc"],
                    "val_select_ci_bonferroni": b["P1_mean_auroc_diff"]["ci_bonferroni_98.33"],
                    "val_calibrate_diff": point["val_calibrate"][PRIMARY]["mean_auroc"] - point["val_calibrate"][comp]["mean_auroc"]}
        p1[comp]["pass"] = p1[comp]["val_select_ci_bonferroni"][0] > 0 and p1[comp]["val_calibrate_diff"] > 0
        p2[comp] = {"val_select_diff": point["val_select"][PRIMARY]["mean_recall_pooled"] - point["val_select"][comp]["mean_recall_pooled"],
                    "val_select_ci_bonferroni": b["P2_mean_recall_diff"]["ci_bonferroni_98.33"],
                    **{f"val_calibrate_diff_{dn}": point["val_calibrate"][PRIMARY][f"mean_recall_{dn}"]
                       - point["val_calibrate"][comp][f"mean_recall_{dn}"] for dn in DIRECTIONS}}
        p2[comp]["pass"] = (p2[comp]["val_select_ci_bonferroni"][0] > 0
                            and all(p2[comp][f"val_calibrate_diff_{dn}"] > 0 for dn in DIRECTIONS))
    g1 = {}
    for f in fam:
        for h in HALVES:
            tf = per_family[f][h]["threshold_free"]
            best = max(tf["MSP"]["auroc"], tf["KNN10-F69"]["auroc"])
            g1[f"{f}|{h}"] = {"fuse": tf[PRIMARY]["auroc"], "better_of_msp_knn": best,
                              "pass": tf[PRIMARY]["auroc"] >= best - G1_MARGIN}
    g2a = {}
    for h in HALVES:
        e2 = per_family["WebAttack"][h]["e2"]
        fz, ms = e2[PRIMARY]["pooled"]["unknown_recall"], e2["MSP"]["pooled"]["unknown_recall"]
        g2a[h] = {"fuse": fz, "msp": ms, "pass": fz >= ms - G2A_MARGIN}
    claims = {}
    for f in ("PortScan", "Bot"):
        pf = boot["val_select"]["per_family"][f]
        claims[f] = {m: {"ci95_vs": {comp: pf[comp][f"{m}_diff_ci95"] for comp in COMPARATORS},
                         "improvement_may_be_claimed": all(pf[comp][f"{m}_diff_ci95"][0] > 0 for comp in COMPARATORS)}
                     for m in ("auroc", "recall")}
    return {"point": point, "P1": {"by_comparator": p1, "pass": all(v["pass"] for v in p1.values())},
            "P2": {"by_comparator": p2, "pass": all(v["pass"] for v in p2.values())},
            "G1": {"by_family_half": g1, "pass": all(v["pass"] for v in g1.values())},
            "G2a": {"by_half": g2a, "pass": all(v["pass"] for v in g2a.values())},
            "G2b_G2c_claims_descriptive": claims}


# ============================================================ E3 held-out benign ==
def _rates(score_c, tau, ben, in_f) -> dict:
    h, o = score_c[ben & in_f], score_c[ben & ~in_f]
    return {"tau": tau, "heldout_file_benign_rows": int(len(h)), "heldout_file_benign_flagged": int(np.sum(h > tau)),
            "heldout_file_benign_flag_rate": float(np.mean(h > tau)) if len(h) else None,
            "other_files_benign_rows": int(len(o)),
            "other_files_benign_flag_rate": float(np.mean(o > tau)) if len(o) else None}


def cmd_benign(smoke: Path | None, g0_probe_path: Path | None) -> None:
    ctx = _begin()
    out_path = _out_path(smoke)
    _refuse_existing(out_path, "benign")
    D = Data(smoke=smoke is not None)
    files = sorted(D.rows_tr["source_file"].unique())
    ben = D.yc == 0
    a_s, b_s = D.fold_s

    # ---- phase 1: KNN10-F69 by the S2 probe rule, then the G0 probe gate ----
    knn = {}
    for f in files:
        keep_tr = (D.rows_tr["source_file"] != f).to_numpy()
        idx = np.flatnonzero(keep_tr)
        ref = idx[stratified_reference(D.ytr[keep_tr], REF_PER_CLASS, seed=0)]
        score, _ = scorer_factory("KNN10-F69", D.Xtr[ref], D.ytr[ref], D.names)
        s_other = (D.rows_s["source_file"] != f).to_numpy()
        d_other = score(D.Xs[s_other])           # exactly the S2 probe calls
        d_c = score(D.Xc)
        in_f = (D.rows_c["source_file"] == f).to_numpy()
        knn[f] = {"other_rows": np.flatnonzero(s_other), "d_other": d_other, "d_c": d_c, "in_f": in_f,
                  "raw": _rates(d_c, threshold_for_rate(d_other, UNK_RATE), ben, in_f)}
        log(f"phase 1 {f[:32]}: KNN10 held-out {knn[f]['raw']['heldout_file_benign_flag_rate']}")
    if g0_probe_path is None:      # smoke: reference = the S2 function itself, run in-process
        from ml.training.s2_experiments import unfamiliar_benign_probe
        ref_probe = unfamiliar_benign_probe(D, "KNN10-F69")
    else:
        ref_probe = json.loads(g0_probe_path.read_text(encoding="utf-8"))["probe"]
    g0p = {}
    for f in files:
        r, m = ref_probe["per_file"][f], knn[f]["raw"]
        diffs = [abs(m["tau"] - r["tau"]), abs(m["heldout_file_benign_flag_rate"] - r["heldout_file_benign_flag_rate"]),
                 abs(m["other_files_benign_flag_rate"] - r["other_files_benign_flag_rate"])]
        g0p[f] = {"max_abs_diff": max(diffs), "pass": max(diffs) <= PROBE_TOL}
    probe_pass = all(v["pass"] for v in g0p.values())
    log(f"G0 probe reproduction: {'PASS' if probe_pass else 'FAIL'}")
    if not probe_pass:
        _write_section(out_path, "benign", _finish(ctx, {"status": "STOPPED_AT_G0", "g0_probe": g0p}, smoke))
        raise ProtocolStop("G0 probe reproduction failed; stop before any fused score (protocol §10)")

    # ---- phase 2: classifier without F's Benign rows; MSP, CP, FUSE-MIN ----
    params = _loco_params(smoke)
    per_file = {}
    for f in files:
        tf = time.time()
        k = knn[f]
        drop = ((D.rows_tr["source_file"] == f).to_numpy()) & (D.ytr == 0)
        clf = HistGradientBoostingClassifier(**params).fit(D.Xtr[~drop], D.ytr[~drop])
        if list(clf.classes_) != list(range(K)):
            raise ProtocolStop(f"classifier without {f} Benign lacks a class")
        proba_s, proba_c = clf.predict_proba(D.Xs), clf.predict_proba(D.Xc)
        msp_s, msp_c = msp_score(proba_s), msp_score(proba_c)
        other = k["other_rows"]                          # sorted rows; d_other is in the same order
        res = {"KNN10-F69": {"raw_rule": k["raw"]},
               "MSP": {"raw_rule": _rates(msp_c, threshold_for_rate(msp_s[other], UNK_RATE), ben, k["in_f"])},
               "FUSE-MIN": {}, "CP": {}}
        for dname, sets in e3_direction_sets(other, a_s, b_s).items():
            thr, ref = sets["thr"], sets["ref"]
            d_thr = k["d_other"][np.searchsorted(other, thr)]
            d_ref = k["d_other"][np.searchsorted(other, ref)]
            fz_thr = score_from_pvalue(merge_min(marginal_pvalue(msp_s[thr], msp_s[ref]), marginal_pvalue(d_thr, d_ref)))
            fz_c = score_from_pvalue(merge_min(marginal_pvalue(msp_c, msp_s[ref]), marginal_pvalue(k["d_c"], d_ref)))
            res["FUSE-MIN"][dname] = _rates(fz_c, threshold_for_rate(fz_thr, UNK_RATE), ben, k["in_f"])
            cp_thr = conformal_pvalue_score(proba_s[thr], proba_s[ref])
            cp_c = conformal_pvalue_score(proba_c, proba_s[ref])
            res["CP"][dname] = _rates(cp_c, threshold_for_rate(cp_thr, UNK_RATE), ben, k["in_f"])
            res["FUSE-MIN"][dname].update({"threshold_rows": int(len(thr)), "calibration_rows": int(len(ref))})
        for sid in ("FUSE-MIN", "CP"):
            hv = [res[sid][dn]["heldout_file_benign_flag_rate"] for dn in ("dir1", "dir2")]
            res[sid]["mean_of_directions_descriptive"] = float(np.mean(hv)) if None not in hv else None
        per_file[f] = res
        log(f"phase 2 {f[:32]}: FUSE dir1 {res['FUSE-MIN']['dir1']['heldout_file_benign_flag_rate']}, "
            f"dir2 {res['FUSE-MIN']['dir2']['heldout_file_benign_flag_rate']} ({time.time() - tf:.0f}s)")
    rates16 = [per_file[f]["FUSE-MIN"][dn]["heldout_file_benign_flag_rate"] for f in files for dn in ("dir1", "dir2")]
    defined = None not in rates16
    g3 = {"file_direction_rates": 16 if len(files) == 8 else len(rates16), "all_defined": defined,
          "max_rate": max(r for r in rates16 if r is not None) if any(r is not None for r in rates16) else None,
          "line": G3_LINE}
    g3["pass"] = bool(defined and len(files) == 8 and g3["max_rate"] <= G3_LINE)
    payload = {"status": "COMPLETE", "g0_probe": g0p, "g0_probe_pass": probe_pass, "files": files,
               "per_file": per_file, "G3": g3,
               "disclosure": "Held-out benign traffic evaluation: F's attack rows stay in classifier training; "
                             "the kNN reference drops all of F's rows (protocol E3)."}
    _write_section(out_path, "benign", _finish(ctx, payload, smoke))


# ============================================================ E4 deployment form ==
def _workload(tiers, y, files) -> dict:
    from ml.decision.policy import UNCERTAIN, UNKNOWN
    q = (tiers == UNKNOWN) | (tiers == UNCERTAIN)
    per_file = {}
    for f in np.unique(files):
        m = files == f
        per_file[str(f)] = {"flows": int(m.sum()), "queue": int(q[m].sum()),
                            "queue_per_10k": float(q[m].mean() * 1e4)}
    return {"flows": int(len(tiers)), "queue": int(q.sum()), "queue_per_10k_flows": float(q.mean() * 1e4),
            "queue_attack_share": float(np.mean(y[q] != 0)) if q.any() else None, "per_file": per_file}


def cmd_deploy(smoke: Path | None) -> None:
    from ml.decision.policy import INVALID, assign_tiers, fit_thresholds
    from ml.training.s2_stages import _out_of_scope_rows, tier_summary, tier_table
    from ml.uncertainty import ConformalSets, TemperatureScaler
    ctx = _begin()
    out_path = _out_path(smoke)
    _refuse_existing(out_path, "deploy")
    unc = json.loads((METADATA_DIR / "s2_uncertainty.json").read_text(encoding="utf-8"))
    variant = unc["selection_val_select"]["conformal_variant"]
    mondrian, alpha = variant.startswith("mondrian"), float(variant.split("@")[1])
    D = Data(smoke=smoke is not None)
    model = D.pred.model
    raw_c, p0_c = model.decision_function(D.Xc), model.predict_proba(D.Xc)
    pred_c = p0_c.argmax(1)
    msp_c = msp_score(p0_c)
    ref = stratified_reference(D.ytr, REF_PER_CLASS, seed=0)
    knn, fitted = scorer_factory("KNN10-F69", D.Xtr[ref], D.ytr[ref], D.names)
    dist_c = knn(D.Xc)
    a, b = D.fold_c
    n = len(D.yc)
    ood = {"FUSE-MIN": np.empty(n), "CP": np.empty(n)}
    for ev, cal in ((a, b), (b, a)):         # S2 bundle bookkeeping (protocol E4 / §3.5 table)
        ood["FUSE-MIN"][ev] = score_from_pvalue(merge_min(marginal_pvalue(msp_c[ev], msp_c[cal]),
                                                          marginal_pvalue(dist_c[ev], dist_c[cal])))
        ood["CP"][ev] = conformal_pvalue_score(p0_c[ev], p0_c[cal])
    port_tr_benign = set(np.unique(D.port_tr[D.ytr == 0]).tolist())
    unseen_c = ~np.isin(D.port_c, list(port_tr_benign))
    files_c = D.rows_c["source_file"].to_numpy()
    Xo, labels_o, valid_o = _out_of_scope_rows(D.pred)
    Xo_m = D.pred.preprocessor.transform(Xo[valid_o])
    raw_o, p0_o = model.decision_function(Xo_m), model.predict_proba(Xo_m)
    dist_o = knn(Xo_m)
    directions, s2_check = {}, {}
    for name, fit, ev in (("A_to_B", a, b), ("B_to_A", b, a)):
        ts = TemperatureScaler().fit(raw_c[fit], D.yc[fit])
        p1_fit, p1_ev, p1_o = ts.proba(raw_c[fit]), ts.proba(raw_c[ev]), ts.proba(raw_o)
        conf = ConformalSets(alpha, mondrian, K).fit(p1_fit, D.yc[fit])
        sets_fit, sets_ev, sets_o = conf.sets(p1_fit), conf.sets(p1_ev), conf.sets(p1_o)
        A_fit, A_ev, A_o = 1 - p1_fit[:, 0], 1 - p1_ev[:, 0], 1 - p1_o[:, 0]
        bf = D.yc[fit] == 0
        y_ev = D.yc[ev]
        oos_ood = {"FUSE-MIN": score_from_pvalue(merge_min(marginal_pvalue(msp_score(p0_o), msp_c[fit]),
                                                           marginal_pvalue(dist_o, dist_c[fit]))),
                   "CP": conformal_pvalue_score(p0_o, p0_c[fit])}
        dres = {"temperature": ts.T, "conformal": variant}
        for sid, o in ood.items():
            th = fit_thresholds(o[fit], o[fit][bf], sets_fit[bf], A_fit[bf], rule="A1")
            tiers = assign_tiers(o[ev], sets_ev, A_ev, th)
            summ = tier_summary(tiers, y_ev, pred_c[ev])
            ben_ev = y_ev == 0
            fl = o[ev] > th.tau_unk
            u = unseen_c[ev]
            tiers_o = np.full(len(Xo), INVALID, dtype=object)
            tiers_o[valid_o] = assign_tiers(oos_ood[sid], sets_o, A_o, th)
            oos = {}
            for lab in sorted(set(labels_o)):
                m = labels_o == lab
                oos[str(lab)] = {"rows": int(m.sum()), **{t: int(np.sum(tiers_o[m] == t))
                                                          for t in ("invalid", "unknown", "uncertain", "benign", "known_attack")}}
            dres[sid] = {"thresholds": th.to_dict(), "tier_summary": summ,
                         "tiers_by_class": tier_table(tiers, y_ev),
                         "workload": _workload(tiers, y_ev, files_c[ev]),
                         "unseen_port_probe": {"benign_unseen_rows": int(np.sum(ben_ev & u)),
                                               "unknown_rate_unseen_ports": float(np.mean(fl[ben_ev & u])) if np.any(ben_ev & u) else None,
                                               "unknown_rate_seen_ports": float(np.mean(fl[ben_ev & ~u]))},
                         "out_of_scope_rows": oos,
                         "D12": {"known_unknown_rate": summ["known_unknown_rate"],
                                 "benign_known_attack_rate": summ["benign_known_attack_rate"],
                                 "pass": summ["known_unknown_rate"] <= G4_UNK and summ["benign_known_attack_rate"] <= G4_ATK}}
        if not smoke:   # consistency: CP recomputed here should equal the S2 uncertainty run exactly
            ref_s = unc["val_calibrate_crossfit"][name]["tier_summary"]
            s2_check[name] = {k: bool(np.isclose(dres["CP"]["tier_summary"][k], v, rtol=0, atol=1e-12))
                              for k, v in ref_s.items()}
        directions[name] = dres
    g4 = {dn: directions[dn]["FUSE-MIN"]["D12"] for dn in DIRECTIONS}
    s2_bundle = json.loads((METADATA_DIR / "s2_bundle.json").read_text(encoding="utf-8"))
    payload = {"status": "COMPLETE", "conformal_variant": variant, "directions": directions,
               "cp_matches_s2_uncertainty": s2_check or "not checked in smoke (different subsample)",
               "s2_bundle_out_of_scope_rows_reference": s2_bundle["out_of_scope_rows"],
               "G4": {"by_direction": g4, "pass": all(v["pass"] for v in g4.values())},
               "knn_reference_rows": int(len(ref))}
    _write_section(out_path, "deploy", _finish(ctx, payload, smoke))


# ============================================================ E5 overhead / compatibility ==
DRIFT_BAND = (0.8, 1.25)        # reporting only: first-100 vs last-100 median within a timing block
MIN_IDLE_SHARE = 0.8            # reporting only: CPU idle share before timing
N_WARMUP = 20                   # E5 (frozen count)
TIMING_CONFIGS = ("s69", "cp_pipeline", "fuse_pipeline")
BATCH_ORDER = ("cp_pipeline", "fuse_pipeline", "s69")       # Amendment 1 §2.3
PREFLIGHT_MIN_AVAILABLE_GB = 4.0                             # Amendment 1 §2.2


def rotation_order(i: int, configs: tuple[str, ...] = TIMING_CONFIGS) -> tuple[str, ...]:
    """Amendment 1 §2.1: flow i -> configs rotated by i mod 3 (S69,CP,FUSE / CP,FUSE,S69 / FUSE,S69,CP)."""
    r = i % len(configs)
    return configs[r:] + configs[:r]


def interleaved_timing(calls: dict, n_warmup: int, n_measured: int, clock=time.perf_counter) -> dict[str, list[float]]:
    """Amendment 1 §2.1. ``calls[name](i)`` runs configuration ``name`` on flow ``i``.

    Warm-up: flows 0..n_warmup-1 in the same rotating order, never timed. Measured: flows 0..n_measured-1,
    each configuration called once per flow in the rotating order; returns milliseconds per configuration."""
    for i in range(n_warmup):
        for name in rotation_order(i, tuple(calls)):
            calls[name](i)
    out = {name: [] for name in calls}
    for i in range(n_measured):
        for name in rotation_order(i, tuple(calls)):
            s = clock()
            calls[name](i)
            out[name].append((clock() - s) * 1000)
    return out


def available_memory_gb() -> float | None:
    """Available physical memory (Windows); None if it cannot be read."""
    try:
        import ctypes
        import ctypes.wintypes as wt

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD)] + [
                (n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "aev")]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(m)):
            return None
        return m.ap / 2 ** 30
    except Exception:  # noqa: BLE001
        return None


def preflight_ok(available_gb: float | None, required_gb: float = PREFLIGHT_MIN_AVAILABLE_GB) -> bool:
    """Amendment 1 §2.2: an unreadable value cannot confirm headroom, so it fails."""
    return available_gb is not None and available_gb >= required_gb


def timing_stats(samples_ms: list[float]) -> dict:
    """Median (the protocol statistic) plus descriptive dispersion and within-block drift."""
    a = np.asarray(samples_ms, dtype=np.float64)
    med = float(np.median(a))
    k = min(100, len(a) // 2) or 1
    drift = float(np.median(a[-k:]) / np.median(a[:k]))
    return {"median_ms": med, "p10_ms": float(np.percentile(a, 10)), "p90_ms": float(np.percentile(a, 90)),
            "max_ms": float(a.max()), "outliers_over_3x_median": int(np.sum(a > 3 * med)),
            "drift_last_over_first": drift, "drift_anomaly": not (DRIFT_BAND[0] <= drift <= DRIFT_BAND[1])}


def machine_conditions(idle_window_s: float = 2.0) -> dict:
    """Machine state for the timing record (reporting only; never changes a measurement)."""
    import platform

    import scipy
    import sklearn
    out = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": platform.python_version(),
           "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
           "os": platform.platform(), "processor": platform.processor(), "logical_cores": os.cpu_count()}
    try:
        from threadpoolctl import threadpool_info
        out["thread_pools"] = [{"api": i.get("internal_api"), "threads": i.get("num_threads")} for i in threadpool_info()]
    except Exception:  # noqa: BLE001
        out["thread_pools"] = None
    try:
        import ctypes
        import ctypes.wintypes as wt

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD)] + [
                (n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "aev")]

        class PS(ctypes.Structure):
            _fields_ = [("AC", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte), ("BatteryPct", ctypes.c_ubyte),
                        ("Saver", ctypes.c_ubyte), ("a", wt.DWORD), ("b", wt.DWORD)]
        k = ctypes.WinDLL("kernel32")
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        k.GlobalMemoryStatusEx(ctypes.byref(m))
        p = PS()
        k.GetSystemPowerStatus(ctypes.byref(p))

        def times():
            i, ke, u = wt.FILETIME(), wt.FILETIME(), wt.FILETIME()
            k.GetSystemTimes(ctypes.byref(i), ctypes.byref(ke), ctypes.byref(u))
            return [(x.dwHighDateTime << 32) | x.dwLowDateTime for x in (i, ke, u)]
        t0 = times()
        time.sleep(idle_window_s)
        t1 = times()
        busy_total = (t1[1] - t0[1]) + (t1[2] - t0[2])     # kernel time includes idle time
        idle = (t1[0] - t0[0]) / busy_total if busy_total else None
        out.update({"ram_total_gb": m.tp / 2 ** 30, "ram_available_gb": m.ap / 2 ** 30,
                    "memory_load_pct": m.dwMemoryLoad,
                    "on_ac_power": {0: False, 1: True}.get(p.AC), "battery_saver_on": bool(p.Saver),
                    "cpu_idle_share_before_timing": idle})
    except Exception:  # noqa: BLE001
        out.update({"ram_total_gb": None, "on_ac_power": None, "cpu_idle_share_before_timing": None})
    return out


def make_fused_pipeline(predictor, bundle_dir: Path, model_dir: Path, fused: FusedOpenSetScorer,
                        temperature, conformal, thresholds):
    """In-memory decision pipeline: the S2 bundle's machinery with FUSE-MIN as the ``unknown`` score.
    Nothing is saved; the S2 bundle is only read (hash-checked by ``load_bundle``)."""
    from ml.decision.pipeline import DecisionPipeline
    dp = DecisionPipeline(predictor, bundle_dir, model_dir)
    dp._score = lambda X, proba, raw: fused.score(X, proba)   # noqa: SLF001 - in-memory composition only
    dp.temperature, dp.isotonic, dp.conformal, dp.thresholds = temperature, None, conformal, thresholds
    dp.bundle_version = "s2f-fuse-min-in-memory-not-saved"
    return dp


def cmd_overhead(smoke: Path | None) -> None:
    from ml.data_access import load_partition
    from ml.decision.bundle import BUNDLES_SUBDIR
    from ml.decision.pipeline import DecisionPipeline
    from ml.decision.policy import INVALID, OUTCOMES, TierThresholds
    from ml.uncertainty import ConformalSets, TemperatureScaler
    ctx = _begin()
    path = _overhead_path(smoke)
    _refuse_existing(path, None)
    dep = _load(_out_path(smoke)).get("deploy")
    if not dep:
        raise SystemExit("run the deploy stage first")
    variant = dep["conformal_variant"]
    mondrian, alpha = variant.startswith("mondrian"), float(variant.split("@")[1])
    D = Data(smoke=smoke is not None)
    pred = D.pred
    if pred.model_version != S69:
        raise ProtocolStop("active model is not S69")
    model = pred.model
    a = D.fold_c[0]
    raw_a, p0_a = model.decision_function(D.Xc[a]), model.predict_proba(D.Xc[a])
    ref = stratified_reference(D.ytr, REF_PER_CLASS, seed=0)
    _, fitted = scorer_factory("KNN10-F69", D.Xtr[ref], D.ytr[ref], D.names)
    fs, knn = fitted["feature_space"], fitted["scorer"]
    dist_a = knn.score(fs.transform(D.Xc[a]))
    fused = FusedOpenSetScorer(fs, knn, msp_score(p0_a), dist_a)
    d_ab = dep["directions"]["A_to_B"]
    ts = TemperatureScaler(d_ab["temperature"])
    conformal = ConformalSets(alpha, mondrian, K).fit(ts.proba(raw_a), D.yc[a])
    th = TierThresholds(**d_ab["FUSE-MIN"]["thresholds"])
    conf_ref, dist_ref = msp_score(p0_a), dist_a
    del D
    bundle_info = json.loads((METADATA_DIR / "s2_bundle.json").read_text(encoding="utf-8"))
    bdir = MODELS_DIR / BUNDLES_SUBDIR / bundle_info["bundle_version"]
    mdir = MODELS_DIR / pred.model_version
    dp_cp = DecisionPipeline(pred, bdir, mdir)
    dp_f = make_fused_pipeline(pred, bdir, mdir, fused, ts, conformal, th)
    n_batch, n_single = (1000, 50) if smoke else (10_000, 500)
    Xraw, _ = load_partition("val_select")
    flows = [list(map(float, x)) for x in Xraw[:n_batch]]
    Xm = pred.preprocessor.transform(Xraw[:2000])
    del Xraw

    # ---- G6 compatibility ----
    r = dp_f.decide_model_input(Xm)
    proba = model.predict_proba(Xm)
    ref_ood = score_from_pvalue(merge_min(marginal_pvalue(msp_score(proba), conf_ref),
                                          marginal_pvalue(knn.score(fs.transform(Xm)), dist_ref)))
    inv = dp_f.decide([flows[0], [1.0, 2.0], [float("nan")] * 3 + ["x"]])
    passthrough = all(dp_f.decide([flows[i]])[0]["class_scores"] == pred.predict(flows[i])["scores"]
                      and dp_f.decide([flows[i]])[0]["known_class"] == pred.predict(flows[i])["predicted_class"]
                      for i in range(20))
    compat = {"s69_probabilities_bit_identical": bool(np.array_equal(r["class_scores"], proba)),
              "s69_argmax_identical": bool(np.array_equal(r["known_class"], proba.argmax(1))),
              "fused_scores_equal_reference_functions": bool(np.array_equal(r["ood"], ref_ood)),
              "outcomes_within_five": bool(set(np.unique(r["decision"]).tolist()) <= set(OUTCOMES) - {INVALID}),
              "invalid_flows_never_scored": [o["decision"] for o in inv][1:] == [INVALID, INVALID]
              and inv[0]["decision"] != INVALID and "ood_score" not in inv[1],
              "single_flow_passthrough_matches_predictor": bool(passthrough),
              "s69_preprocessor_reused": dp_f.predictor.preprocessor is pred.preprocessor}

    # ---- memory (protocol E5: size of the kNN reference and the calibration arrays) ----
    from ml.decision.bundle import load_bundle
    from ml.openset import ConformalPValueScorer
    _, cp_arrays, _ = load_bundle(bdir, mdir)
    cp_scorer_mb = sum(v.nbytes for v in ConformalPValueScorer(cp_arrays["cp_cal_proba"])._ref.values()) / 2 ** 20  # noqa: SLF001
    del cp_arrays
    fuse_mb = fused.nbytes / 2 ** 20

    # ---- single-flow timing (Amendment 1 §2.1: interleaved, rotating order, warm-up included) ----
    cond_before = machine_conditions()
    calls = {"s69": lambda i: pred.predict(flows[i]), "cp_pipeline": lambda i: dp_cp.decide([flows[i]]),
             "fuse_pipeline": lambda i: dp_f.decide([flows[i]])}
    samples = interleaved_timing(calls, N_WARMUP, n_single)
    single = {k: timing_stats(v) for k, v in samples.items()}
    out = {"n_warmup": N_WARMUP, "n_single": n_single, "n_batch": n_batch, "single_flow": single,
           "s69_single_ms": single["s69"]["median_ms"], "cp_pipeline_single_ms": single["cp_pipeline"]["median_ms"],
           "fuse_pipeline_single_ms": single["fuse_pipeline"]["median_ms"],
           "single_fuse_over_cp": single["fuse_pipeline"]["median_ms"] / single["cp_pipeline"]["median_ms"]}
    out["memory"] = {"fuse_scorer_arrays_mb": fuse_mb, "cp_scorer_arrays_mb": cp_scorer_mb,
                     "net_added_vs_cp_pipeline_mb": fuse_mb - cp_scorer_mb,
                     "gate_definition": "protocol E5: size of the kNN reference and the calibration arrays "
                                        "(fuse_scorer_arrays_mb; conservative, CP arrays not subtracted)"}
    out["fuse_added_memory_mb"] = fuse_mb
    anomalies = [f"single-flow drift in {k}: last/first median = {v['drift_last_over_first']:.2f}"
                 for k, v in single.items() if v["drift_anomaly"]]
    idle = cond_before.get("cpu_idle_share_before_timing")
    if idle is not None and idle < MIN_IDLE_SHARE:
        anomalies.append(f"CPU idle share before timing {idle:.2f} < {MIN_IDLE_SHARE}")
    if cond_before.get("on_ac_power") is False:
        anomalies.append("on battery power")
    method = {"single_flow": f"{N_WARMUP} warm-up calls then {n_single} measured calls per configuration, interleaved "
                             "per flow in the rotating order of Amendment 1 §2.1 (warm-up untimed); median",
              "batch": f"memory preflight (>= {PREFLIGHT_MIN_AVAILABLE_GB} GB available), then one timed run per "
                       f"configuration on the same {n_batch} flows in the order CP -> FUSE-MIN -> S69",
              "transient_memory": "one separate untimed FUSE-MIN batch under tracemalloc, after all timing",
              "excluded": "process start, model/bundle loading, dataset loading, kNN fitting, warm-up calls"}
    base = {"compatibility": compat, "G6_compatibility_pass": all(v is True for v in compat.values()),
            "fused_scorer_source": "E4 direction A_to_B (fit fold A), in memory", "measurement_method": method,
            "amendment_1": "docs/S2F_PROTOCOL_AMENDMENT_1.md",
            "s2_overhead_reference": "data/metadata/s2_overhead.json (CP 25.9 ms, 4.71 s; sequential method)"}

    # ---- batch preflight (Amendment 1 §2.2) ----
    avail = available_memory_gb()
    out["preflight"] = {"available_memory_gb": avail, "required_gb": PREFLIGHT_MIN_AVAILABLE_GB,
                        "ok": preflight_ok(avail)}
    log(f"batch preflight: available {avail} GB, required {PREFLIGHT_MIN_AVAILABLE_GB} GB")
    if not out["preflight"]["ok"]:
        g5 = {"evaluated": False, "single_pass": None, "batch_pass": None,
              "memory_pass": out["fuse_added_memory_mb"] <= G5_MEM_MB, "pass": False}
        payload = {"status": "INCOMPLETE", "reason": "insufficient memory headroom for the batch (Amendment 1 §2.2)",
                   "timing": out, "G5": g5, **base, "machine_conditions": {"before": cond_before},
                   "timing_anomalies": anomalies}
        payload = _finish(ctx, payload, smoke)
        path.write_text(json.dumps(payload, indent=1, default=_jd), encoding="utf-8")
        raise ProtocolStop(f"E5 INCOMPLETE: {avail} GB available < {PREFLIGHT_MIN_AVAILABLE_GB} GB; no batch timed")

    # ---- batch timing (Amendment 1 §2.3: CP -> FUSE-MIN -> S69, one run each) ----
    batch_fns = {"cp_pipeline": lambda: dp_cp.decide(flows), "fuse_pipeline": lambda: dp_f.decide(flows),
                 "s69": lambda: pred.predict_batch(flows)}
    for name in BATCH_ORDER:
        s = time.perf_counter()
        batch_fns[name]()
        out[f"{name}_batch_s"] = time.perf_counter() - s
    out["ratios"] = {"single_fuse_over_cp": out["single_fuse_over_cp"],
                     "batch_fuse_over_cp": out["fuse_pipeline_batch_s"] / out["cp_pipeline_batch_s"]}

    # ---- transient memory: one separate untimed run (Amendment 1 §2.4, descriptive) ----
    import tracemalloc
    tracemalloc.start()
    tracemalloc.reset_peak()
    dp_f.decide(flows)
    out["memory"]["fuse_batch_transient_peak_mb_descriptive"] = tracemalloc.get_traced_memory()[1] / 2 ** 20
    tracemalloc.stop()
    cond_after = machine_conditions(idle_window_s=0.5)

    g5 = {"evaluated": True, "single_pass": out["ratios"]["single_fuse_over_cp"] <= G5_RATIO,
          "batch_pass": out["ratios"]["batch_fuse_over_cp"] <= G5_RATIO,
          "memory_pass": out["fuse_added_memory_mb"] <= G5_MEM_MB}
    g5["pass"] = g5["single_pass"] and g5["batch_pass"] and g5["memory_pass"]
    payload = {"status": "COMPLETE", "timing": out, "G5": g5, **base,
               "machine_conditions": {"before": cond_before, "after": cond_after}, "timing_anomalies": anomalies}
    payload = _finish(ctx, payload, smoke)
    path.write_text(json.dumps(payload, indent=1, default=_jd), encoding="utf-8")
    log(f"written {path}")


# ============================================================ verdict ==
def cmd_verdict(smoke: Path | None) -> None:
    check_protocol()
    check_protocol(AMENDMENT_DOC, AMENDMENT_SHA256)
    out_path = _out_path(smoke)
    _refuse_existing(out_path, "verdict")
    r = _load(out_path)
    ov = _load(_overhead_path(smoke))
    missing = [s for s in ("openset", "benign", "deploy") if s not in r] + ([] if ov else ["overhead"])
    if missing:
        raise SystemExit(f"missing stages: {missing}")
    o, b, d = r["openset"], r["benign"], r["deploy"]
    stages = [o, b, d, ov]
    hashes = [s["models_sha256"] for s in stages]
    g = {"G0": bool(o["g0_pass"] and b["g0_probe_pass"]),
         "P1": bool(o["gates"]["P1"]["pass"]), "P2": bool(o["gates"]["P2"]["pass"]),
         "G1": bool(o["gates"]["G1"]["pass"]), "G2a": bool(o["gates"]["G2a"]["pass"]),
         "G3": bool(b["G3"]["pass"]), "G4": bool(d["G4"]["pass"]), "G5": bool(ov["G5"]["pass"]),
         "G6": bool(ov["G6_compatibility_pass"] and all(s["models_unchanged"] for s in stages)
                    and all(h == hashes[0] for h in hashes)),
         "G7": bool(o["determinism"] and all(o["determinism"].values())
                    and all("test" not in s["partitions_read"] for s in stages)
                    and all(s["protocol_sha256_matches_frozen"] for s in stages))}
    payload = {"criteria": g, "verdict": overall_verdict(g), "G5_evaluated": ov["G5"].get("evaluated"),
               "overhead_status": ov.get("status"),
               "G2b_G2c_claims_descriptive": o["gates"]["G2b_G2c_claims_descriptive"],
               "note": "Whatever the verdict, nothing is activated (protocol §8, §13)."}
    _write_section(out_path, "verdict", payload)
    log(f"VERDICT: {payload['verdict']} {g}")


# ================================================================== main ==
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["openset", "benign", "deploy", "overhead", "verdict"])
    ap.add_argument("--smoke", type=Path, default=None)
    ap.add_argument("--g0-openset", type=Path, default=METADATA_DIR / "s2_openset.json")
    ap.add_argument("--g0-probe", type=Path, default=METADATA_DIR / "s2_supplementary_probe.json")
    a = ap.parse_args()
    if a.smoke:
        a.smoke.mkdir(parents=True, exist_ok=True)
    active_before = sha256_file(MODELS_DIR / "active.json")
    if a.command == "openset":
        cmd_openset(a.smoke, a.g0_openset)
    elif a.command == "benign":
        cmd_benign(a.smoke, None if a.smoke else a.g0_probe)
    elif a.command == "deploy":
        cmd_deploy(a.smoke)
    elif a.command == "overhead":
        cmd_overhead(a.smoke)
    else:
        cmd_verdict(a.smoke)
    assert sha256_file(MODELS_DIR / "active.json") == active_before, "active.json changed"


if __name__ == "__main__":
    main()
