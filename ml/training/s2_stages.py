"""S2 stages after the open-set study: E3 (uncertainty + tier policy), bundle, E4 (drift).

Run through ``python -m ml.training.s2_experiments <uncertainty|bundle|drift> [--smoke DIR]``.
Protocol: docs/S2_PROTOCOL.md §3-§6. The test partition is never read.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml.artifacts import sha256_file
from ml.config import CLASS_ORDER, METADATA_DIR, MODELS_DIR, PROCESSED_DIR
from ml.data_access import DEFAULT_DATASET, partition_access_record
from ml.decision.bundle import BUNDLES_SUBDIR, save_bundle
from ml.decision.pipeline import DecisionPipeline
from ml.decision.policy import BENIGN, KNOWN_ATTACK, OUTCOMES, UNCERTAIN, UNKNOWN, assign_tiers, fit_thresholds
from ml.drift import FeatureReference, PowerMartingale, benjamini_hochberg, prediction_mix_pvalue, unknown_rate_pvalue
from ml.inference.predictor import InvalidFeatureVectorError
from ml.openset import conformal_pvalue_score, stratified_reference
from ml.training.s2_experiments import (PROTOCOL_DOC, REF_PER_CLASS, S69, Data, _ascii, log, scorer_factory)
from ml.uncertainty import (ConformalSets, TemperatureScaler, TopLabelIsotonic, brier, classwise_ece,
                            confidence_profile, coverage_report, nll_from_proba, risk_coverage_auc, top_label_ece)

AMENDMENT_DOC = PROTOCOL_DOC.with_name("S2_PROTOCOL_AMENDMENT_1.md")

K = len(CLASS_ORDER)
ECE_TIE = 0.0005
ALPHAS = (0.05, 0.01)
VARIANTS = [(m, a) for m in (False, True) for a in ALPHAS]  # (mondrian, alpha)
WINDOW = 250
DRIFT_REF_ROWS = 20_000
INJ_START, INJ_ATK_SHARE, LAT_FACTOR = 75, 0.05, 1.5
PSI_FIXED = 0.25
KS_Q, P_NOMINAL = 0.01, 0.01
MART_EPS, MART_THR = 0.92, 100.0


def _out_dir(smoke: Path | None) -> Path:
    return smoke if smoke else METADATA_DIR


def _variant_name(mondrian: bool, alpha: float) -> str:
    return f"{'mondrian' if mondrian else 'marginal'}@{alpha}"


# =================================================== pure, tested logic ==
def choose_calibrator(mean_ece: dict[str, float]) -> str:
    """Protocol §3.1: lowest mean ECE; if C2 wins but C1 is within 0.0005 of it, take C1."""
    best = min(mean_ece, key=mean_ece.get)
    if best == "C2" and mean_ece["C1"] <= mean_ece["C2"] + ECE_TIE:
        return "C1"
    return best


def choose_conformal(cov: dict[str, dict]) -> tuple[str, str]:
    """Protocol §3.5 at alpha=0.01: eligible = within 1 pp of 0.99; pick higher singleton share; else marginal."""
    at01 = {k: v for k, v in cov.items() if k.endswith("@0.01")}
    eligible = {k: v for k, v in at01.items() if abs(v["coverage"] - 0.99) <= 0.01}
    if not eligible:
        return "marginal@0.01", "no variant within 1 pp of 99% at alpha=0.01; fallback marginal@0.01"
    best = max(eligible, key=lambda k: (eligible[k]["singleton_share"], -abs(eligible[k]["coverage"] - 0.99)))
    closest = min(eligible, key=lambda k: abs(eligible[k]["coverage"] - 0.99))
    return best, (f"eligible {sorted(eligible)}; higher singleton share -> {best}; "
                  f"(the 'closest coverage' reading would give {closest})")


def tier_table(tiers: np.ndarray, y: np.ndarray) -> dict:
    out = {}
    for k, name in enumerate(CLASS_ORDER):
        m = y == k
        out[name] = {"rows": int(m.sum()), **{t: int(np.sum(tiers[m] == t)) for t in OUTCOMES if t != "invalid"}}
    return out


def tier_summary(tiers: np.ndarray, y: np.ndarray, s69_pred: np.ndarray) -> dict:
    ben, att = y == 0, y != 0
    return {
        "benign_rows": int(ben.sum()), "attack_rows": int(att.sum()),
        "benign_known_attack_rate": float(np.mean(tiers[ben] == KNOWN_ATTACK)),
        "benign_unknown_rate": float(np.mean(tiers[ben] == UNKNOWN)),
        "benign_uncertain_rate": float(np.mean(tiers[ben] == UNCERTAIN)),
        "known_unknown_rate": float(np.mean(tiers == UNKNOWN)),
        "attack_known_attack_rate": float(np.mean(tiers[att] == KNOWN_ATTACK)),
        "attack_surfaced_rate": float(np.mean(tiers[att] != BENIGN)),
        "attack_silent_benign": int(np.sum(tiers[att] == BENIGN)),
        "s69_attack_recall": float(np.mean(s69_pred[att] != 0)),
        "s69_attack_silent_benign": int(np.sum(s69_pred[att] == 0)),
        "s69_benign_fpr": float(np.mean(s69_pred[ben] != 0)),
    }


# ================================================================ helpers ==
def _winner(smoke: Path | None) -> str:
    p = (smoke / "s2_openset_smoke.json") if smoke else METADATA_DIR / "s2_openset.json"
    return json.loads(p.read_text(encoding="utf-8"))["selection"]["winner"]


def _deployed_ood(D: Data, sid: str, proba_s, proba_c):
    """Deployed scorer fitted on the full training reference. Returns (ood_s, ood_c, fitted, ref_idx).

    CP is cross-fitted inside each half (the calibration flows of a fold are the other fold)."""
    if sid == "CP":
        def cf(p, folds):
            a, b = folds
            o = np.empty(len(p))
            o[a] = conformal_pvalue_score(p[a], p[b])
            o[b] = conformal_pvalue_score(p[b], p[a])
            return o
        return cf(proba_s, D.fold_s), cf(proba_c, D.fold_c), None, np.array([], dtype=np.int64)
    ref = stratified_reference(D.ytr, REF_PER_CLASS, seed=0)
    score, fitted = scorer_factory(sid, D.Xtr[ref], D.ytr[ref], D.names)
    fitted["score"] = score
    return score(D.Xs), score(D.Xc), fitted, ref


def _out_of_scope_rows(pred):
    """The 47 excluded Infiltration/Heartbleed rows (not a partition; never used for fitting)."""
    import pandas as pd
    d = PROCESSED_DIR / DEFAULT_DATASET
    with np.load(d / "excluded_labels.npz", allow_pickle=False) as z:
        X = z["X"]
    labels = pd.read_csv(d / "excluded_labels.csv", usecols=["raw_label"])["raw_label"].to_numpy()
    valid = np.ones(len(X), bool)
    for i in range(len(X)):
        try:
            pred.preprocessor.validate(X[i:i + 1])
        except InvalidFeatureVectorError:
            valid[i] = False
    return X, labels, valid


# ============================================================ E3 uncertainty ==
def cmd_uncertainty(smoke: Path | None) -> None:
    t0 = time.time()
    D = Data(smoke=smoke is not None)
    sid = _winner(smoke)
    model = D.pred.model
    raw_s, raw_c = model.decision_function(D.Xs), model.decision_function(D.Xc)
    p0_s, p0_c = model.predict_proba(D.Xs), model.predict_proba(D.Xc)
    pred_s, pred_c = p0_s.argmax(1), p0_c.argmax(1)
    corr_s, corr_c = pred_s == D.ys, pred_c == D.yc
    log(f"deployed open-set scorer: {sid}")
    ood_s, ood_c, fitted, _ = _deployed_ood(D, sid, p0_s, p0_c)

    # ---- selection on val_select (2-fold cross-fit) ----
    a, b = D.fold_s
    ece = {"C0": [], "C1": [], "C2": []}
    cov_sel = {_variant_name(m, al): [] for m, al in VARIANTS}
    for fit, ev in ((a, b), (b, a)):
        ts = TemperatureScaler().fit(raw_s[fit], D.ys[fit])
        iso = TopLabelIsotonic().fit(p0_s[fit].max(1), corr_s[fit])
        ece["C0"].append(top_label_ece(p0_s[ev].max(1), corr_s[ev]))
        ece["C1"].append(top_label_ece(ts.proba(raw_s[ev]).max(1), corr_s[ev]))
        ece["C2"].append(top_label_ece(iso.confidence(p0_s[ev].max(1)), corr_s[ev]))
        p_fit, p_ev = ts.proba(raw_s[fit]), ts.proba(raw_s[ev])
        for m, al in VARIANTS:
            cs = ConformalSets(al, m, K).fit(p_fit, D.ys[fit])
            cov_sel[_variant_name(m, al)].append(coverage_report(cs.sets(p_ev), D.ys[ev], list(CLASS_ORDER)))
    mean_ece = {k: float(np.mean(v)) for k, v in ece.items()}
    calibrator = choose_calibrator(mean_ece)
    cov_mean = {k: {"coverage": float(np.mean([r["coverage"] for r in v])),
                    "singleton_share": float(np.mean([r["singleton_share"] for r in v]))} for k, v in cov_sel.items()}
    variant, why_variant = choose_conformal(cov_mean)
    mondrian = variant.startswith("mondrian")
    alpha = float(variant.split("@")[1])
    log(f"SELECTION (val_select): calibrator {calibrator} (mean ECE {mean_ece}); conformal {variant}")

    # ---- reporting on val_calibrate (2-fold cross-fit) ----
    a, b = D.fold_c
    train_benign_ports = set(np.unique(D.port_tr[D.ytr == 0]).tolist())
    unseen_c = ~np.isin(D.port_c, list(train_benign_ports))
    directions = {}
    for name, fit, ev in (("A_to_B", a, b), ("B_to_A", b, a)):
        ts = TemperatureScaler().fit(raw_c[fit], D.yc[fit])
        iso = TopLabelIsotonic().fit(p0_c[fit].max(1), corr_c[fit])
        p1_fit, p1_ev = ts.proba(raw_c[fit]), ts.proba(raw_c[ev])
        confs = {"C0": p0_c[ev].max(1), "C1": p1_ev.max(1), "C2": iso.confidence(p0_c[ev].max(1))}
        y_ev = D.yc[ev]
        cal = {k: {"top_label_ece": top_label_ece(v, corr_c[ev]), "risk_coverage_auc": risk_coverage_auc(v, corr_c[ev])}
               for k, v in confs.items()}
        for k, p in (("C0", p0_c[ev]), ("C1", p1_ev)):
            cal[k].update({"classwise_ece": classwise_ece(p, y_ev), "brier": brier(p, y_ev),
                           "nll": nll_from_proba(p, y_ev)})
        conformal = {}
        for m, al in VARIANTS:
            cs = ConformalSets(al, m, K).fit(p1_fit, D.yc[fit])
            rep = coverage_report(cs.sets(p1_ev), y_ev, list(CLASS_ORDER))
            rep["insufficient_calibration_classes"] = [CLASS_ORDER[k] for k in cs.insufficient_]
            conformal[_variant_name(m, al)] = rep
        dep = ConformalSets(alpha, mondrian, K).fit(p1_fit, D.yc[fit])
        sets_fit, sets_ev = dep.sets(p1_fit), dep.sets(p1_ev)
        A_fit, A_ev = 1 - p1_fit[:, 0], 1 - p1_ev[:, 0]
        bf = D.yc[fit] == 0
        th = fit_thresholds(ood_c[fit], ood_c[fit][bf], sets_fit[bf], A_fit[bf], rule="A1")
        tiers = assign_tiers(ood_c[ev], sets_ev, A_ev, th)
        summ = tier_summary(tiers, y_ev, pred_c[ev])
        th_pre = fit_thresholds(ood_c[fit], ood_c[fit][bf], sets_fit[bf], A_fit[bf], rule="prereg")
        tiers_pre = assign_tiers(ood_c[ev], sets_ev, A_ev, th_pre)
        summ_pre = tier_summary(tiers_pre, y_ev, pred_c[ev])
        ben_ev = y_ev == 0
        flagged = ood_c[ev] > th.tau_unk
        directions[name] = {
            "temperature": ts.T, "calibration": cal,
            "confidence_profile_chosen": confidence_profile(confs[calibrator], corr_c[ev], y_ev, list(CLASS_ORDER)),
            "conformal": conformal, "deployed_conformal": variant, "thresholds": th.to_dict(),
            "tiers_by_class": tier_table(tiers, y_ev), "tier_summary": summ,
            "prereg_rule": {"thresholds": th_pre.to_dict(), "tiers_by_class": tier_table(tiers_pre, y_ev),
                            "tier_summary": summ_pre,
                            "B3_benign_known_attack_le_0.05pct": bool(summ_pre["benign_known_attack_rate"] <= 0.0005),
                            "B3_known_unknown_le_1pct": bool(summ_pre["known_unknown_rate"] <= 0.01)},
            "unseen_port_probe": {
                "benign_unseen_port_rows": int(np.sum(ben_ev & unseen_c[ev])),
                "benign_unseen_port_unknown_rate": float(flagged[ben_ev & unseen_c[ev]].mean())
                if np.any(ben_ev & unseen_c[ev]) else None,
                "benign_seen_port_unknown_rate": float(flagged[ben_ev & ~unseen_c[ev]].mean())},
            "acceptance": {
                "B1_ece_lower_than_C0": bool(cal[calibrator]["top_label_ece"] < cal["C0"]["top_label_ece"]),
                "B2_coverage_within_1pp": bool(abs(conformal[variant]["coverage"] - (1 - alpha)) <= 0.01)
                if alpha == 0.01 else None,
                "B3_benign_known_attack_le_0.05pct": bool(summ["benign_known_attack_rate"] <= 0.0005),
                "B3_known_unknown_le_1pct": bool(summ["known_unknown_rate"] <= 0.01)}}
        log(f"{name}: T={ts.T:.3f} ECE C0 {cal['C0']['top_label_ece']:.5f} {calibrator} "
            f"{cal[calibrator]['top_label_ece']:.5f}; coverage {conformal[variant]['coverage']:.4f}; {summ}")

    acc = {k: all(d["acceptance"][k] for d in directions.values()) for k in directions["A_to_B"]["acceptance"]
           if directions["A_to_B"]["acceptance"][k] is not None}

    # ---- out-of-scope rows, thresholds fitted on the whole of val_calibrate ----
    ts_full = TemperatureScaler().fit(raw_c, D.yc)
    p1_full = ts_full.proba(raw_c)
    dep_full = ConformalSets(alpha, mondrian, K).fit(p1_full, D.yc)
    ben = D.yc == 0
    th_full = fit_thresholds(ood_c, ood_c[ben], dep_full.sets(p1_full)[ben], 1 - p1_full[ben, 0])
    oos = {"note": "not evaluated (CP needs a calibration set; see bundle stage)"} if sid == "CP" else None
    if oos is None:
        Xo, labels, valid = _out_of_scope_rows(D.pred)
        Xm = D.pred.preprocessor.transform(Xo[valid])
        raw_o = model.decision_function(Xm)
        p1_o = ts_full.proba(raw_o)
        t_o = assign_tiers(fitted["score"](Xm), dep_full.sets(p1_o), 1 - p1_o[:, 0], th_full)
        oos = {}
        for lab in np.unique(labels):
            m = labels == lab
            oos[str(lab)] = {"rows": int(m.sum()), "invalid": int(np.sum(m & ~valid)),
                             **{t: int(np.sum(t_o[m[valid]] == t)) for t in OUTCOMES if t != "invalid"},
                             "s69_predicted_benign": int(np.sum(raw_o[m[valid]].argmax(1) == 0))}

    out = {"protocol_sha256": sha256_file(PROTOCOL_DOC), "amendment_1_sha256": sha256_file(AMENDMENT_DOC),
           "threshold_rule": "A1 (prereg-rule results under prereg_rule)",
           "smoke": smoke is not None, "deployed_scorer": sid,
           "selection_val_select": {"mean_top_label_ece": mean_ece, "calibrator": calibrator,
                                    "conformal_mean_coverage": cov_mean, "conformal_variant": variant,
                                    "conformal_rationale": why_variant},
           "val_calibrate_crossfit": directions, "acceptance_both_directions": acc,
           "out_of_scope_rows_full_val_calibrate_thresholds": oos,
           "partitions_read": sorted({e["partition"] for e in partition_access_record()}),
           "elapsed_seconds": round(time.time() - t0, 1)}
    path = _out_dir(smoke) / ("s2_uncertainty_smoke.json" if smoke else "s2_uncertainty.json")
    path.write_text(json.dumps(_ascii(out), indent=1), encoding="utf-8")
    log(f"acceptance {acc}; written {path}")


# ================================================================== bundle ==
def cmd_bundle(smoke: Path | None) -> None:
    t0 = time.time()
    D = Data(smoke=smoke is not None)
    unc = json.loads((_out_dir(smoke) / ("s2_uncertainty_smoke.json" if smoke else "s2_uncertainty.json"))
                     .read_text(encoding="utf-8"))
    sid = unc["deployed_scorer"]
    calibrator = unc["selection_val_select"]["calibrator"]
    variant = unc["selection_val_select"]["conformal_variant"]
    mondrian, alpha = variant.startswith("mondrian"), float(variant.split("@")[1])
    model = D.pred.model
    raw_c, p0_c = model.decision_function(D.Xc), model.predict_proba(D.Xc)
    corr_c = p0_c.argmax(1) == D.yc
    ts = TemperatureScaler().fit(raw_c, D.yc)
    p1 = ts.proba(raw_c)
    iso = TopLabelIsotonic().fit(p0_c.max(1), corr_c) if calibrator == "C2" else None
    conf = ConformalSets(alpha, mondrian, K).fit(p1, D.yc)
    arrays, scorer_obj = {}, None
    if sid == "CP":
        arrays["cp_cal_proba"] = p0_c
        scorer_cfg = {"kind": "CP"}
        ood_c = conformal_pvalue_score(p0_c, p0_c)
        ref = np.array([], dtype=np.int64)
    else:
        ref = stratified_reference(D.ytr, REF_PER_CLASS, seed=0)
        score, fitted = scorer_factory(sid, D.Xtr[ref], D.ytr[ref], D.names)
        family = sid.split("-")[0]
        scorer_cfg = {"kind": "KNN" if family.startswith("KNN") else family, "id": sid,
                      "feature_space": fitted["feature_space"].to_dict()}
        if family.startswith("KNN"):
            scorer_cfg["k"] = 1 if family == "KNN1" else 10
            arrays["knn_reference"] = fitted["Zref"]
        elif family == "MAHA":
            arrays.update({f"maha_{k}": v for k, v in fitted["scorer"].to_arrays().items()})
        else:
            scorer_obj = fitted["scorer"]
        ood_c = score(D.Xc)
    ben = D.yc == 0
    th = fit_thresholds(ood_c, ood_c[ben], conf.sets(p1)[ben], 1 - p1[ben, 0], rule="A1")
    th_pre = fit_thresholds(ood_c, ood_c[ben], conf.sets(p1)[ben], 1 - p1[ben, 0], rule="prereg")

    # drift reference (R-global): train Benign rows outside the open-set reference
    cand = np.setdiff1d(np.flatnonzero(D.ytr == 0), ref)
    drift_idx = np.sort(np.random.default_rng(0).choice(cand, min(DRIFT_REF_ROWS, len(cand)), replace=False))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    version = f"lensnet-s2-{sid.lower()}-{calibrator.lower()}-{variant.replace('@', '-a')}-{stamp}"
    cfg = {"protocol_sha256": sha256_file(PROTOCOL_DOC), "amendment_1_sha256": sha256_file(AMENDMENT_DOC),
           "thresholds_prereg_rule_for_reference": th_pre.to_dict(), "scorer": scorer_cfg,
           "calibration": {"chosen": calibrator, "T": ts.T, "isotonic": iso.to_dict() if iso else None},
           "conformal": conf.to_dict(), "thresholds": th.to_dict(),
           "fitted_on": {"open_set_reference": "train (stratified subsample, seed 0)",
                         "calibration_conformal_thresholds": "val_calibrate (all rows)",
                         "selection": "val_select (docs/S2_PROTOCOL.md)"},
           "drift_reference": {"kind": "R-global: train Benign subsample outside the open-set reference",
                               "rows": int(len(drift_idx)), "window": WINDOW},
           "outcomes": list(OUTCOMES),
           "note": "Not activated. Load explicitly with ml.decision.pipeline.DecisionPipeline."}
    arrays["drift_reference_rows"] = D.Xtr[drift_idx]
    root = (smoke / BUNDLES_SUBDIR) if smoke else MODELS_DIR / BUNDLES_SUBDIR
    bdir = save_bundle(root / version, bundle_version=version, base_model_dir=MODELS_DIR / S69, config=cfg,
                       arrays=arrays, scorer_object=scorer_obj)
    log(f"saved bundle {bdir}")

    # verification: the pipeline reproduces the offline tiers
    dp = DecisionPipeline(D.pred, bdir, MODELS_DIR / S69)
    sample = np.sort(np.random.default_rng(1).choice(len(D.yc), min(2000, len(D.yc)), replace=False))
    r = dp.decide_model_input(D.Xc[sample])
    offline = assign_tiers(ood_c[sample], conf.sets(p1[sample]), 1 - p1[sample, 0], th)
    same = bool(np.array_equal(r["decision"], offline))
    same_class = bool(np.array_equal(r["known_class"], p0_c[sample].argmax(1)))

    # overhead (this PC)
    from ml.data_access import load_partition
    Xraw, _ = load_partition("val_select")
    flows = [list(map(float, x)) for x in Xraw[:10_000]]
    del Xraw

    def med(f, n=200):
        ts_ = []
        for i in range(n):
            s = time.perf_counter()
            f(i)
            ts_.append(time.perf_counter() - s)
        return float(np.median(ts_) * 1000)
    over = {"s69_single_ms": med(lambda i: D.pred.predict(flows[i])),
            "pipeline_single_ms": med(lambda i: dp.decide([flows[i]])),
            "s69_batch_10k_s": None, "pipeline_batch_10k_s": None}
    s = time.perf_counter()
    D.pred.predict_batch(flows)
    over["s69_batch_10k_s"] = time.perf_counter() - s
    s = time.perf_counter()
    dp.decide(flows)
    over["pipeline_batch_10k_s"] = time.perf_counter() - s
    log(f"overhead {over}")

    # out-of-scope rows (Infiltration, Heartbleed; never used for fitting) through the saved pipeline
    Xo, labels, valid = _out_of_scope_rows(D.pred)
    oos = {}
    if valid.any():
        ro = dp.decide_model_input(D.pred.preprocessor.transform(Xo[valid]))
        for lab in np.unique(labels):
            m = labels == lab
            mv = m[valid]
            oos[str(lab)] = {"rows": int(m.sum()), "invalid": int(np.sum(m & ~valid)),
                             **{t: int(np.sum(ro["decision"][mv] == t)) for t in OUTCOMES if t != "invalid"},
                             "s69_predicted_benign": int(np.sum(ro["known_class"][mv] == 0))}
    log(f"out-of-scope rows: {oos}")
    out = {"bundle_version": version, "bundle_dir": str(bdir.relative_to(bdir.parents[2])) if not smoke else str(bdir),
           "config": cfg, "verification": {"pipeline_reproduces_offline_tiers": same,
                                           "known_class_equals_s69_argmax": same_class, "rows": int(len(sample))},
           "tier_counts_val_calibrate_in_sample": {t: int(np.sum(assign_tiers(ood_c, conf.sets(p1), 1 - p1[:, 0], th)
                                                                  == t)) for t in OUTCOMES if t != "invalid"},
           "out_of_scope_rows": oos, "overhead": over, "partitions_read": sorted({e["partition"] for e in partition_access_record()}),
           "elapsed_seconds": round(time.time() - t0, 1)}
    path = _out_dir(smoke) / ("s2_bundle_smoke.json" if smoke else "s2_bundle.json")
    path.write_text(json.dumps(_ascii(out), indent=1), encoding="utf-8")
    log(f"verification same={same} class={same_class}; written {path}")


# =================================================================== drift ==
TIMING_KEYS = ("Flow Duration", "IAT", "Active ", "Idle ")
RATE_FEATURES = ("Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s")


def latency_shift(X: np.ndarray, names: list[str], factor: float) -> np.ndarray:
    """INJ-LAT: timing features x factor, per-second rates / factor (protocol §4.3)."""
    X = np.array(X, dtype=np.float64, copy=True)
    for j, n in enumerate(names):
        if n in RATE_FEATURES:
            X[:, j] /= factor
        elif n.startswith("Flow Duration") or "IAT" in n or n.startswith(("Active ", "Idle ")):
            X[:, j] *= factor
    return X


def windows(n: int, size: int = WINDOW) -> list[slice]:
    return [slice(s, s + size) for s in range(0, n - size + 1, size)]


def detection_delay(alarms: list[bool], onset: int) -> dict:
    pre = alarms[:onset]
    post = [i for i, a in enumerate(alarms) if a and i >= onset]
    return {"onset_window": onset, "pre_onset_windows": onset, "false_alarms_before_onset": int(sum(pre)),
            "delay_windows": (post[0] - onset) if post else None, "detected": bool(post)}


class Monitor:
    """All six detectors against one reference; stateful only for the martingale."""

    def __init__(self, ref_X, ref_pred, ref_ood, tau_unk, d1_threshold=None, seed=0):
        self.fr = FeatureReference().fit(ref_X)
        self.ref_mix = np.bincount(ref_pred, minlength=K) / len(ref_pred)
        self.mart = PowerMartingale(ref_ood, MART_EPS, MART_THR, seed=seed)
        self.ref_unknown_rate = float(np.mean(ref_ood > tau_unk))
        self.tau_unk = tau_unk
        self.d1 = d1_threshold

    def window(self, X, pred, ood) -> dict:
        psi = self.fr.psi(X)
        ks = benjamini_hochberg(self.fr.ks_pvalues(X), KS_Q)
        p_mix = prediction_mix_pvalue(pred, self.ref_mix)
        n_unk = int(np.sum(ood > self.tau_unk))
        p_unk = unknown_rate_pvalue(n_unk, len(ood), self.ref_unknown_rate)
        return {"psi_max": float(psi.max()), "D0": bool(psi.max() > PSI_FIXED),
                "D1": bool(self.d1 is not None and psi.max() > self.d1),
                "D2": bool(ks.any()), "D2_rejections": int(ks.sum()),
                "D3": bool(p_mix < P_NOMINAL), "D4": bool(self.mart.update(ood)),
                "D5": bool(p_unk < P_NOMINAL), "unknown_in_window": n_unk}


def run_stream(mon: Monitor, X, pred, ood, y) -> list[dict]:
    out = []
    for w in windows(len(X)):
        s = time.perf_counter()
        r = mon.window(X[w], pred[w], ood[w])
        r["ms"] = (time.perf_counter() - s) * 1000
        yw, pw = y[w], pred[w]
        r["oracle_error_rate"] = float(np.mean(pw != yw))
        r["oracle_benign_fpr"] = float(np.mean(pw[yw == 0] != 0)) if np.any(yw == 0) else None
        r["oracle_attack_recall"] = float(np.mean(pw[yw != 0] != 0)) if np.any(yw != 0) else None
        r["attack_rows"] = int(np.sum(yw != 0))
        out.append(r)
    return out


DETECTORS = ("D0", "D1", "D2", "D3", "D4", "D5")


def summarise(ws: list[dict], onset: int | None = None) -> dict:
    n = len(ws)
    s = {"windows": n, "median_ms_per_window": float(np.median([w["ms"] for w in ws])) if ws else None}
    for d in DETECTORS:
        al = [w[d] for w in ws]
        s[d] = {"alarms": int(sum(al)), "alarms_per_100_windows": 100.0 * sum(al) / n if n else None}
        if onset is not None:
            s[d].update(detection_delay(al, onset))
    if onset is not None:
        pre, post = ws[:onset], ws[onset:]

        def mean(key, part):
            v = [w[key] for w in part if w[key] is not None]
            return float(np.mean(v)) if v else None
        s["oracle"] = {k: {"pre": mean(k, pre), "post": mean(k, post)}
                       for k in ("oracle_error_rate", "oracle_benign_fpr", "oracle_attack_recall")}
    return s


def cmd_drift(smoke: Path | None) -> None:
    t0 = time.time()
    D = Data(smoke=smoke is not None)
    b = json.loads((_out_dir(smoke) / ("s2_bundle_smoke.json" if smoke else "s2_bundle.json")).read_text("utf-8"))
    bdir = Path(b["bundle_dir"]) if smoke else MODELS_DIR / BUNDLES_SUBDIR / b["bundle_version"]
    dp = DecisionPipeline(D.pred, bdir, MODELS_DIR / S69)
    tau_unk = dp.thresholds.tau_unk
    files_c = D.rows_c["source_file"].to_numpy()
    files_s = D.rows_s["source_file"].to_numpy()
    files_tr = D.rows_tr["source_file"].to_numpy()
    mon_file = next(f for f in np.unique(files_tr) if f.startswith("Monday"))
    fri_m = next(f for f in np.unique(files_tr) if f.startswith("Friday-WorkingHours-Morning"))
    open_ref = stratified_reference(D.ytr, REF_PER_CLASS, seed=0)
    overlap_notes = {}

    def reference(file: str | None):
        """Train Benign rows of ``file`` (or all), disjoint from the open-set reference when possible."""
        m = (D.ytr == 0) & ((files_tr == file) if file else np.ones(len(D.ytr), bool))
        allc = np.flatnonzero(m)
        cand = np.setdiff1d(allc, open_ref)
        if len(cand) == 0:  # tiny smoke data only: the open-set reference used every Benign row
            cand = allc
            overlap_notes[file or "all"] = "drift reference overlaps the open-set reference"
        idx = np.sort(np.random.default_rng(0).choice(cand, min(DRIFT_REF_ROWS, len(cand)), replace=False))
        X = D.Xtr[idx]
        r = dp.decide_model_input(X)
        return X, r["known_class"], r["ood"]

    def decided(X):
        r = dp.decide_model_input(X)
        return r["known_class"], r["ood"]

    def ordered(rows, mask):
        idx = np.flatnonzero(mask)
        return idx[np.argsort(rows["source_row"].to_numpy()[idx], kind="mergesort")]

    # streams
    mon_c = ordered(D.rows_c, (files_c == mon_file) & (D.yc == 0))
    mon_s = ordered(D.rows_s, (files_s == mon_file) & (D.ys == 0))
    regimes = {"R-local": reference(mon_file), "R-global": reference(None)}

    # D1 thresholds from the val_select Monday null stream (max statistic), per regime
    d1 = {}
    Xn = D.Xs[mon_s]
    pn, on = decided(Xn)
    for rg, (rX, rp, ro) in regimes.items():
        null = run_stream(Monitor(rX, rp, ro, tau_unk), Xn, pn, on, D.ys[mon_s])
        d1[rg] = max(w["psi_max"] for w in null)
    log(f"D1 thresholds {d1}")

    streams = {}
    # N-Mon
    Xm, ym = D.Xc[mon_c], D.yc[mon_c]
    pm, om = decided(Xm)
    for rg, (rX, rp, ro) in regimes.items():
        streams[f"N-Mon|{rg}"] = summarise(run_stream(Monitor(rX, rp, ro, tau_unk, d1[rg]), Xm, pm, om, ym))
    # N-All (R-global only)
    order_files = sorted(np.unique(files_c), key=lambda f: ["Monday", "Tuesday", "Wednesday", "Thursday-WorkingHours-M",
                                                            "Thursday-WorkingHours-A", "Friday-WorkingHours-M",
                                                            "Friday-WorkingHours-Afternoon-P",
                                                            "Friday-WorkingHours-Afternoon-D"].index(
        next(p for p in ["Monday", "Tuesday", "Wednesday", "Thursday-WorkingHours-M", "Thursday-WorkingHours-A",
                         "Friday-WorkingHours-M", "Friday-WorkingHours-Afternoon-P", "Friday-WorkingHours-Afternoon-D"]
             if f.startswith(p))))
    all_idx = np.concatenate([ordered(D.rows_c, (files_c == f) & (D.yc == 0)) for f in order_files])
    Xa, ya = D.Xc[all_idx], D.yc[all_idx]
    pa, oa = decided(Xa)
    rX, rp, ro = regimes["R-global"]
    wa = run_stream(Monitor(rX, rp, ro, tau_unk, d1["R-global"]), Xa, pa, oa, ya)
    bounds = np.cumsum([np.sum((files_c[all_idx] == f)) for f in order_files])
    streams["N-All|R-global"] = {**summarise(wa), "file_boundary_windows": [int(x // WINDOW) for x in bounds[:-1]]}

    # BOT: Friday-Morning val rows (both halves), capture order
    Xv = np.vstack([D.Xs, D.Xc])
    yv = np.r_[D.ys, D.yc]
    portv = np.r_[D.port_s, D.port_c]
    rows_v = np.r_[D.rows_s["source_row"].to_numpy(), D.rows_c["source_row"].to_numpy()]
    files_v = np.r_[files_s, files_c]
    fm = np.flatnonzero(files_v == fri_m)
    fm = fm[np.argsort(rows_v[fm], kind="mergesort")]
    bot = CLASS_ORDER.index("Bot")
    last_non8080 = np.max(np.flatnonzero((yv[fm] == bot) & (portv[fm] != 8080))) if np.any(
        (yv[fm] == bot) & (portv[fm] != 8080)) else 0
    bot_onset = int(last_non8080 // WINDOW) + 1
    Xb, yb = Xv[fm], yv[fm]
    pb, ob = decided(Xb)
    regimes_bot = {"R-local": reference(fri_m), "R-global": regimes["R-global"]}
    for rg, (rX, rp, ro) in regimes_bot.items():
        streams[f"BOT|{rg}"] = summarise(run_stream(Monitor(rX, rp, ro, tau_unk, d1[rg]), Xb, pb, ob, yb), bot_onset)

    # INJ-ATK and INJ-LAT on N-Mon
    rng = np.random.default_rng(0)
    ps_idx = rng.permutation(np.flatnonzero(D.yc == CLASS_ORDER.index("PortScan")))
    Xi, yi = Xm.copy(), ym.copy()
    k_inj, used = int(np.floor(INJ_ATK_SHARE * WINDOW)), 0
    for wi, w in enumerate(windows(len(Xi))):
        if wi < INJ_START:
            continue
        pos = w.start + rng.choice(WINDOW, k_inj, replace=False)
        take = ps_idx[used:used + k_inj]
        if len(take) < k_inj:
            break
        Xi[pos], yi[pos] = D.Xc[take], D.yc[take]
        used += k_inj
    pi, oi = decided(Xi)
    Xl = Xm.copy()
    start_row = INJ_START * WINDOW
    Xl[start_row:] = latency_shift(Xm[start_row:], D.names, LAT_FACTOR)
    pl, ol = decided(Xl.astype(np.float32))
    for rg, (rX, rp, ro) in regimes.items():
        streams[f"INJ-ATK|{rg}"] = summarise(run_stream(Monitor(rX, rp, ro, tau_unk, d1[rg]), Xi, pi, oi, yi), INJ_START)
        streams[f"INJ-LAT|{rg}"] = summarise(run_stream(Monitor(rX, rp, ro, tau_unk, d1[rg]), Xl, pl, ol, ym), INJ_START)

    nmon = streams["N-Mon|R-local"]
    c1 = {d: bool(nmon[d]["alarms_per_100_windows"] <= 1.0) for d in DETECTORS}
    botl = streams["BOT|R-local"]
    c2 = {d: {"pass": bool(botl[d]["detected"] and botl[d]["delay_windows"] <= 3),
              "delay_windows": botl[d]["delay_windows"]} for d in DETECTORS}
    out = {"protocol_sha256": sha256_file(PROTOCOL_DOC), "smoke": smoke is not None, "bundle": b["bundle_version"],
           "settings": {"window": WINDOW, "psi_fixed": PSI_FIXED, "ks_bh_q": KS_Q, "p_nominal": P_NOMINAL,
                        "martingale": {"epsilon": MART_EPS, "threshold": MART_THR}, "d1_thresholds": d1,
                        "injection": {"start_window": INJ_START, "attack_share": INJ_ATK_SHARE,
                                      "latency_factor": LAT_FACTOR}, "bot_onset_window": bot_onset},
           "streams": streams,
           "acceptance": {"C1_nmon_rlocal_le_1_per_100": c1, "C2_bot_within_3_windows": c2,
                          "C3_hulk_tail": "not evaluable: the Hulk tail lies in the test block"},
           "recommended_monitor": [d for d in DETECTORS if c1[d]], "reference_overlap_notes": overlap_notes,
           "partitions_read": sorted({e["partition"] for e in partition_access_record()}),
           "elapsed_seconds": round(time.time() - t0, 1)}
    path = _out_dir(smoke) / ("s2_drift_smoke.json" if smoke else "s2_drift.json")
    path.write_text(json.dumps(_ascii(out), indent=1), encoding="utf-8")
    log(f"C1 {c1}; C2 {c2}; written {path}")
