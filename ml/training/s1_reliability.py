"""Phase 2B · S1: model reliability experiments (protocol: docs/S1_PROTOCOL.md).

Subcommands (run explicitly; nothing runs on import)::

    python -m ml.training.s1_reliability split         # create val_select / val_calibrate index file
    python -m ml.training.s1_reliability investigate   # I3, I5, I6 diagnostics (train + val only)
    python -m ml.training.s1_reliability train         # candidates, gates, selection, reporting, save versions
    python -m ml.training.s1_reliability train --smoke DIR   # tiny end-to-end check, writes only to DIR

Rules enforced here:
* the test partition is never read;
* selection uses only ``train`` and ``val_select``; the partitions read up to the
  selection point are saved in each candidate's ``selection_log.json``;
* ``val_calibrate`` is read only *after* selection, for reporting;
* every candidate is saved as a new, immutable version; ``models/active.json`` is never written.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from ml.artifacts import ACTIVE_POINTER, sha256_file, save_model_artifacts  # noqa: E402
from ml.config import BENIGN_CLASS, CLASS_ORDER, METADATA_DIR, MODELS_DIR, PROCESSED_DIR, RAW_TO_CLASS  # noqa: E402
from ml.data_access import (DEFAULT_DATASET, load_partition, load_partition_rows,  # noqa: E402
                            partition_access_record, reset_access_record)
from ml.preprocessing.transform import FeaturePreprocessor  # noqa: E402
from ml.splits import write_validation_halves  # noqa: E402
from ml.training.metrics import (block_bootstrap_paired, calibration_metrics, cm_counts, evaluate,  # noqa: E402
                                 summary_from_cm)

K = len(CLASS_ORDER)
PROTOCOL_DOC = Path(__file__).resolve().parents[2] / "docs" / "S1_PROTOCOL.md"

# ---- pre-registered settings (docs/S1_PROTOCOL.md §2-§4) -----------------
SHORTCUTS = ["Destination Port", "Init_Win_bytes_forward", "Init_Win_bytes_backward", "min_seg_size_forward"]
FEATURE_SETS: dict[str, list[str]] = {          # feature-set id -> features excluded by design
    "F69": [],
    "F68": ["Destination Port"],
    "F65": list(SHORTCUTS),
}
PREFERENCE = ["F65", "F68", "F69"]               # tie-break 1: fewer shortcut features first
STABLE_PARAMS = dict(learning_rate=0.1, l2_regularization=1.0, max_leaf_nodes=63,
                     class_weight="balanced", early_stopping=False)
MAX_ITER, STAGE_STEP, ITER_TOL = 300, 10, 0.002
SEEDS = (42, 43, 44)
G1_TOL, G2_MAX_RAW, G3_MAX_RANGE, TIE_MARGIN = 0.005, 100.0, 0.01, 0.005
BOOT = dict(block=1000, n_boot=1000, seed=42)


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ===================================================== pure, tested logic ==
def select_iteration(curve: dict[int, float], tol: float = ITER_TOL) -> int:
    """Smallest evaluated iteration whose score is within ``tol`` of the curve maximum."""
    if not curve:
        raise ValueError("empty curve")
    best = max(curve.values())
    return min(it for it, f in curve.items() if f >= best - tol)


def reliability_gates(curve: dict[int, float], max_abs_raw: float, seed_f1: list[float]) -> dict:
    """G1 no divergence, G2 bounded scores, G3 seed stability (protocol §3)."""
    last = curve[max(curve)]
    g1 = {"rule": f"F1 at last iteration within {G1_TOL} of max",
          "max": max(curve.values()), "last": last, "pass": bool(max(curve.values()) - last <= G1_TOL)}
    g2 = {"rule": f"max |raw score| on val_select < {G2_MAX_RAW}", "value": float(max_abs_raw),
          "pass": bool(max_abs_raw < G2_MAX_RAW)}
    rng_ = float(max(seed_f1) - min(seed_f1))
    g3 = {"rule": f"seed range of val_select macro-F1 <= {G3_MAX_RANGE}", "values": list(map(float, seed_f1)),
          "range": rng_, "pass": bool(rng_ <= G3_MAX_RANGE)}
    return {"G1": g1, "G2": g2, "G3": g3, "all_pass": bool(g1["pass"] and g2["pass"] and g3["pass"])}


def select_candidate(cands: dict[str, dict], preference: list[str] = PREFERENCE,
                     tie: float = TIE_MARGIN) -> tuple[str | None, str]:
    """Protocol §4. ``cands[id]`` needs: gates_pass, mean_f1, attack_recall, benign_fpr."""
    ok = {k: v for k, v in cands.items() if v["gates_pass"]}
    if not ok:
        return None, "No stable candidate passed reliability gates G1-G3; no recommendation."
    best = max(v["mean_f1"] for v in ok.values())
    tied = [k for k, v in ok.items() if v["mean_f1"] >= best - tie]
    order = sorted(tied, key=lambda k: (preference.index(k), -ok[k]["attack_recall"], ok[k]["benign_fpr"]))
    winner = order[0]
    excluded = sorted(set(cands) - set(ok))
    txt = (f"Gates passed: {sorted(ok)}" + (f"; failed: {excluded}" if excluded else "") +
           f". Best 3-seed mean val_select macro-F1 {best:.4f}; within {tie}: {sorted(tied)}. "
           f"Tie-break order (fewer shortcut features, then attack recall, then benign FPR) -> {winner}.")
    return winner, txt


def group_summaries(y: np.ndarray, pred: np.ndarray, groups: np.ndarray) -> dict:
    """``summary_from_cm`` plus row count and per-class recall for each group value."""
    out = {}
    for g in pd.unique(groups):
        m = groups == g
        cm = cm_counts(y[m], pred[m], K)
        s = summary_from_cm(cm)
        s["rows"] = int(m.sum())
        sup = cm.sum(1)
        s["recall_by_class"] = {CLASS_ORDER[c]: float(cm[c, c] / sup[c]) for c in range(K) if sup[c]}
        fp = cm[0, 1:]
        s["benign_fp_to"] = {CLASS_ORDER[c + 1]: int(v) for c, v in enumerate(fp) if v}
        out[str(g)] = s
    return out


def chronological_recall(y: np.ndarray, pred: np.ndarray, rows: pd.DataFrame, n_blocks: int = 10) -> dict:
    """Recall per capture-order block (by ``source_row``) for every attack (file, raw label) group."""
    out = {}
    for (f, lab), grp in rows.assign(_i=np.arange(len(rows))).groupby(["source_file", "raw_label"], sort=False):
        if lab == "BENIGN":
            continue
        idx = grp.sort_values("source_row", kind="mergesort")["_i"].to_numpy()
        parts = np.array_split(idx, min(n_blocks, len(idx)))
        out[f"{f} | {lab}"] = [round(float(np.mean(pred[p] == y[p])), 4) for p in parts]
    return out


def max_abs_leaf_by_iteration(model: HistGradientBoostingClassifier) -> list[float]:
    """Largest |leaf value| among the K trees of each boosting iteration (sklearn internals, read-only)."""
    out = []
    for preds in model._predictors:  # noqa: SLF001 - diagnostic only
        out.append(float(max(np.abs(p.nodes["value"][p.nodes["is_leaf"].astype(bool)]).max() for p in preds)))
    return out


# ============================================================== helpers ==
def _dataset_dir() -> Path:
    return PROCESSED_DIR / DEFAULT_DATASET


def _feature_names() -> list[str]:
    return json.loads((_dataset_dir() / "manifest.json").read_text(encoding="utf-8"))["feature_names"]


def _subsample(n_total: int, n: int, y: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    keep = [rng.choice(np.flatnonzero(y == c), min(int((y == c).sum()), max(n // K, 30)), replace=False)
            for c in np.unique(y)]
    return np.sort(np.concatenate(keep))


def _environment() -> dict:
    return {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "pandas": pd.__version__,
            "joblib": joblib.__version__}


def _active_snapshot(models_dir: Path) -> str | None:
    p = models_dir / ACTIVE_POINTER
    return sha256_file(p) if p.is_file() else None


def _eval_block(y, model, X) -> dict:
    proba = model.predict_proba(X)
    pred = proba.argmax(1)
    return {"pred": pred, "proba": proba, "metrics": evaluate(y, pred, CLASS_ORDER),
            "summary": summary_from_cm(cm_counts(y, pred, K)), "calibration": calibration_metrics(y, proba)}


def _strip(e: dict) -> dict:
    return {"metrics": e["metrics"], "summary": e["summary"], "calibration": e["calibration"]}


def _bot_port_recall(y, pred, port) -> dict:
    bot = CLASS_ORDER.index("Bot")
    out = {}
    for name, m in (("port_8080", (y == bot) & (port == 8080)), ("other_ports", (y == bot) & (port != 8080))):
        out[name] = {"rows": int(m.sum()), "recall": float(np.mean(pred[m] == bot)) if m.any() else None,
                     "predicted_benign": int(np.sum(pred[m] == 0))}
    return out


# ============================================================ subcommands ==
def cmd_split() -> None:
    meta = write_validation_halves(_dataset_dir())
    log(f"validation halves: {meta['rows']} (sha256 {meta['sha256'][:12]}...)")


def cmd_train(smoke_dir: Path | None = None) -> None:
    t0 = time.time()
    smoke = smoke_dir is not None
    models_dir = MODELS_DIR if not smoke else Path(smoke_dir) / "models"
    out_meta = METADATA_DIR if not smoke else Path(smoke_dir)
    max_iter, seeds = (30, SEEDS) if smoke else (MAX_ITER, SEEDS)
    active_before = _active_snapshot(MODELS_DIR)
    protocol_sha = sha256_file(PROTOCOL_DOC)
    names = _feature_names()
    reset_access_record()

    # ---------------- selection phase: train + val_select only ------------
    log("loading train and val_select")
    Xtr_raw, ytr = load_partition("train")
    Xs_raw, ys = load_partition("val_select")
    if smoke:
        i = _subsample(len(ytr), 20_000, ytr); Xtr_raw, ytr = Xtr_raw[i], ytr[i]
        j = _subsample(len(ys), 6_000, ys); Xs_raw, ys = Xs_raw[j], ys[j]

    from ml.inference.predictor import load_active_predictor
    b0 = load_active_predictor()
    b0_params = dict(b0.model_config["params"])
    results: dict = {"protocol_sha256": protocol_sha, "smoke": smoke, "candidates": {}, "baseline": {}}

    # B0 and its seed variants (69 features, Phase 1 preprocessing)
    Xs69 = b0.preprocessor.transform(Xs_raw)
    e = _eval_block(ys, b0.model, Xs69)
    sel_eval = {"B0": e}
    b0_seed_f1 = [e["summary"]["macro_f1"]]
    Xtr69 = b0.preprocessor.transform(Xtr_raw)
    for s in seeds[1:]:
        log(f"B0 config, seed {s}")
        m = HistGradientBoostingClassifier(**{**b0_params, "random_state": s}).fit(Xtr69, ytr)
        es = _eval_block(ys, m, Xs69)
        sel_eval[f"B0-s{s}"] = es
        b0_seed_f1.append(es["summary"]["macro_f1"])
    del Xtr69
    results["baseline"] = {
        "version": b0.model_version, "params": b0_params,
        "val_select_seed_macro_f1": b0_seed_f1,
        "max_abs_raw_val_select": float(np.abs(b0.model.decision_function(Xs69)).max()),
        "G1_note": "Known to fail for this configuration (Model Reliability Review §2: macro-F1 0.1254 at 150 "
                   "iterations); not re-run here.",
    }

    stable_models, prepro = {}, {}
    for fs, excl in FEATURE_SETS.items():
        log(f"{fs}: fitting preprocessor (exclude {excl})")
        pp = FeaturePreprocessor().fit(Xtr_raw, names, exclude=excl)
        if fs == "F69" and pp.kept_features != b0.preprocessor.kept_features and not smoke:
            raise RuntimeError("F69 preprocessing differs from the Phase 1 preprocessor")
        Xtr, Xs = pp.transform(Xtr_raw), pp.transform(Xs_raw)
        log(f"{fs}: curve fit, {max_iter} iterations")
        t = time.time()
        full = HistGradientBoostingClassifier(**STABLE_PARAMS, max_iter=max_iter, random_state=seeds[0]).fit(Xtr, ytr)
        curve = {}
        for it, pred in enumerate(full.staged_predict(Xs), start=1):
            if it % STAGE_STEP == 0 or it == full.n_iter_:
                curve[it] = summary_from_cm(cm_counts(ys, pred, K))["macro_f1"]
        leaf = max_abs_leaf_by_iteration(full)
        k = select_iteration(curve)
        log(f"{fs}: curve max {max(curve.values()):.4f}, last {curve[max(curve)]:.4f}, selected k={k} "
            f"({time.time() - t:.0f}s)")
        del full
        per_seed, seed_f1, saved = {}, [], None
        for s in seeds:
            m = HistGradientBoostingClassifier(**STABLE_PARAMS, max_iter=k, random_state=s).fit(Xtr, ytr)
            es = _eval_block(ys, m, Xs)
            per_seed[s] = es
            seed_f1.append(es["summary"]["macro_f1"])
            if s == seeds[0]:
                saved = m
        max_raw = float(np.abs(saved.decision_function(Xs)).max())
        gates = reliability_gates(curve, max_raw, seed_f1)
        log(f"{fs}: seeds {np.round(seed_f1, 4).tolist()}, max|raw| {max_raw:.1f}, gates pass={gates['all_pass']}")
        sel_eval[fs] = per_seed[seeds[0]]
        for s in seeds[1:]:
            sel_eval[f"{fs}-s{s}"] = per_seed[s]
        stable_models[fs], prepro[fs] = saved, pp
        results["candidates"][fs] = {
            "excluded_by_design": excl, "n_features": len(pp.kept_features), "selected_iteration": k,
            "val_select_curve": curve, "max_abs_leaf_by_iteration": leaf, "gates": gates,
            "val_select_seed_macro_f1": seed_f1, "mean_val_select_macro_f1": float(np.mean(seed_f1)),
            "fit_note": f"curve fit {max_iter} iterations (seed {seeds[0]}); refit at k with seeds {list(seeds)}",
        }
        del Xtr

    sel_input = {fs: {"gates_pass": c["gates"]["all_pass"], "mean_f1": c["mean_val_select_macro_f1"],
                      "attack_recall": sel_eval[fs]["summary"]["attack_recall"],
                      "benign_fpr": sel_eval[fs]["summary"]["benign_fpr"]}
                 for fs, c in results["candidates"].items()}
    winner, rationale = select_candidate(sel_input)
    selection_access = partition_access_record()
    read = sorted({a["partition"] for a in selection_access})
    if not set(read) <= {"train", "val_select"}:
        raise RuntimeError(f"selection phase read unexpected partitions: {read}")
    results["selection"] = {"winner": winner, "rationale": rationale, "inputs": sel_input,
                            "partitions_read_before_selection": read, "access_record": selection_access}
    log(f"SELECTION: {winner}. {rationale}")

    # ---------------- reporting phase: val_calibrate + whole val ----------
    log("reporting: loading val_calibrate and val rows (after selection)")
    Xc_raw, yc = load_partition("val_calibrate")
    rows_s = load_partition_rows("val_select")
    rows_c = load_partition_rows("val_calibrate")
    if smoke:
        jc = _subsample(len(yc), 6_000, yc); Xc_raw, yc, rows_c = Xc_raw[jc], yc[jc], rows_c.iloc[jc].reset_index(drop=True)
        rows_s = rows_s.iloc[j].reset_index(drop=True)
    port_idx = names.index("Destination Port")
    cal_eval = {"B0": _eval_block(yc, b0.model, b0.preprocessor.transform(Xc_raw))}
    for fs, m in stable_models.items():
        cal_eval[fs] = _eval_block(yc, m, prepro[fs].transform(Xc_raw))
    reported = ["B0", *stable_models]
    rep = {}
    for mid in reported:
        s, c = sel_eval[mid], cal_eval[mid]
        rep[mid] = {
            "val_select": _strip(s), "val_calibrate": _strip(c),
            "select_to_calibrate_change": {k: c["summary"][k] - s["summary"][k] for k in s["summary"]},
            "bot_by_port": {"val_select": _bot_port_recall(ys, s["pred"], Xs_raw[:, port_idx]),
                            "val_calibrate": _bot_port_recall(yc, c["pred"], Xc_raw[:, port_idx])},
        }
        if mid != "B0":
            rep[mid]["bootstrap_vs_B0"] = {
                "val_select": block_bootstrap_paired(ys, sel_eval["B0"]["pred"], s["pred"], K, **BOOT),
                "val_calibrate": block_bootstrap_paired(yc, cal_eval["B0"]["pred"], c["pred"], K, **BOOT)}
        # whole validation, in val_select then val_calibrate order (diagnostic only)
        yv = np.concatenate([ys, yc]); pv = np.concatenate([s["pred"], c["pred"]])
        rv = pd.concat([rows_s, rows_c], ignore_index=True)
        rep[mid]["by_capture_file"] = group_summaries(yv, pv, rv["source_file"].to_numpy())
        rep[mid]["chronological_recall_deciles"] = chronological_recall(yv, pv, rv)
    rep["seed_variants_val_select"] = {k: v["summary"] for k, v in sel_eval.items() if "-s" in k}
    results["report"] = rep
    results["partitions_read_total"] = sorted({a["partition"] for a in partition_access_record()})
    if "test" in results["partitions_read_total"]:
        raise RuntimeError("test partition was read; aborting before saving")

    # ---------------- save every candidate as a new, inactive version -----
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    label_mapping = {"class_order": list(CLASS_ORDER), "benign_class": BENIGN_CLASS, "raw_to_class": RAW_TO_CLASS,
                     "excluded_raw_labels": [k for k, v in RAW_TO_CLASS.items() if v is None]}
    saved_versions = {}
    for fs, m in stable_models.items():
        version = f"lensnet-hgb-stable-{fs.lower()}-{DEFAULT_DATASET}-{stamp}"
        cand = results["candidates"][fs]
        params = {**STABLE_PARAMS, "max_iter": cand["selected_iteration"], "random_state": seeds[0]}
        save_model_artifacts(
            models_dir / version, model_version=version, model=m, preprocessor=prepro[fs],
            label_mapping=label_mapping,
            model_config={"estimator": type(m).__name__, "family": "HistGradientBoosting", "params": params,
                          "feature_set": fs, "excluded_by_design": cand["excluded_by_design"],
                          "n_features_in": int(m.n_features_in_), "feature_order": prepro[fs].kept_features},
            metrics={"stage": "S1", "status": "candidate - NOT active; test NOT evaluated",
                     "selection": {"recommended": winner == fs, "winner": winner, "rationale": rationale},
                     "gates": cand["gates"], "selected_iteration": cand["selected_iteration"],
                     "val_select_curve": cand["val_select_curve"],
                     "val_select_seed_macro_f1": cand["val_select_seed_macro_f1"],
                     "val_select": rep[fs]["val_select"], "val_calibrate": rep[fs]["val_calibrate"],
                     "bootstrap_vs_B0": rep[fs]["bootstrap_vs_B0"],
                     "calibration_note": "Raw (uncalibrated) scores; calibration is fitted in S2b."},
            training_metadata={"model_version": version, "trained_utc": datetime.now(timezone.utc).isoformat(
                                   timespec="seconds"),
                               "dataset": {"version": DEFAULT_DATASET,
                                           "val_halves": json.loads((_dataset_dir() / "splits" /
                                                                     "val_halves_v1.json").read_text())},
                               "trained_on": "train partition only", "protocol": "docs/S1_PROTOCOL.md",
                               "protocol_sha256": protocol_sha, "environment": _environment(),
                               **({"smoke_test": "Tiny subsample - NOT a real model."} if smoke else {})},
            extra_files={"selection_log.json": {
                "protocol_sha256": protocol_sha, "rule": "docs/S1_PROTOCOL.md §4",
                "partitions_read_before_selection": read, "access_record": selection_access,
                "inputs": sel_input, "winner": winner, "rationale": rationale}})
        saved_versions[fs] = version
        log(f"saved {version} (inactive)")
    results["saved_versions"] = saved_versions
    if _active_snapshot(MODELS_DIR) != active_before:
        raise RuntimeError("models/active.json changed during S1 - this must never happen")
    results["active_json_unchanged"] = True
    results["elapsed_seconds"] = round(time.time() - t0, 1)
    out_meta.mkdir(parents=True, exist_ok=True)
    out = out_meta / ("s1_results.json" if not smoke else "s1_results_smoke.json")
    out.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    log(f"results written to {out}")


def cmd_investigate() -> None:
    """I3 shortcut dependence, I5 leakage / capture artefacts, I6 redundant inputs (train + val only)."""
    t0 = time.time()
    names = _feature_names()
    reset_access_record()
    res: dict = {"protocol_sha256": sha256_file(PROTOCOL_DOC)}
    Xtr_raw, ytr = load_partition("train")
    Xs_raw, ys = load_partition("val_select")
    Xv_raw, yv = load_partition("val")
    rows_tr = load_partition_rows("train", columns=["source_file", "raw_label", "source_row"])
    rows_v = load_partition_rows("val", columns=["source_file", "raw_label", "source_row"])
    port = names.index("Destination Port")

    # I3a/b single feature-group models
    res["I3_single_group_models"] = {}
    for gid, keep in (("port_only", ["Destination Port"]),
                      ("tcp_window_only", ["Init_Win_bytes_forward", "Init_Win_bytes_backward",
                                           "min_seg_size_forward"])):
        pp = FeaturePreprocessor().fit(Xtr_raw, names, exclude=[n for n in names if n not in keep])
        m = HistGradientBoostingClassifier(**STABLE_PARAMS, max_iter=100, random_state=42).fit(
            pp.transform(Xtr_raw), ytr)
        pred = m.predict(pp.transform(Xs_raw))
        cm = cm_counts(ys, pred, K)
        res["I3_single_group_models"][gid] = {
            "features": keep, **summary_from_cm(cm),
            "recall_by_class": {CLASS_ORDER[c]: float(cm[c, c] / cm[c].sum()) for c in range(K)}}
        log(f"I3 {gid}: val_select macro-F1 {res['I3_single_group_models'][gid]['macro_f1']:.4f}")
    # I3c port concentration
    conc = {}
    for part, X, y in (("train", Xtr_raw, ytr), ("val", Xv_raw, yv)):
        conc[part] = {}
        for c in range(K):
            p = pd.Series(X[y == c, port].astype(np.int64)).value_counts()
            conc[part][CLASS_ORDER[c]] = {"distinct_ports": int(len(p)),
                                          "top_ports": {int(k): round(float(v / p.sum()), 4) for k, v in p.head(3).items()}}
    res["I3_port_concentration"] = conc

    # I6 exact duplicate columns among the 69 model inputs (train)
    pp69 = FeaturePreprocessor().fit(Xtr_raw, names)
    Xtr69 = pp69.transform(Xtr_raw)
    dup, seen = [], {}
    for jcol, f in enumerate(pp69.kept_features):
        key = Xtr69[:, jcol].tobytes()
        h = hash(key)
        for other in seen.get(h, []):
            if np.array_equal(Xtr69[:, other], Xtr69[:, jcol]):
                dup.append([pp69.kept_features[other], f])
        seen.setdefault(h, []).append(jcol)
    Xv69 = pp69.transform(Xv_raw)
    res["I6_duplicate_columns_train"] = [
        {"pair": d, "also_identical_in_val": bool(np.array_equal(Xv69[:, pp69.kept_features.index(d[0])],
                                                                 Xv69[:, pp69.kept_features.index(d[1])]))}
        for d in dup]
    log(f"I6: {len(dup)} duplicate column pairs")

    # I5a near-duplicate / boundary leakage
    from sklearn.neighbors import NearestNeighbors
    def tf(X):
        return np.sign(X) * np.log1p(np.abs(X))
    Ztr = tf(Xtr69.astype(np.float64)); mu, sd = Ztr.mean(0), Ztr.std(0); sd[sd == 0] = 1
    Ztr = (Ztr - mu) / sd
    Zv = (tf(Xv69.astype(np.float64)) - mu) / sd
    rng = np.random.default_rng(42)
    # reference: up to 50k random train rows per class + the last 5,000 rows of every train group (boundary)
    ref = []
    for c in range(K):
        ref.append(rng.choice(np.flatnonzero(ytr == c), min(50_000, int((ytr == c).sum())), replace=False))
    for _, g in rows_tr.assign(_i=np.arange(len(rows_tr))).groupby(["source_file", "raw_label"], sort=False):
        ref.append(g.sort_values("source_row")["_i"].to_numpy()[-5000:])
    ref = np.unique(np.concatenate(ref))
    nn = NearestNeighbors(n_neighbors=2, algorithm="brute").fit(Ztr[ref])
    pos_in_group = rows_v.assign(_i=np.arange(len(rows_v))).groupby(["source_file", "raw_label"])["source_row"] \
        .rank(pct=True).to_numpy()
    i5 = {"reference_rows": int(len(ref)), "near_identical_threshold": 0.01, "by_class": {}}
    for c in range(K):
        vi = rng.choice(np.flatnonzero(yv == c), min(2000, int((yv == c).sum())), replace=False)
        dv, iv = nn.kneighbors(Zv[vi], n_neighbors=1)
        ti = rng.choice(ref[ytr[ref] == c], min(2000, int((ytr[ref] == c).sum())), replace=False)
        dt, _ = nn.kneighbors(Ztr[ti], n_neighbors=2)       # column 0 is the row itself
        d_v, d_t = dv[:, 0], dt[:, 1]
        near = d_v < 0.01
        boundary = pos_in_group[vi] <= 0.10
        i5["by_class"][CLASS_ORDER[c]] = {
            "val_sampled": int(len(vi)), "median_nn_dist_val_to_train": float(np.median(d_v)),
            "median_nn_dist_train_to_train": float(np.median(d_t)),
            "share_near_identical_val": float(near.mean()),
            "share_near_identical_train_baseline": float((d_t < 0.01).mean()),
            "near_identical_share_first10pct_of_val_block": float(near[boundary].mean()) if boundary.any() else None,
            "near_identical_share_rest_of_val_block": float(near[~boundary].mean()) if (~boundary).any() else None,
            "nn_label_agreement_val": float(np.mean(ytr[ref][iv[:, 0]] == c))}
    res["I5a_near_duplicates"] = i5
    log("I5a done")

    # I5b capture-file identifiability of Benign flows
    ben_tr, ben_v = ytr == 0, yv == 0
    files = sorted(rows_tr["source_file"].unique())
    ftr = pd.Categorical(rows_tr["source_file"][ben_tr], categories=files).codes
    fv = pd.Categorical(rows_v["source_file"][ben_v], categories=files).codes
    m = HistGradientBoostingClassifier(**{**STABLE_PARAMS}, max_iter=100, random_state=42).fit(Xtr69[ben_tr], ftr)
    pf = m.predict(Xv69[ben_v])
    from sklearn.metrics import balanced_accuracy_score
    m2 = HistGradientBoostingClassifier(**{**STABLE_PARAMS}, max_iter=100, random_state=42).fit(
        np.delete(Xtr69[ben_tr], [pp69.kept_features.index(f) for f in SHORTCUTS], axis=1), ftr)
    pf2 = m2.predict(np.delete(Xv69[ben_v], [pp69.kept_features.index(f) for f in SHORTCUTS], axis=1))
    res["I5b_benign_capture_file_identification"] = {
        "files": files, "chance_balanced_accuracy": 1 / len(files),
        "all_69_features": {"accuracy": float(np.mean(pf == fv)), "balanced_accuracy": float(balanced_accuracy_score(fv, pf))},
        "without_shortcut_features": {"accuracy": float(np.mean(pf2 == fv)),
                                      "balanced_accuracy": float(balanced_accuracy_score(fv, pf2))},
        "per_file_recall": {files[i]: float(np.mean(pf[fv == i] == i)) for i in range(len(files)) if (fv == i).any()}}
    log(f"I5b: balanced accuracy {res['I5b_benign_capture_file_identification']['all_69_features']['balanced_accuracy']:.3f}")

    res["partitions_read"] = sorted({a["partition"] for a in partition_access_record()})
    assert "test" not in res["partitions_read"]
    res["elapsed_seconds"] = round(time.time() - t0, 1)
    out = METADATA_DIR / "s1_investigations.json"
    out.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    log(f"written {out}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="LensNet S1 reliability experiments")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split")
    sub.add_parser("investigate")
    tr = sub.add_parser("train")
    tr.add_argument("--smoke", metavar="DIR", type=Path, help="tiny end-to-end run writing only to DIR")
    a = ap.parse_args()
    {"split": cmd_split, "investigate": cmd_investigate}.get(a.cmd, lambda: cmd_train(a.smoke))()
