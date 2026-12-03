"""Train, tune (validation only), compare and export LensNet candidate models.

Candidates (decision D6):
  * RandomForestClassifier
  * HistGradientBoostingClassifier
Both use class_weight="balanced". Light tuning is done on the validation
partition only. The primary model is chosen on validation macro-F1; the test
partition is evaluated once at the end for the final reported numbers.

This module is only ever run explicitly:

    python -m ml.training.train

Nothing here runs when the inference module is imported.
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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from ml.artifacts import save_model_artifacts, set_active_version  # noqa: E402
from ml.config import BENIGN_CLASS, CLASS_ORDER, MODELS_DIR, PROCESSED_DIR, RANDOM_SEED, RAW_TO_CLASS  # noqa: E402
from ml.preprocessing.build_dataset import DATASET_VERSION  # noqa: E402
from ml.preprocessing.transform import FeaturePreprocessor, InvalidFeatureVectorError  # noqa: E402
from ml.training.metrics import evaluate, format_summary  # noqa: E402

N_JOBS = max(1, (os.cpu_count() or 2))
TIE_MARGIN = 0.005  # macro-F1 difference treated as a tie (0.5 percentage points)

RF_BASE = dict(n_estimators=100, max_features="sqrt", max_samples=0.3, bootstrap=True,
               class_weight="balanced", n_jobs=N_JOBS, random_state=RANDOM_SEED)
RF_GRID = [{"min_samples_leaf": 1}, {"min_samples_leaf": 5}]

HGB_BASE = dict(learning_rate=0.1, max_iter=200, early_stopping=False,
                class_weight="balanced", random_state=RANDOM_SEED)
HGB_GRID = [{"max_leaf_nodes": 31}, {"max_leaf_nodes": 63}]
HGB_STAGE_STEP = 10  # evaluate validation macro-F1 every N boosting iterations


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def load_partition(data_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Train/val load freely; test goes through the logged lock in ml.data_access."""
    from ml.data_access import load_partition as _load
    if name == "test":
        return _load("test", final_evaluation=True, dataset=data_dir.name, processed_dir=data_dir.parent,
                     purpose="ml.training.train: final test evaluation of both candidates after "
                             "selection on validation")
    return _load(name, dataset=data_dir.name, processed_dir=data_dir.parent)


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=list(range(len(CLASS_ORDER))), average="macro", zero_division=0))


# --------------------------------------------------------------------------
def tune_random_forest(Xtr, ytr, Xva, yva) -> tuple[RandomForestClassifier, dict, list]:
    trials, best = [], None
    for params in RF_GRID:
        cfg = {**RF_BASE, **params}
        log(f"RF fit {params}")
        t = time.time()
        model = RandomForestClassifier(**cfg).fit(Xtr, ytr)
        fit_s = time.time() - t
        f1 = macro_f1(yva, model.predict(Xva))
        trials.append({"params": params, "val_macro_f1": f1, "fit_seconds": round(fit_s, 1)})
        log(f"  val macro-F1 {f1:.4f} ({fit_s:.0f}s)")
        if best is None or f1 > best[1]:
            best = (model, f1, cfg)
        else:
            del model
    return best[0], best[2], trials


def tune_hist_gb(Xtr, ytr, Xva, yva) -> tuple[HistGradientBoostingClassifier, dict, list]:
    trials, best = [], None
    for params in HGB_GRID:
        cfg = {**HGB_BASE, **params}
        log(f"HGB fit {params}")
        t = time.time()
        model = HistGradientBoostingClassifier(**cfg).fit(Xtr, ytr)
        fit_s = time.time() - t
        curve = {}
        for i, pred in enumerate(model.staged_predict(Xva), start=1):
            if i % HGB_STAGE_STEP == 0 or i == model.n_iter_:
                curve[i] = macro_f1(yva, pred)
        best_iter = max(curve, key=curve.get)
        trials.append({"params": params, "val_macro_f1_by_iteration": curve, "best_iteration": best_iter,
                       "val_macro_f1": curve[best_iter], "fit_seconds": round(fit_s, 1)})
        log(f"  best iteration {best_iter} val macro-F1 {curve[best_iter]:.4f} ({fit_s:.0f}s)")
        if best is None or curve[best_iter] > best[1]:
            best = (model, curve[best_iter], {**cfg, "max_iter": best_iter}, model.n_iter_)
        else:
            del model
    model, _, cfg, n_iter = best
    if cfg["max_iter"] < n_iter:
        log(f"HGB refit with max_iter={cfg['max_iter']} (selected on validation)")
        model = HistGradientBoostingClassifier(**cfg).fit(Xtr, ytr)
    return model, cfg, trials


# --------------------------------------------------------------------------
def select_primary(val: dict) -> tuple[str, str]:
    """Choose the primary model from *validation* metrics (never test)."""
    a, b = "RandomForest", "HistGradientBoosting"
    fa, fb = val[a]["macro_f1"], val[b]["macro_f1"]
    if abs(fa - fb) > TIE_MARGIN:
        winner = a if fa > fb else b
        return winner, (f"{winner} has higher validation macro-F1 "
                        f"({max(fa, fb):.4f} vs {min(fa, fb):.4f}; difference > {TIE_MARGIN}).")
    votes = {a: 0, b: 0}
    notes = []
    for label, key, higher in (("attack detection recall", "attack_detection_recall", True),
                               ("benign false-positive rate", "benign_false_positive_rate", False)):
        va, vb = val[a]["binary_view"][key], val[b]["binary_view"][key]
        w = (a if va > vb else b) if higher else (a if va < vb else b)
        votes[w] += 1
        notes.append(f"{label}: {a} {va:.5f} vs {b} {vb:.5f} -> {w}")
    ra = np.mean([val[a]["per_class"][c]["f1"] for c in ("Bot", "WebAttack")])
    rb = np.mean([val[b]["per_class"][c]["f1"] for c in ("Bot", "WebAttack")])
    w = a if ra > rb else b
    votes[w] += 1
    notes.append(f"mean Bot/WebAttack F1: {a} {ra:.4f} vs {b} {rb:.4f} -> {w}")
    winner = max(votes, key=votes.get)
    return winner, (f"Validation macro-F1 within {TIE_MARGIN} ({fa:.4f} vs {fb:.4f}); tie broken by "
                    f"security criteria ({'; '.join(notes)}).")


def measure_latency(model, pp: FeaturePreprocessor, X_raw: np.ndarray) -> dict:
    single = []
    for i in range(200):
        row = X_raw[i:i + 1]
        t = time.perf_counter()
        model.predict_proba(pp.transform(row))
        single.append((time.perf_counter() - t) * 1000)
    batch = X_raw[:10_000]
    t = time.perf_counter()
    model.predict_proba(pp.transform(batch))
    bt = time.perf_counter() - t
    return {"single_flow_ms_median": float(np.median(single)), "single_flow_ms_p95": float(np.percentile(single, 95)),
            "batch_10000_seconds": round(bt, 3), "batch_flows_per_second": round(len(batch) / bt)}


def probe_excluded(model, pp: FeaturePreprocessor, data_dir: Path) -> dict:
    """What does the model say about out-of-scope Infiltration/Heartbleed flows?

    For transparency only - this is NOT a detection claim.
    """
    with np.load(data_dir / "excluded_labels.npz", allow_pickle=False) as d:
        X = d["X"]
    meta = pd.read_csv(data_dir / "excluded_labels.csv")
    out = {}
    for label in sorted(meta["raw_label"].unique()):
        rows = np.flatnonzero(meta["raw_label"].to_numpy() == label)
        preds, rejected = [], 0
        for r in rows:
            try:
                preds.append(CLASS_ORDER[int(model.predict(pp.transform(X[r:r + 1]))[0])])
            except InvalidFeatureVectorError:
                rejected += 1
        out[label] = {"rows": int(len(rows)), "rejected_invalid": rejected,
                      "predicted_as": pd.Series(preds, dtype=object).value_counts().to_dict()}
    return out


# --------------------------------------------------------------------------
def _smoke_settings(out_root: Path) -> Path:
    """Tiny, fast configuration used only to check the code path end-to-end."""
    global RF_BASE, RF_GRID, HGB_BASE, HGB_GRID
    RF_BASE = {**RF_BASE, "n_estimators": 5}
    RF_GRID = RF_GRID[:1]
    HGB_BASE = {**HGB_BASE, "max_iter": 20}
    HGB_GRID = HGB_GRID[:1]
    return out_root


def _subsample(X, y, n, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):  # keep every class present
        idx = np.flatnonzero(y == c)
        keep.append(rng.choice(idx, size=min(len(idx), max(n // len(np.unique(y)), 50)), replace=False))
    keep = np.sort(np.concatenate(keep))
    return X[keep], y[keep]


def main(smoke_dir: Path | None = None) -> None:
    t_start = time.time()
    models_dir = MODELS_DIR if smoke_dir is None else _smoke_settings(smoke_dir)
    data_dir = PROCESSED_DIR / DATASET_VERSION
    dataset_manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if not dataset_manifest["validation"]["no_overlap"]:
        raise RuntimeError("Dataset split validation failed; refusing to train")
    feature_names = dataset_manifest["feature_names"]

    log("loading partitions")
    Xtr_raw, ytr = load_partition(data_dir, "train")
    Xva_raw, yva = load_partition(data_dir, "val")
    Xte_raw, yte = load_partition(data_dir, "test")
    if smoke_dir is not None:
        Xtr_raw, ytr = _subsample(Xtr_raw, ytr, 30_000)
        Xva_raw, yva = _subsample(Xva_raw, yva, 10_000)
        Xte_raw, yte = _subsample(Xte_raw, yte, 10_000)

    log("fitting preprocessor on TRAIN only")
    pp = FeaturePreprocessor().fit(Xtr_raw, feature_names)
    log(f"  kept {len(pp.kept_features)} features, dropped constant: {pp.dropped_constant}")
    Xtr, Xva = pp.transform(Xtr_raw), pp.transform(Xva_raw)
    del Xtr_raw

    rf, rf_cfg, rf_trials = tune_random_forest(Xtr, ytr, Xva, yva)
    hgb, hgb_cfg, hgb_trials = tune_hist_gb(Xtr, ytr, Xva, yva)
    models = {"RandomForest": (rf, rf_cfg), "HistGradientBoosting": (hgb, hgb_cfg)}

    log("validation evaluation")
    val = {n: evaluate(yva, m.predict(Xva), CLASS_ORDER) for n, (m, _) in models.items()}
    for n, mtr in val.items():
        print(format_summary(mtr, f"{n} - validation"))
    primary, rationale = select_primary(val)
    log(f"primary model: {primary}. {rationale}")

    log("final test evaluation (both candidates, once)")
    Xte = pp.transform(Xte_raw)
    test = {n: evaluate(yte, m.predict(Xte), CLASS_ORDER) for n, (m, _) in models.items()}
    for n, mtr in test.items():
        print(format_summary(mtr, f"{n} - TEST"))

    latency = {n: measure_latency(m, pp, Xte_raw) for n, (m, _) in models.items()}
    sizes = {}
    for n, (m, _) in models.items():
        models_dir.mkdir(parents=True, exist_ok=True)
        tmp = models_dir / f".size_probe_{n}.joblib"
        joblib.dump(m, tmp, compress=3)
        sizes[n] = tmp.stat().st_size
        tmp.unlink()
    model, cfg = models[primary]
    excluded_probe = probe_excluded(model, pp, data_dir)

    short = {"RandomForest": "rf", "HistGradientBoosting": "hgb"}[primary]
    model_version = f"lensnet-{short}-{DATASET_VERSION}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    metrics = {
        "selection": {"primary_model": primary, "criterion": "validation macro-F1, security tie-break",
                      "rationale": rationale},
        "validation": val,
        "test": test,
        "tuning_trials": {"RandomForest": rf_trials, "HistGradientBoosting": hgb_trials},
        "inference_latency": latency,
        "model_file_bytes_compressed": sizes,
        "excluded_label_probe": excluded_probe,
        "calibration": "Not evaluated. predict_proba outputs are model scores, not calibrated probabilities.",
    }
    training_metadata = {
        "model_version": model_version,
        "trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_seconds_total": round(time.time() - t_start, 1),
        "dataset": {"version": DATASET_VERSION, "raw_files": dataset_manifest["raw_files"],
                    "manifest_created_utc": dataset_manifest["created_utc"],
                    "partitions": dataset_manifest["partitions"],
                    "split_method": dataset_manifest["config"]["split_method"]},
        "trained_on": "train partition only (validation used for tuning/selection, test for final report)",
        "random_seed": RANDOM_SEED,
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "numpy": np.__version__, "scipy": scipy.__version__,
                        "scikit_learn": sklearn.__version__, "pandas": pd.__version__,
                        "joblib": joblib.__version__},
    }
    model_config = {"estimator": type(model).__name__, "family": primary,
                    "params": {k: v for k, v in cfg.items() if k != "n_jobs"},
                    "n_features_in": int(model.n_features_in_),
                    "feature_order": pp.kept_features}
    label_mapping = {"class_order": list(CLASS_ORDER), "benign_class": BENIGN_CLASS,
                     "raw_to_class": RAW_TO_CLASS,
                     "excluded_raw_labels": [k for k, v in RAW_TO_CLASS.items() if v is None]}

    if smoke_dir is not None:
        training_metadata["smoke_test"] = "Tiny subsample and model sizes - NOT a real model."
    out = save_model_artifacts(
        models_dir / model_version, model_version=model_version, model=model, preprocessor=pp,
        label_mapping=label_mapping, model_config=model_config, metrics=metrics,
        training_metadata=training_metadata)
    set_active_version(models_dir, model_version)
    log(f"saved artefacts to {out} and marked as active in {models_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train and export LensNet models.")
    parser.add_argument("--smoke", metavar="DIR", type=Path,
                        help="Run a tiny end-to-end check, writing artefacts to DIR instead of models/")
    args = parser.parse_args()
    main(smoke_dir=args.smoke)
