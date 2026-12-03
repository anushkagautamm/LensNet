"""Phase 2A read-only audit of the Phase 1 implementation.

Checks (nothing is written except the JSON report):
  1. Row-count reconciliation: re-reads the raw CSVs at float64, replays the
     cleaning steps with float64 AND float32 identity, and checks that every
     raw row ends up in exactly one output file.
  2. Feature schema and artefact consistency.
  3. Inference consistency: single-flow path == batch path == reported metrics.
  4. Behaviour on out-of-distribution inputs (closed-set overconfidence).
  5. Permutation importance on validation (which features the model relies on).

    python -m ml.training.phase2a_audit
"""

from __future__ import annotations

import json
import os
import time
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from ml.data_access import load_partition  # noqa: E402
from ml.config import CLASS_ORDER, LABEL_COLUMN, METADATA_DIR, PROCESSED_DIR, RANDOM_SEED  # noqa: E402
from ml.inference.predictor import _VERSION_PATTERN, load_active_predictor  # noqa: E402
from ml.preprocessing.cleaning import conflicting_vector_mask, duplicate_mask, impossible_negative_mask  # noqa: E402
from ml.preprocessing.io import discover_raw_files, iter_raw_chunks, to_numeric_with_report  # noqa: E402
from ml.preprocessing.labels import map_to_class, normalize_raw_label  # noqa: E402
from ml.preprocessing.schema import DUPLICATE_SUFFIX  # noqa: E402

DATA = PROCESSED_DIR / "cicids2017_v1"
OUT = METADATA_DIR / "phase2a_audit.json"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def hash_rows(X: np.ndarray) -> np.ndarray:
    X = X + 0.0
    X[np.isnan(X)] = np.nan
    return pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()


# --------------------------------------------------------------------------
def reconcile() -> dict:
    log("1. reconciliation: re-reading raw CSVs at float64")
    parts, labels = [], []
    for path in discover_raw_files():
        for chunk in iter_raw_chunks(path):
            cols = [c for c in chunk.columns if c != LABEL_COLUMN and DUPLICATE_SUFFIX not in c]
            block = np.column_stack([to_numeric_with_report(chunk[c])[0] for c in cols])
            parts.append(block)
            labels.append(chunk[LABEL_COLUMN].map(normalize_raw_label).to_numpy(dtype=object))
            names = cols
    X64 = np.concatenate(parts)
    del parts
    raw = np.concatenate(labels)
    cls = np.array([c if c is not None else "EXCLUDED" for c in map(map_to_class, raw)], dtype=object)
    n = len(X64)
    res = {"raw_rows": n}

    excl = cls == "EXCLUDED"
    bad, _ = impossible_negative_mask(X64, names)
    res["impossible_rows_total_including_excluded"] = int(bad.sum())
    res["impossible_rows_in_excluded_labels"] = int((bad & excl).sum())
    quarantine = bad & ~excl
    res["quarantined"] = int(quarantine.sum())
    alive = ~excl & ~quarantine

    for name, X in (("float64", X64), ("float32", X64.astype(np.float32).astype(np.float64))):
        h = hash_rows(X)
        idx = np.flatnonzero(alive)
        amb = np.zeros(n, bool)
        amb[idx[conflicting_vector_mask(h[idx], cls[idx])]] = True
        idx2 = np.flatnonzero(alive & ~amb)
        dup = np.zeros(n, bool)
        dup[idx2[duplicate_mask(h[idx2])]] = True
        # What the Phase-1 audit measured: duplicates of (features + raw label) over ALL rows
        audit_style = pd.Series(list(zip(h, raw))).duplicated().sum()
        res[f"identity_{name}"] = {
            "ambiguous_removed": int(amb.sum()),
            "duplicates_removed": int(dup.sum()),
            "final_rows": int((alive & ~amb & ~dup).sum()),
            "audit_style_duplicates_all_rows_with_raw_label": int(audit_style),
        }
        log(f"   {name}: {res[f'identity_{name}']}")

    # Every raw row must appear in exactly one output file.
    ids = []
    for f in ("train_rows.csv", "val_rows.csv", "test_rows.csv", "excluded_labels.csv",
              "quarantine_invalid_values.csv", "removed_ambiguous.csv", "removed_duplicates.csv"):
        r = pd.read_csv(DATA / f, usecols=["row_id"])["row_id"].to_numpy()
        res.setdefault("rows_per_output_file", {})[f] = int(len(r))
        ids.append(r)
    allids = np.concatenate(ids)
    res["output_rows_total"] = int(len(allids))
    res["output_row_ids_unique"] = bool(len(np.unique(allids)) == len(allids))
    res["output_covers_all_raw_rows"] = bool(len(np.unique(allids)) == n and allids.min() == 0 and allids.max() == n - 1)
    ledger = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))["ledger"]
    res["manifest_ledger_removed"] = {s["step"]: s["removed"] for s in ledger[1:]}
    return res


# --------------------------------------------------------------------------
def schema_and_inference(pred) -> dict:
    log("2./3. schema, artefacts and inference consistency")
    res = {}
    man = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    pp, model = pred.preprocessor, pred.model
    res["preprocessor_input_equals_dataset_features"] = pp.input_features == man["feature_names"]
    res["n_input_features"] = len(pp.input_features)
    res["n_model_features"] = int(model.n_features_in_)
    res["kept_equals_model_config_order"] = pp.kept_features == pred.model_config["feature_order"]
    res["class_order"] = pred.class_order
    res["version_regex_accepts_dotdot"] = bool(_VERSION_PATTERN.match(".."))

    X, y = load_partition("test", final_evaluation=True,
                          purpose="phase2a_audit: verify inference reproduces reported test metrics (no tuning)")
    batch = model.predict(pp.transform(X))
    cm = pd.crosstab(pd.Series(y), pd.Series(batch)).reindex(index=range(7), columns=range(7), fill_value=0)
    metrics = json.loads((pred_dir(pred) / "metrics.json").read_text(encoding="utf-8"))
    reported = metrics["test"]["HistGradientBoosting"]["confusion_matrix"]["rows_true_cols_pred"]
    res["batch_confusion_matches_reported_metrics"] = cm.to_numpy().tolist() == reported
    rng = np.random.default_rng(RANDOM_SEED)
    rows = rng.choice(len(X), 2000, replace=False)
    single = [CLASS_ORDER.index(pred.predict(dict(zip(pp.input_features, X[i].tolist())))["predicted_class"])
              for i in rows]
    res["single_flow_equals_batch_on_2000_rows"] = bool(np.array_equal(single, batch[rows]))
    return res


def pred_dir(pred):
    from ml.config import MODELS_DIR
    return MODELS_DIR / pred.model_version


# --------------------------------------------------------------------------
def out_of_distribution(pred) -> dict:
    log("4. out-of-distribution behaviour")
    pp, model = pred.preprocessor, pred.model
    Xtr, ytr = load_partition("train")
    rng = np.random.default_rng(RANDOM_SEED)
    Xk = pp.transform(Xtr[rng.choice(len(Xtr), 50000, replace=False)])
    lo, hi = np.percentile(Xk, 1, axis=0), np.percentile(Xk, 99, axis=0)
    ben = Xtr[ytr == 0][:5000]

    def scale(X, k):  # scale non-negative values only, keep the -1 sentinels valid
        return np.where(X >= 0, X * k, X)

    probes = {
        "uniform_random_within_1st_99th_percentile": rng.uniform(lo, hi, size=(5000, len(lo))).astype(np.float32),
        "benign_flows_nonneg_features_x10": pp.transform(scale(ben, 10)),
        "benign_flows_nonneg_features_x100": pp.transform(scale(ben, 100)),
        "all_zero_vector": np.zeros((1, len(lo)), dtype=np.float32),
    }
    res = {}
    for name, Xp in probes.items():
        p = model.predict_proba(Xp)
        top = p.max(1)
        res[name] = {
            "n": int(len(Xp)),
            "predicted_class_share": {CLASS_ORDER[k]: round(float(v), 4) for k, v in
                                      pd.Series(p.argmax(1)).value_counts(normalize=True).items()},
            "share_top_score_above_0.99": round(float((top > 0.99).mean()), 4),
            "median_top_score": round(float(np.median(top)), 5),
        }
    Xt = pp.transform(load_partition("test", final_evaluation=True,
                                     purpose="phase2a_audit: score-saturation reference (no tuning)")[0][:20000])
    res["reference_real_test_flows_share_top_score_above_0.99"] = round(float((model.predict_proba(Xt).max(1) > 0.99).mean()), 4)
    return res


def permutation_importance(pred) -> dict:
    log("5. permutation importance (validation subsample)")
    pp, model = pred.preprocessor, pred.model
    X, y = load_partition("val")
    rng = np.random.default_rng(RANDOM_SEED)
    keep = np.concatenate([rng.choice(np.flatnonzero(y == c), min(8000, (y == c).sum()), replace=False) for c in range(7)])
    Xs, ys = pp.transform(X[keep]), y[keep]
    base = f1_score(ys, model.predict(Xs), average="macro")
    drops = {}
    for j, name in enumerate(pp.kept_features):
        vals = []
        for r in range(3):
            Xp = Xs.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            vals.append(base - f1_score(ys, model.predict(Xp), average="macro"))
        drops[name] = float(np.mean(vals))
    ranked = sorted(drops.items(), key=lambda kv: -kv[1])
    return {"baseline_macro_f1_balanced_subsample": round(float(base), 4),
            "top15": [(k, round(v, 4)) for k, v in ranked[:15]],
            "destination_port_rank": [k for k, _ in ranked].index("Destination Port") + 1,
            "destination_port_drop": round(drops["Destination Port"], 4),
            "features_with_zero_effect": [k for k, v in ranked if abs(v) < 1e-4]}


def main():
    pred = load_active_predictor()
    out = {"reconciliation": reconcile()}
    out["schema_and_inference"] = schema_and_inference(pred)
    out["out_of_distribution"] = out_of_distribution(pred)
    out["permutation_importance"] = permutation_importance(pred)
    OUT.write_text(json.dumps(out, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    log(f"written {OUT}")


if __name__ == "__main__":
    main()
