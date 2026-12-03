"""Model Reliability Review (post-Phase-1 diagnosis). Read-only.

Investigates Bot detection, validation->test drift and RF-vs-HGB reliability.
HGB stability experiments are a separate command because they take ~30 min.

Rules followed here:
* Original data and saved model artefacts are only read, never written.
* Nothing is tuned on the test partition. Test data is used for *diagnosis*
  of the already-reported results only (error analysis, distribution checks,
  bootstrap confidence intervals of the existing test metrics).
* Any experiment that compares configurations uses validation data only.

    python -m ml.training.reliability_review analyse     # Bot, drift, selection
    python -m ml.training.reliability_review hgb         # HGB stability (validation)
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.metrics import f1_score, log_loss, roc_auc_score  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

from ml.config import CLASS_ORDER, METADATA_DIR, MODELS_DIR, PROCESSED_DIR, RANDOM_SEED  # noqa: E402
from ml.inference.predictor import load_active_predictor  # noqa: E402
from ml.training.metrics import evaluate  # noqa: E402
from ml.training.train import RF_BASE  # noqa: E402

DATA = PROCESSED_DIR / "cicids2017_v1"
OUT_ANALYSIS = METADATA_DIR / "reliability_review_analysis.json"
OUT_HGB = METADATA_DIR / "reliability_review_hgb_stability.json"
BOT, BENIGN, DOS = CLASS_ORDER.index("Bot"), CLASS_ORDER.index("Benign"), CLASS_ORDER.index("DoS")
PARTS = ("train", "val", "test")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load(partitions=PARTS):
    parts = {}
    from ml.data_access import load_partition, load_partition_rows
    for p in partitions:
        lock = dict(final_evaluation=True,
                    purpose="reliability_review: diagnosis of already-reported Phase 1 test results "
                            "(no tuning)") if p == "test" else {}
        X, y = load_partition(p, **lock)
        meta = load_partition_rows(p, columns=["source_file", "source_row", "raw_label"], **lock)
        parts[p] = {"X": X, "y": y, "meta": meta}
    return parts


def slog(X):
    """Signed log1p: makes heavy-tailed flow features comparable for distances."""
    return np.sign(X) * np.log1p(np.abs(X))


def macro_f1(y, p):
    return float(f1_score(y, p, labels=list(range(len(CLASS_ORDER))), average="macro", zero_division=0))


def ks_table(A, B, names, top=10):
    rows = []
    for j, n in enumerate(names):
        a, b = A[:, j], B[:, j]
        if np.all(a == a[0]) and np.all(b == b[0]) and a[0] == b[0]:
            continue
        stat = ks_2samp(a, b).statistic
        rows.append({"feature": n, "ks": round(float(stat), 3),
                     "median_a": float(np.median(a)), "median_b": float(np.median(b))})
    return sorted(rows, key=lambda r: -r["ks"])[:top]


def sample(idx, n, rng):
    return idx if len(idx) <= n else np.sort(rng.choice(idx, n, replace=False))


# =========================================================================
def analyse():
    rng = np.random.default_rng(RANDOM_SEED)
    pred = load_active_predictor()  # verifies artefact hashes; read-only
    pp, hgb = pred.preprocessor, pred.model
    names_in, names = pp.input_features, pp.kept_features
    port = names_in.index("Destination Port")
    parts = load()
    Xt = {p: pp.transform(parts[p]["X"]) for p in PARTS}

    log("re-training RandomForest with the Phase-1 configuration (in memory only)")
    rf_cfg = {**RF_BASE, "min_samples_leaf": 1}
    rf = RandomForestClassifier(**rf_cfg).fit(Xt["train"], parts["train"]["y"])
    models = {"RandomForest": rf, "HistGradientBoosting": hgb}
    proba = {m: {p: mdl.predict_proba(Xt[p]) for p in ("val", "test")} for m, mdl in models.items()}
    predcls = {m: {p: proba[m][p].argmax(1) for p in proba[m]} for m in models}
    out = {"rf_reproduction": {
        "val_macro_f1": macro_f1(parts["val"]["y"], predcls["RandomForest"]["val"]),
        "phase1_reported": 0.9165}}
    log(f"RF reproduction val macro-F1 {out['rf_reproduction']['val_macro_f1']:.4f} (Phase 1: 0.9165)")

    # ---------------------------------------------------------------- Bot --
    log("Bot analysis")
    bot = {}
    for p in PARTS:
        X, y, meta = parts[p]["X"], parts[p]["y"], parts[p]["meta"]
        is_bot, is8080 = y == BOT, X[:, port] == 8080
        bot[p] = {
            "bot_flows": int(is_bot.sum()),
            "bot_to_8080": int((is_bot & is8080).sum()),
            "bot_other_ports": int((is_bot & ~is8080).sum()),
            "benign_to_8080": int(((y == BENIGN) & is8080).sum()),
            "benign_to_8080_by_file": meta.source_file[(y == BENIGN) & is8080].value_counts().to_dict(),
            "bot_other_ports_top": pd.Series(X[is_bot & ~is8080, port].astype(int)).value_counts().head(5).to_dict(),
            "bot_source_row_range": [int(meta.source_row[is_bot].min()), int(meta.source_row[is_bot].max())],
        }
        if p != "train":
            for m in models:
                pc = predcls[m][p]
                bot[p][f"{m}_recall_bot_8080"] = float((pc[is_bot & is8080] == BOT).mean()) if (is_bot & is8080).any() else None
                bot[p][f"{m}_recall_bot_other"] = float((pc[is_bot & ~is8080] == BOT).mean()) if (is_bot & ~is8080).any() else None
                bot[p][f"{m}_benign8080_predicted_bot"] = int((pc[(y == BENIGN) & is8080] == BOT).sum())
                # Ranking ability among port-8080 flows: can P(Bot) separate Bot from Benign at all?
                sel = (is_bot | (y == BENIGN)) & is8080
                bot[p][f"{m}_auc_bot_vs_benign_8080"] = float(roc_auc_score(y[sel] == BOT, proba[m][p][sel, BOT]))
                bot[p][f"{m}_bot8080_median_score_bot"] = float(np.median(proba[m][p][is_bot & is8080, BOT]))

    # Nearest neighbours: train port-8080 flows (Bot + Benign) as reference.
    trX, trY = slog(Xt["train"]), parts["train"]["y"]
    ref = ((trY == BOT) | (trY == BENIGN)) & (parts["train"]["X"][:, port] == 8080)
    mu, sd = trX[ref].mean(0), trX[ref].std(0) + 1e-9
    nn = NearestNeighbors(n_neighbors=5).fit((trX[ref] - mu) / sd)
    ref_y = trY[ref]
    nn_res = {}
    for p in ("val", "test"):
        y, X = parts[p]["y"], parts[p]["X"]
        for cls_name, cls in (("Bot", BOT), ("Benign", BENIGN)):
            q = (y == cls) & (X[:, port] == 8080)
            if not q.any():
                continue
            d, i = nn.kneighbors((slog(Xt[p][q]) - mu) / sd)
            nn_res[f"{p}_{cls_name}_8080"] = {
                "n": int(q.sum()),
                "share_majority_neighbours_bot": float(((ref_y[i] == BOT).mean(1) > 0.5).mean()),
                "median_distance_nearest": float(np.median(d[:, 0])),
            }
    bot["nearest_neighbours_vs_train_8080"] = nn_res

    # Feature drift of Bot-8080 flows across partitions.
    def bot8080(p):
        X, y = Xt[p], parts[p]["y"]
        return X[(y == BOT) & (parts[p]["X"][:, port] == 8080)]
    bot["feature_drift_bot8080_train_vs_test"] = ks_table(bot8080("train"), bot8080("test"), names)
    bot["feature_drift_bot8080_train_vs_val"] = ks_table(bot8080("train"), bot8080("val"), names, top=5)
    ben8080 = Xt["train"][(trY == BENIGN) & (parts["train"]["X"][:, port] == 8080)]
    bot["train_bot8080_vs_train_benign8080"] = ks_table(bot8080("train"), ben8080, names, top=8)
    bot["test_bot8080_vs_train_benign8080"] = ks_table(bot8080("test"), ben8080, names, top=5)
    out["bot"] = bot

    # -------------------------------------------------------------- drift --
    log("drift analysis")
    drift = {"per_class_f1": {}, "macro_f1_drop_contribution": {}}
    for m in models:
        yv, yt = parts["val"]["y"], parts["test"]["y"]
        ev, et = evaluate(yv, predcls[m]["val"], CLASS_ORDER), evaluate(yt, predcls[m]["test"], CLASS_ORDER)
        drift["per_class_f1"][m] = {c: {"val": round(ev["per_class"][c]["f1"], 4), "test": round(et["per_class"][c]["f1"], 4)}
                                    for c in CLASS_ORDER}
        drift["macro_f1_drop_contribution"][m] = {
            c: round((ev["per_class"][c]["f1"] - et["per_class"][c]["f1"]) / len(CLASS_ORDER), 4) for c in CLASS_ORDER}
        drift["macro_f1_drop_contribution"][m]["total"] = round(ev["macro_f1"] - et["macro_f1"], 4)

    # Errors by raw label (val vs test)
    by_raw = {}
    for p in ("val", "test"):
        meta, y = parts[p]["meta"], parts[p]["y"]
        for m in models:
            pc = np.array(CLASS_ORDER)[predcls[m][p]]
            df = pd.DataFrame({"raw": meta.raw_label, "true": np.array(CLASS_ORDER)[y], "pred": pc})
            df = df[df.true != "Benign"]
            by_raw.setdefault(m, {})[p] = {
                r: {"n": int(len(g)), "recall": round(float((g.pred == g.true).mean()), 4),
                    "errors": g.pred[g.pred != g.true].value_counts().to_dict()}
                for r, g in df.groupby("raw")}
    drift["attack_recall_by_raw_label"] = by_raw

    # Where in the session do test DoS Hulk errors occur?
    meta_t, yt = parts["test"]["meta"], parts["test"]["y"]
    hulk = np.flatnonzero((meta_t.raw_label == "DoS Hulk").to_numpy())
    order = hulk[np.argsort(meta_t.source_row.to_numpy()[hulk])]
    deciles = np.array_split(order, 10)
    drift["hulk_test_error_rate_by_position_decile"] = {
        m: [round(float((predcls[m]["test"][d] != DOS).mean()), 4) for d in deciles] for m in models}
    hulk_v = np.flatnonzero((parts["val"]["meta"].raw_label == "DoS Hulk").to_numpy())
    wrong = hulk[predcls["HistGradientBoosting"]["test"][hulk] != DOS]
    right = hulk[predcls["HistGradientBoosting"]["test"][hulk] == DOS]
    drift["hulk_misclassified_vs_correct_test"] = ks_table(Xt["test"][wrong], Xt["test"][right], names, top=8)
    drift["hulk_test_vs_val_features"] = ks_table(Xt["val"][sample(hulk_v, 20000, rng)], Xt["test"][sample(hulk, 20000, rng)], names, top=8)
    ps_tr = np.flatnonzero(parts["train"]["y"] == CLASS_ORDER.index("PortScan"))
    wrong_ps = hulk[predcls["HistGradientBoosting"]["test"][hulk] == CLASS_ORDER.index("PortScan")]
    drift["hulk_predicted_portscan_vs_train_portscan"] = ks_table(Xt["test"][wrong_ps], Xt["train"][sample(ps_tr, 20000, rng)], names, top=6)

    # Class-wise feature drift val vs test (subsampled)
    cls_drift = {}
    for ci, c in enumerate(CLASS_ORDER):
        iv = sample(np.flatnonzero(parts["val"]["y"] == ci), 20000, rng)
        it = sample(np.flatnonzero(parts["test"]["y"] == ci), 20000, rng)
        tbl = ks_table(Xt["val"][iv], Xt["test"][it], names, top=3)
        cls_drift[c] = {"max_ks": tbl[0]["ks"] if tbl else 0, "top_features": tbl}
    drift["val_vs_test_feature_drift_by_class"] = cls_drift
    out["drift"] = drift

    # ---------------------------------------------------------- selection --
    log("selection analysis")
    sel = {}
    yv = parts["val"]["y"]
    attack_v = yv != BENIGN
    thresholds = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    for m in models:
        score = 1 - proba[m]["val"][:, BENIGN]  # "attack score" = 1 - P(Benign)
        curve = []
        for t in thresholds:
            alert = score >= t
            curve.append({"threshold": t,
                          "missed_attacks": int((attack_v & ~alert).sum()),
                          "false_alarms": int((~attack_v & alert).sum())})
        sel.setdefault("validation_alert_curve", {})[m] = curve
        sel.setdefault("validation_attack_auc", {})[m] = float(roc_auc_score(attack_v, score))
    # Attack recall of each model at equal validation false-alarm budgets
    budgets = {}
    for fa in (10, 30, 50, 100, 300):
        row = {}
        for m in models:
            score = 1 - proba[m]["val"][:, BENIGN]
            ben = np.sort(score[~attack_v])[::-1]
            thr = ben[fa - 1] if fa <= len(ben) else 0
            alert = score > thr
            row[m] = {"false_alarms": int((~attack_v & alert).sum()), "missed_attacks": int((attack_v & ~alert).sum())}
        budgets[f"val_false_alarm_budget_{fa}"] = row
    sel["validation_missed_attacks_at_equal_false_alarms"] = budgets

    # Bootstrap CIs for the EXISTING default-threshold test results (no tuning).
    yt = parts["test"]["y"]
    n = len(yt)
    boots = {"macro_f1_diff_rf_minus_hgb": [], "missed_diff_rf_minus_hgb": [], "false_alarm_diff_rf_minus_hgb": []}
    prf, phg = predcls["RandomForest"]["test"], predcls["HistGradientBoosting"]["test"]
    brng = np.random.default_rng(RANDOM_SEED)
    for _ in range(300):
        i = brng.integers(0, n, n)
        a, b, yy = prf[i], phg[i], yt[i]
        boots["macro_f1_diff_rf_minus_hgb"].append(macro_f1(yy, a) - macro_f1(yy, b))
        atk = yy != BENIGN
        boots["missed_diff_rf_minus_hgb"].append(int((atk & (a == BENIGN)).sum()) - int((atk & (b == BENIGN)).sum()))
        boots["false_alarm_diff_rf_minus_hgb"].append(int((~atk & (a != BENIGN)).sum()) - int((~atk & (b != BENIGN)).sum()))
    sel["test_bootstrap_95ci"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boots.items()}
    sel["test_bootstrap_note"] = "300 bootstrap resamples of the existing test predictions; describes uncertainty only."
    # Excluding Bot (which both models miss entirely) from macro-F1
    for p in ("val", "test"):
        y = parts[p]["y"]
        for m in models:
            labs = [i for i in range(len(CLASS_ORDER)) if i != BOT]
            sel.setdefault("macro_f1_without_bot", {}).setdefault(m, {})[p] = round(float(
                f1_score(y, predcls[m][p], labels=labs, average="macro", zero_division=0)), 4)
    out["selection"] = sel

    OUT_ANALYSIS.write_text(json.dumps(out, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                            encoding="utf-8")
    log(f"written {OUT_ANALYSIS}")


# =========================================================================
HGB_EXPERIMENTS = {
    "baseline_lr0.1_l2_0": dict(learning_rate=0.1, l2_regularization=0.0, class_weight="balanced"),
    "lr0.1_l2_1": dict(learning_rate=0.1, l2_regularization=1.0, class_weight="balanced"),
    "lr0.05_l2_1": dict(learning_rate=0.05, l2_regularization=1.0, class_weight="balanced"),
    "lr0.1_l2_0_no_class_weight": dict(learning_rate=0.1, l2_regularization=0.0, class_weight=None),
}


def hgb_stability():
    """Track validation (and a training subsample's) loss per iteration. Validation only."""
    pred = load_active_predictor()
    pp = pred.preprocessor
    parts = load(("train", "val"))  # the test partition is never loaded here
    Xtr, ytr = pp.transform(parts["train"]["X"]), parts["train"]["y"]
    Xva, yva = pp.transform(parts["val"]["X"]), parts["val"]["y"]
    rng = np.random.default_rng(RANDOM_SEED)
    sub = np.sort(rng.choice(len(ytr), 200_000, replace=False))
    counts = np.bincount(ytr, minlength=len(CLASS_ORDER))
    w_bal = (len(ytr) / (len(CLASS_ORDER) * counts))
    out = {"class_weights_balanced": dict(zip(CLASS_ORDER, np.round(w_bal, 3).tolist())), "experiments": {}}
    only = sys.argv[2:] or list(HGB_EXPERIMENTS)
    for name in only:
        cfg = dict(max_iter=150, max_leaf_nodes=63, early_stopping=False, random_state=RANDOM_SEED,
                   **HGB_EXPERIMENTS[name])
        log(f"HGB {name}")
        t = time.time()
        model = HistGradientBoostingClassifier(**cfg).fit(Xtr, ytr)
        fit_s = time.time() - t
        res = {"config": cfg, "fit_seconds": round(fit_s, 1), "iterations": {}}
        sw = w_bal[ytr[sub]] if cfg["class_weight"] == "balanced" else None
        stages_tr = model.staged_predict_proba(Xtr[sub])
        stages_va = model.staged_predict_proba(Xva)
        stages_raw = model._staged_raw_predict(Xva)
        for it, (ptr, pva, raw) in enumerate(zip(stages_tr, stages_va, stages_raw), start=1):
            if it % 5 and it != 1:
                continue
            leaves = np.concatenate([pr.nodes["value"][pr.nodes["is_leaf"].astype(bool)]
                                     for pr in model._predictors[it - 1]])
            res["iterations"][it] = {
                "train_sub_weighted_logloss": round(float(log_loss(ytr[sub], np.clip(ptr, 1e-15, 1),
                                                                   sample_weight=sw, labels=range(7))), 5),
                "val_logloss": round(float(log_loss(yva, np.clip(pva, 1e-15, 1), labels=range(7))), 5),
                "val_macro_f1": round(macro_f1(yva, pva.argmax(1)), 4),
                "val_bot_f1": round(float(f1_score(yva == BOT, pva.argmax(1) == BOT, zero_division=0)), 4),
                "val_max_abs_raw_score": round(float(np.abs(raw).max()), 2),
                "max_abs_leaf_value_this_iteration": round(float(np.abs(leaves).max()), 3),
            }
        best = max(res["iterations"], key=lambda k: res["iterations"][k]["val_macro_f1"])
        res["best_iteration"] = best
        res["best_val_macro_f1"] = res["iterations"][best]["val_macro_f1"]
        res["final_val_macro_f1"] = res["iterations"][max(res["iterations"])]["val_macro_f1"]
        out["experiments"][name] = res
        log(f"  best it {best} F1 {res['best_val_macro_f1']} final {res['final_val_macro_f1']} ({fit_s:.0f}s)")
        prev = json.loads(OUT_HGB.read_text(encoding="utf-8")) if OUT_HGB.exists() else {"experiments": {}}
        prev["class_weights_balanced"] = out["class_weights_balanced"]
        prev["experiments"][name] = res
        OUT_HGB.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    log(f"written {OUT_HGB}")


if __name__ == "__main__":
    {"analyse": analyse, "hgb": hgb_stability}[sys.argv[1]]()
