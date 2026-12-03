"""Phase 2B · S2 experiments (protocol: docs/S2_PROTOCOL.md). Nothing runs on import.

    python -m ml.training.s2_experiments openset       # E2: LOCO open-set study + selection (§2)
    python -m ml.training.s2_experiments uncertainty   # E3: calibration, conformal, tier policy (§3)
    python -m ml.training.s2_experiments bundle        # fit deployed values on val_calibrate, save bundle, overhead
    python -m ml.training.s2_experiments drift         # E4: drift streams and detectors (§4)
    add --smoke DIR to any of them for a tiny end-to-end check that writes only to DIR

Rules enforced here: the test partition is never read; choices use val_select only;
val_calibrate is used for cross-fitted reporting and for fitting deployed values;
models/active.json and existing model directories are never written.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from ml.artifacts import sha256_file  # noqa: E402
from ml.config import CLASS_ORDER, METADATA_DIR, MODELS_DIR  # noqa: E402
from ml.data_access import load_partition, load_partition_rows, partition_access_record, reset_access_record  # noqa: E402
from ml.inference.predictor import load_active_predictor  # noqa: E402
from ml.openset import (SHORTCUT_FEATURES, FeatureSpace, IsolationForestScorer, KNNScorer,  # noqa: E402
                        MahalanobisScorer, auroc, conformal_pvalue_score, energy_score, fpr_at_unknown_recall,
                        msp_score, stratified_reference, threshold_for_rate)
from ml.splits import compute_validation_halves  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
PROTOCOL_DOC = PROJECT / "docs" / "S2_PROTOCOL.md"
S69 = "lensnet-hgb-stable-f69-cicids2017_v1-20261113-225200"
K = len(CLASS_ORDER)
ATTACKS = list(range(1, K))

# ---- pre-registered settings (docs/S2_PROTOCOL.md) ------------------------
LOCO_PARAMS = dict(learning_rate=0.1, l2_regularization=1.0, max_leaf_nodes=63, class_weight="balanced",
                   early_stopping=False, max_iter=70, random_state=42)
REF_PER_CLASS = {0: 50_000, -1: 10_000}
FEATURE_SPACES = {"F69": [], "F65": list(SHORTCUT_FEATURES)}
BASELINES = ("MSP", "ENERGY")
NON_BASELINES = ("KNN1-F69", "KNN1-F65", "KNN10-F69", "KNN10-F65", "MAHA-F69", "MAHA-F65",
                 "IF-F69", "IF-F65", "CP")
TIE_AUROC = 0.005
COST_ORDER = ("MAHA", "IF", "CP", "KNN1", "KNN10")
UNK_RATE = 0.01
BOOT = dict(block=1000, n_boot=1000, seed=42)


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _ascii(o):
    return json.loads(json.dumps(o, default=float))


# ===================================================== pure, tested logic ==
def openset_metrics(score: np.ndarray, unknown: np.ndarray, y: np.ndarray, pred: np.ndarray, tau: float,
                    known_classes: list[int]) -> dict:
    """Metrics 3-7 of protocol §2.3 at threshold ``tau`` (flag = score > tau)."""
    unknown = np.asarray(unknown, bool)
    flagged = np.asarray(score) > tau
    known = ~unknown
    u_n = int(unknown.sum())
    fate = {"flagged_unknown": int(np.sum(flagged & unknown)),
            "alerted_as_other_attack": int(np.sum(~flagged & unknown & (pred != 0))),
            "silent_benign": int(np.sum(~flagged & unknown & (pred == 0)))}
    true_os = np.where(unknown, -1, y)
    pred_os = np.where(flagged, -1, pred)
    labels = list(known_classes) + [-1]
    before = f1_score(y[known], pred[known], labels=known_classes, average="macro", zero_division=0)
    after = f1_score(y[known], np.where(flagged[known], -1, pred[known]), labels=known_classes, average="macro",
                     zero_division=0)
    return {"tau": float(tau), "unknown_recall": float(flagged[unknown].mean()) if u_n else None,
            "unknown_rows": u_n, "fate": fate,
            "silent_miss_rate": fate["silent_benign"] / u_n if u_n else None,
            "known_flag_rate": float(flagged[known].mean()),
            "benign_false_flag_rate": float(flagged[known & (y == 0)].mean()),
            "open_set_macro_f1": float(f1_score(true_os, pred_os, labels=labels, average="macro", zero_division=0)),
            "known_macro_f1_before": float(before), "known_macro_f1_after": float(after),
            "known_macro_f1_drop": float(before - after)}


def threshold_free(score: np.ndarray, unknown: np.ndarray) -> dict:
    return {"auroc": auroc(score[~unknown], score[unknown]),
            "fpr_at_95_unknown_recall": fpr_at_unknown_recall(score[~unknown], score[unknown], 0.95)}


def crossfit_metrics(score, unknown, y, pred, fold_a, fold_b, known_classes) -> dict:
    """Threshold from the known flows of one fold, metrics on the other, both directions."""
    out = {}
    for name, fit, ev in (("A_to_B", fold_a, fold_b), ("B_to_A", fold_b, fold_a)):
        tau = threshold_for_rate(score[fit][~unknown[fit]], UNK_RATE)
        out[name] = openset_metrics(score[ev], unknown[ev], y[ev], pred[ev], tau, known_classes)
    return out


def fast_auroc(score: np.ndarray, positive: np.ndarray) -> float:
    n1 = int(positive.sum())
    n0 = len(score) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bootstrap_mean_auroc_diff(scores_a: list[np.ndarray], scores_b: list[np.ndarray], unknowns: list[np.ndarray],
                              block: int, n_boot: int, seed: int) -> dict:
    """Paired block bootstrap of mean-over-folds AUROC(b) - AUROC(a); same blocks in every fold."""
    n = len(unknowns[0])
    starts = np.arange(0, n, block)
    rng = np.random.default_rng(seed)
    point = float(np.mean([fast_auroc(b, u) - fast_auroc(a, u) for a, b, u in zip(scores_a, scores_b, unknowns)]))
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(len(starts), len(starts), replace=True)
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts[pick]])
        d = [fast_auroc(b[idx], u[idx]) - fast_auroc(a[idx], u[idx]) for a, b, u in zip(scores_a, scores_b, unknowns)]
        diffs.append(np.nanmean(d))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff_b_minus_a": point, "ci95": [float(lo), float(hi)],
            "ci_excludes_0": bool(lo > 0 or hi < 0), "block_rows": block, "n_boot": n_boot, "seed": seed}


def choose_scorer(mean_auroc: dict[str, float]) -> tuple[str, str]:
    """Protocol §2.4(1): best non-baseline mean AUROC; ties within 0.005 -> F65, then cheaper."""
    cands = {k: v for k, v in mean_auroc.items() if k in NON_BASELINES}
    best = max(cands.values())
    tied = [k for k, v in cands.items() if v >= best - TIE_AUROC]

    def key(k):
        # CP has no feature space of its own; it scores with the 69-feature classifier, so it ranks as F69.
        family = k.split("-")[0]
        return (0 if k.endswith("F65") else 1, COST_ORDER.index(family))
    winner = sorted(tied, key=key)[0]
    return winner, (f"best mean val_select AUROC {best:.4f}; tied within {TIE_AUROC}: {sorted(tied)}; "
                    f"tie-break F65 > F69, then cost order {COST_ORDER} -> {winner}")


# ============================================================== loading ==
class Data:
    """S69 predictor, model-input matrices and provenance rows (no test)."""

    def __init__(self, smoke: bool = False):
        reset_access_record()
        self.pred = load_active_predictor()
        if self.pred.model_version != S69:
            raise SystemExit(f"Active model is {self.pred.model_version}, expected {S69}")
        pp = self.pred.preprocessor
        self.names = list(pp.kept_features)
        Xtr, self.ytr = load_partition("train")
        Xs, self.ys = load_partition("val_select")
        Xc, self.yc = load_partition("val_calibrate")
        self.rows_tr = load_partition_rows("train", columns=["source_file"])
        self.rows_s = load_partition_rows("val_select", columns=["source_file", "raw_label", "source_row"])
        self.rows_c = load_partition_rows("val_calibrate", columns=["source_file", "raw_label", "source_row"])
        self.port_idx = pp.input_features.index("Destination Port")
        self.port_tr, self.port_s, self.port_c = Xtr[:, self.port_idx], Xs[:, self.port_idx], Xc[:, self.port_idx]
        if smoke:
            def sub(y, n, seed=0):
                return stratified_reference(y, {0: n, -1: max(n // 10, 30)}, seed=seed)
            i_tr, i_s, i_c = sub(self.ytr, 20000), sub(self.ys, 4000, 1), sub(self.yc, 4000, 2)
            Xtr, self.ytr, self.rows_tr, self.port_tr = Xtr[i_tr], self.ytr[i_tr], self.rows_tr.iloc[i_tr], self.port_tr[i_tr]
            Xs, self.ys, self.rows_s, self.port_s = Xs[i_s], self.ys[i_s], self.rows_s.iloc[i_s], self.port_s[i_s]
            Xc, self.yc, self.rows_c, self.port_c = Xc[i_c], self.yc[i_c], self.rows_c.iloc[i_c], self.port_c[i_c]
            for r in (self.rows_tr, self.rows_s, self.rows_c):
                r.reset_index(drop=True, inplace=True)
        self.Xtr, self.Xs, self.Xc = pp.transform(Xtr), pp.transform(Xs), pp.transform(Xc)
        del Xtr, Xs, Xc
        self.fold_s = compute_validation_halves(self.rows_s)
        self.fold_c = compute_validation_halves(self.rows_c)

    def mask(self, idx, n):
        m = np.zeros(n, bool)
        m[idx] = True
        return m


# ============================================================ E2 openset ==
def _cp_crossfit(proba: np.ndarray, unknown: np.ndarray, folds) -> np.ndarray:
    """CP scorer: each fold's flows scored against the *known* flows of the other fold."""
    a, b = folds
    out = np.empty(len(proba))
    for ev, cal in ((a, b), (b, a)):
        cal_known = cal[~unknown[cal]]
        out[ev] = conformal_pvalue_score(proba[ev], proba[cal_known])
    return out


def _distance_scores(Xtr_ref, yref, Xq_list, names):
    """All distance scorers for every feature space; returns {scorer_id: [scores per query set]}."""
    out = {}
    for fs_id, excl in FEATURE_SPACES.items():
        fs = FeatureSpace(names, excl).fit(Xtr_ref)
        Zref = fs.transform(Xtr_ref)
        Zq = [fs.transform(X) for X in Xq_list]
        knn = KNNScorer(1).fit(Zref)
        kd = [knn.kth_distances(z, (1, 10)) for z in Zq]
        out[f"KNN1-{fs_id}"] = [d[1] for d in kd]
        out[f"KNN10-{fs_id}"] = [d[10] for d in kd]
        maha = MahalanobisScorer().fit(Zref, yref)
        out[f"MAHA-{fs_id}"] = [maha.score(z) for z in Zq]
        iso = IsolationForestScorer(seed=0).fit(Zref)
        out[f"IF-{fs_id}"] = [iso.score(z) for z in Zq]
    return out


def cmd_openset(smoke_dir: Path | None) -> None:
    t0 = time.time()
    proto = sha256_file(PROTOCOL_DOC)
    D = Data(smoke=smoke_dir is not None)
    log(f"train {len(D.ytr)}, val_select {len(D.ys)}, val_calibrate {len(D.yc)}")
    per_fold, store_s, store_c = {}, {}, {}
    determinism = None
    for c in ATTACKS:
        cname = CLASS_ORDER[c]
        tf = time.time()
        known_classes = [k for k in range(K) if k != c]
        keep = D.ytr != c
        remap = np.full(K, -1)
        remap[known_classes] = np.arange(len(known_classes))
        params = dict(LOCO_PARAMS, max_iter=10) if smoke_dir else LOCO_PARAMS
        clf = HistGradientBoostingClassifier(**params).fit(D.Xtr[keep], remap[D.ytr[keep]])
        back = np.array(known_classes)
        res = {}
        ref = stratified_reference(D.ytr, REF_PER_CLASS, seed=0, exclude_classes=(c,))
        dist = _distance_scores(D.Xtr[ref], D.ytr[ref], [D.Xs, D.Xc], D.names)
        if c == ATTACKS[0]:  # determinism check (§2.6): recompute selection-stage scores
            again = _distance_scores(D.Xtr[ref], D.ytr[ref], [D.Xs], D.names)
            determinism = {k: bool(np.array_equal(again[k][0], dist[k][0])) for k in again}
            log(f"determinism check: {determinism}")
        for half, X, y, folds in (("val_select", D.Xs, D.ys, D.fold_s), ("val_calibrate", D.Xc, D.yc, D.fold_c)):
            hi = 0 if half == "val_select" else 1
            raw = clf.decision_function(X)
            proba = clf.predict_proba(X)
            pred = back[proba.argmax(1)]
            unknown = y == c
            scores = {"MSP": msp_score(proba), "ENERGY": energy_score(raw), "CP": _cp_crossfit(proba, unknown, folds)}
            scores.update({k: v[hi] for k, v in dist.items()})
            res[half] = {}
            for sid, s in scores.items():
                entry = threshold_free(s, unknown)
                if half == "val_select":
                    tau = threshold_for_rate(s[~unknown], UNK_RATE)
                    entry["at_1pct_known"] = openset_metrics(s, unknown, y, pred, tau, known_classes)
                else:
                    entry["crossfit_1pct_known"] = crossfit_metrics(s, unknown, y, pred, folds[0], folds[1],
                                                                    known_classes)
                res[half][sid] = entry
            (store_s if half == "val_select" else store_c)[c] = (
                {k: np.asarray(v, np.float64) for k, v in scores.items()}, unknown)
            res[half]["closed_set_known_macro_f1"] = float(f1_score(y[~unknown], pred[~unknown], labels=known_classes,
                                                                    average="macro", zero_division=0))
        per_fold[cname] = res
        log(f"fold {cname}: " + ", ".join(f"{k} {res['val_select'][k]['auroc']:.3f}"
                                          for k in (*BASELINES, *NON_BASELINES)) + f" ({time.time() - tf:.0f}s)")

    scorers = (*BASELINES, *NON_BASELINES)
    mean_s = {k: float(np.mean([per_fold[CLASS_ORDER[c]]["val_select"][k]["auroc"] for c in ATTACKS])) for k in scorers}
    mean_c = {k: float(np.mean([per_fold[CLASS_ORDER[c]]["val_calibrate"][k]["auroc"] for c in ATTACKS])) for k in scorers}
    winner, why = choose_scorer(mean_s)
    best_base = max(BASELINES, key=lambda b: mean_s[b])
    log(f"SELECTION: {winner} ({why}); best baseline {best_base}")
    boot = dict(BOOT, n_boot=50) if smoke_dir else BOOT
    claim = {
        "val_select": bootstrap_mean_auroc_diff([store_s[c][0][best_base] for c in ATTACKS],
                                                [store_s[c][0][winner] for c in ATTACKS],
                                                [store_s[c][1] for c in ATTACKS], **boot),
        "val_calibrate_report_only": bootstrap_mean_auroc_diff([store_c[c][0][best_base] for c in ATTACKS],
                                                               [store_c[c][0][winner] for c in ATTACKS],
                                                               [store_c[c][1] for c in ATTACKS], **boot),
    }
    v = claim["val_select"]
    verdict = ("better than the best baseline" if v["ci_excludes_0"] and v["diff_b_minus_a"] > 0 else
               "significantly worse than the best baseline" if v["ci_excludes_0"] else
               "not shown to differ from the best baseline")
    log(f"claim: {winner} vs {best_base}: {v['diff_b_minus_a']:+.4f} {v['ci95']} -> {verdict}")

    probe = unfamiliar_benign_probe(D, winner) if not winner.startswith(("CP",)) else {
        "not_applicable": "chosen scorer is classifier-based (S69 saw every file)"}

    out = {"protocol_sha256": proto, "smoke": smoke_dir is not None,
           "settings": {"loco_params": LOCO_PARAMS, "reference_per_class": REF_PER_CLASS, "unk_rate": UNK_RATE,
                        "bootstrap": boot},
           "per_fold": per_fold, "mean_auroc_val_select": mean_s, "mean_auroc_val_calibrate": mean_c,
           "selection": {"winner": winner, "rationale": why, "best_baseline": best_base,
                         "partitions_read_before_selection": ["train", "val_select", "val_calibrate (loaded; "
                                                              "selection uses val_select AUROC only)"]},
           "better_claim": claim, "verdict": verdict, "determinism_check": determinism,
           "unfamiliar_benign_probe": probe,
           "partitions_read": sorted({e["partition"] for e in partition_access_record()}),
           "elapsed_seconds": round(time.time() - t0, 1)}
    path = (smoke_dir / "s2_openset_smoke.json") if smoke_dir else METADATA_DIR / "s2_openset.json"
    path.write_text(json.dumps(_ascii(out), indent=1), encoding="utf-8")
    log(f"written {path}")


def scorer_factory(sid: str, Xref: np.ndarray, yref: np.ndarray, names: list[str]):
    """Fit the scorer ``sid`` on a reference set; return (score_fn(X), fitted objects)."""
    family, fs_id = (sid.split("-") + [None])[:2]
    fs = FeatureSpace(names, FEATURE_SPACES[fs_id]).fit(Xref)
    Zref = fs.transform(Xref)
    if family in ("KNN1", "KNN10"):
        sc = KNNScorer(1 if family == "KNN1" else 10).fit(Zref)
    elif family == "MAHA":
        sc = MahalanobisScorer().fit(Zref, yref)
    elif family == "IF":
        sc = IsolationForestScorer(seed=0).fit(Zref)
    else:
        raise ValueError(f"{sid} is not a feature-space scorer")
    return (lambda X: sc.score(fs.transform(X))), {"feature_space": fs, "scorer": sc, "Zref": Zref}


def unfamiliar_benign_probe(D: Data, sid: str) -> dict:
    """Protocol §2.5: leave one capture file out of the reference."""
    files = sorted(D.rows_tr["source_file"].unique())
    out = {}
    for f in files:
        keep_tr = (D.rows_tr["source_file"] != f).to_numpy()
        idx = np.flatnonzero(keep_tr)
        ref = idx[stratified_reference(D.ytr[keep_tr], REF_PER_CLASS, seed=0)]
        score, _ = scorer_factory(sid, D.Xtr[ref], D.ytr[ref], D.names)
        s_other = (D.rows_s["source_file"] != f).to_numpy()
        tau = threshold_for_rate(score(D.Xs[s_other]), UNK_RATE)
        sc_c = score(D.Xc)
        ben = D.yc == 0
        in_f = (D.rows_c["source_file"] == f).to_numpy()
        out[f] = {"tau": tau, "heldout_file_benign_flag_rate": float(np.mean(sc_c[ben & in_f] > tau)),
                  "heldout_file_benign_rows": int(np.sum(ben & in_f)),
                  "other_files_benign_flag_rate": float(np.mean(sc_c[ben & ~in_f] > tau))}
        log(f"probe {f[:30]}: held-out {out[f]['heldout_file_benign_flag_rate']:.4f} vs "
            f"other {out[f]['other_files_benign_flag_rate']:.4f}")
    rates = [v["heldout_file_benign_flag_rate"] for v in out.values()]
    return {"per_file": out, "max_heldout_rate": max(rates), "mean_heldout_rate": float(np.mean(rates)),
            "material_if_above": 0.05, "materially_flags_unfamiliar_benign": bool(max(rates) > 0.05)}


# ================================================================== main ==
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["openset", "uncertainty", "bundle", "drift"])
    ap.add_argument("--smoke", type=Path, default=None)
    a = ap.parse_args()
    if a.smoke:
        a.smoke.mkdir(parents=True, exist_ok=True)
    active_before = sha256_file(MODELS_DIR / "active.json")
    if a.command == "openset":
        cmd_openset(a.smoke)
    else:
        from ml.training import s2_stages
        getattr(s2_stages, f"cmd_{a.command}")(a.smoke)
    assert sha256_file(MODELS_DIR / "active.json") == active_before, "active.json changed"


if __name__ == "__main__":
    main()
