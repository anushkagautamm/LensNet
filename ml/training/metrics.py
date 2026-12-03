"""Security-oriented evaluation metrics.

Besides standard multi-class metrics, an IDS needs two "binary" views:

* **Benign false-positive rate** - share of benign flows that the model
  labels as *any* attack. Drives alert fatigue for SOC analysts.
* **Attack detection recall** - share of attack flows labelled as *any*
  attack class (even if the wrong attack type). A missed attack is a false
  negative, the most dangerous error for an IDS.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str], benign_index: int = 0) -> dict:
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)

    per_class = {}
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)  # flows of this class predicted as something else
        fp = int(cm[:, i].sum() - tp)  # other flows predicted as this class
        per_class[name] = {
            "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
            "support": int(s[i]), "true_positives": tp,
            "false_positives": fp, "false_negatives": fn,
        }

    is_benign_true = y_true == benign_index
    is_benign_pred = y_pred == benign_index
    n_benign = int(is_benign_true.sum())
    n_attack = int((~is_benign_true).sum())
    benign_fp = int((is_benign_true & ~is_benign_pred).sum())   # benign -> alert
    attack_fn = int((~is_benign_true & is_benign_pred).sum())   # attack -> missed
    attack_wrong_type = int((~is_benign_true & ~is_benign_pred & (y_true != y_pred)).sum())

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": {"labels": list(class_names), "rows_true_cols_pred": cm.tolist()},
        "binary_view": {
            "benign_flows": n_benign,
            "attack_flows": n_attack,
            "benign_false_positives": benign_fp,
            "benign_false_positive_rate": benign_fp / n_benign if n_benign else None,
            "attack_false_negatives": attack_fn,
            "attack_detection_recall": (n_attack - attack_fn) / n_attack if n_attack else None,
            "attacks_detected_but_wrong_type": attack_wrong_type,
        },
        "total_false_positives": int(sum(v["false_positives"] for v in per_class.values())),
        "total_false_negatives": int(sum(v["false_negatives"] for v in per_class.values())),
    }


def format_summary(m: dict, title: str) -> str:
    b = m["binary_view"]
    lines = [
        f"== {title}",
        f"accuracy {m['accuracy']:.4f} | macro P {m['macro_precision']:.4f} R {m['macro_recall']:.4f} "
        f"F1 {m['macro_f1']:.4f} | weighted F1 {m['weighted_f1']:.4f}",
        f"benign FPR {b['benign_false_positive_rate']:.5f} ({b['benign_false_positives']}) | "
        f"attack recall {b['attack_detection_recall']:.5f} (missed {b['attack_false_negatives']})",
    ]
    for name, c in m["per_class"].items():
        lines.append(f"  {name:<11} P {c['precision']:.4f} R {c['recall']:.4f} F1 {c['f1']:.4f} "
                     f"FP {c['false_positives']:>6} FN {c['false_negatives']:>6} n={c['support']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# S1 additions: metrics from a confusion matrix, calibration, block bootstrap
# --------------------------------------------------------------------------
def cm_counts(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Confusion matrix (rows = true, cols = predicted) as int64 counts."""
    return np.bincount(np.asarray(y_true, np.int64) * n_classes + np.asarray(y_pred, np.int64),
                       minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def summary_from_cm(cm: np.ndarray, benign_index: int = 0) -> dict:
    """Macro-F1, attack recall, benign FPR and the two error counts from a confusion matrix.

    Classes with no true and no predicted rows get F1 = 0, matching sklearn's
    ``zero_division=0`` with an explicit label list.
    """
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    support, predicted = cm.sum(1), cm.sum(0)
    denom = support + predicted
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    b = benign_index
    n_benign = support[b]
    n_attack = support.sum() - n_benign
    missed = cm[:, b].sum() - cm[b, b]          # attack rows predicted Benign
    false_alarms = n_benign - cm[b, b]          # benign rows predicted as any attack
    return {
        "macro_f1": float(f1.mean()),
        "attack_recall": float((n_attack - missed) / n_attack) if n_attack else float("nan"),
        "benign_fpr": float(false_alarms / n_benign) if n_benign else float("nan"),
        "missed_attacks": int(missed),
        "benign_false_alarms": int(false_alarms),
    }


def calibration_metrics(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 15) -> dict:
    """Top-label ECE (equal-width bins), multiclass Brier score and log-loss of raw scores."""
    y_true = np.asarray(y_true, np.int64)
    proba = np.asarray(proba, np.float64)
    n, k = proba.shape
    conf = proba.max(1)
    correct = (proba.argmax(1) == y_true).astype(np.float64)
    bins = np.minimum((conf * n_bins).astype(np.int64), n_bins - 1)
    ece, table = 0.0, []
    for b in range(n_bins):
        m = bins == b
        if not m.any():
            continue
        acc, cf = float(correct[m].mean()), float(conf[m].mean())
        ece += m.sum() / n * abs(acc - cf)
        table.append({"bin": b, "rows": int(m.sum()), "mean_confidence": cf, "accuracy": acc})
    onehot = np.zeros_like(proba)
    onehot[np.arange(n), y_true] = 1.0
    p_true = np.clip(proba[np.arange(n), y_true], 1e-15, 1.0)
    return {"ece_top_label": float(ece), "n_bins": n_bins,
            "brier_multiclass": float(((proba - onehot) ** 2).sum(1).mean()),
            "log_loss": float(-np.log(p_true).mean()),
            "reliability_table": table}


def block_bootstrap_paired(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_classes: int,
                           block: int = 1000, n_boot: int = 1000, seed: int = 42,
                           benign_index: int = 0) -> dict:
    """Paired moving-block bootstrap of ``summary(b) - summary(a)``.

    Rows are cut into contiguous blocks of ``block`` rows in the stored order
    (neighbouring flows are correlated, so resampling single rows would give
    intervals that are too narrow). Each replicate draws as many blocks as the
    data contains, with replacement; the same blocks are used for both models.
    """
    y_true, pred_a, pred_b = (np.asarray(v, np.int64) for v in (y_true, pred_a, pred_b))
    n = len(y_true)
    if not (len(pred_a) == len(pred_b) == n) or n == 0:
        raise ValueError("inputs must be non-empty and equally long")
    starts = np.arange(0, n, block)
    cms_a = np.stack([cm_counts(y_true[s:s + block], pred_a[s:s + block], n_classes) for s in starts])
    cms_b = np.stack([cm_counts(y_true[s:s + block], pred_b[s:s + block], n_classes) for s in starts])
    point_a = summary_from_cm(cms_a.sum(0), benign_index)
    point_b = summary_from_cm(cms_b.sum(0), benign_index)
    rng = np.random.default_rng(seed)
    keys = list(point_a)
    diffs = {k: np.empty(n_boot) for k in keys}
    for r in range(n_boot):
        pick = rng.integers(0, len(starts), len(starts))
        sa, sb = summary_from_cm(cms_a[pick].sum(0), benign_index), summary_from_cm(cms_b[pick].sum(0), benign_index)
        for k in keys:
            diffs[k][r] = sb[k] - sa[k]
    out = {}
    for k in keys:
        lo, hi = np.nanpercentile(diffs[k], [2.5, 97.5])
        out[k] = {"a": point_a[k], "b": point_b[k], "diff_b_minus_a": point_b[k] - point_a[k],
                  "ci95": [float(lo), float(hi)], "ci_excludes_0": bool(lo > 0 or hi < 0)}
    return {"block_rows": block, "n_boot": n_boot, "seed": seed, "n_rows": n, "n_blocks": int(len(starts)),
            "metrics": out}
