# Phase 2B · S1 — Model reliability: pre-registered protocol

_Written 2026-11-13, **before** any S1 model was trained or any S1 result was produced. The SHA-256 of this file is recorded in `docs/S1_MODEL_COMPARISON.md` when results are reported, so any later change is detectable._

Approvals this relies on: D6 (stable HGB as a separate, inactive version), D7 (split validation into select and calibrate halves), D8 (feature ablation), D12 (alert priority). The test set stays locked: **S1 never reads it**. Final test evaluation and activation are separate owner decisions.

## 1. Data

| Partition | Definition | Use in S1 |
|---|---|---|
| `train` | Unchanged | Fitting only |
| `val_select` | The first ⌊n/2⌋ rows, in capture order (`source_row`), of every (source file, raw label) group in `val` | Iteration count; choosing between candidates |
| `val_calibrate` | The remaining rows of each group (later in capture time) | **Reporting only**: held-out metrics, calibration metrics, the select → calibrate drift proxy. Nothing is fitted or chosen on it. (S2b will fit calibration on it.) |
| `test` | Unchanged and locked | **Not read** |

The split is stored as an index file next to the dataset, together with the hash of `val_rows.csv`. The dataset files themselves are not changed.

**Known bias:** the Phase 1 baseline chose its iteration count and leaf count on the *whole* validation partition, so both halves have already been seen by the baseline. Its validation numbers are therefore slightly optimistic. Comparisons are biased **in the baseline's favour**, which is conservative for the new candidates.

## 2. Candidates

| ID | Model | Features | Saved? |
|---|---|---|---|
| **B0** | The saved active model (lr 0.1, `l2=0`, 63 leaves, 50 iterations, balanced weights) | 69 | Already saved; loaded read-only |
| B0-s43, B0-s44 | B0's configuration with `random_state` 43 and 44 | 69 | No (seed variance only) |
| **S69** | **Stable HGB:** lr 0.1, `l2_regularization=1.0`, `max_leaf_nodes=63`, `class_weight="balanced"`, `early_stopping=False` | All 69 | Yes, as a new version |
| **S68** | Same configuration | Without `Destination Port` | Yes, as a new version |
| **S65** | Same configuration | Without `Destination Port`, `Init_Win_bytes_forward`, `Init_Win_bytes_backward`, `min_seg_size_forward` | Yes, as a new version |

**Choosing the iteration count, per feature set:**
- Fit with `max_iter=300` (seed 42) and record val_select macro-F1 every 10 iterations.
- k = the **smallest** multiple of 10 whose val_select macro-F1 is ≥ (curve maximum − 0.002). This prefers the simpler model, because single maxima on small classes are noisy.
- Refit at k with seeds 42 (saved), 43 and 44 (evaluated only).

**Other model families:** none. The reliability review (§4) found Random Forest no more reliable than HGB on validation. No other family has evidence of a measurable benefit, so adding one would only enlarge the search.

## 3. Reliability gates (each stable candidate must pass all of them)

| Gate | Rule |
|---|---|
| **G1 no divergence** | val_select macro-F1 at iteration 300 within **0.005** of the curve maximum |
| **G2 bounded scores** | Largest absolute raw score (`decision_function`) of the saved model on val_select **< 100** |
| **G3 seed stability** | Range of val_select macro-F1 across seeds 42/43/44 at k **≤ 0.01** |

B0 is checked against G1 to G3 for information. G1 is known to fail for its configuration (Model Reliability Review §2).

## 4. Selection rule (val_select only)

1. Keep the stable candidates that pass G1–G3.
2. Rank them by **mean val_select macro-F1 over the three seeds**.
3. Every candidate within **0.005** of the best counts as tied. Among tied candidates, prefer:
   1. **fewer shortcut features** (S65 > S68 > S69). Finding C2 shows that these features describe the 2017 lab, so equal in-distribution performance with fewer of them is the more transferable choice;
   2. then higher val_select attack recall (D12);
   3. then lower val_select benign false-positive rate.
4. The winner is the **recommended candidate**. It is **not** activated. Activation and the single final test evaluation are owner decisions.

If no stable candidate passes the gates, there is no recommendation, and the report says why.

## 5. Reporting (no influence on selection)

For B0, its seed variants and every stable candidate:
- **val_select and val_calibrate:** macro-F1; per-class precision, recall and F1; attack recall; benign false-positive rate (counts as well as rates); confusion matrix.
- **Calibration of raw scores** (no calibration is fitted in S1): top-label ECE with 15 equal-width bins, multiclass Brier score and log-loss. Balanced class weights distort probabilities by design, so poor calibration is expected; S2b addresses it.
- **Drift proxy:** the change from val_select to val_calibrate. Test is unavailable, and val_calibrate is later in capture time than val_select within every group.
- **Uncertainty:** paired **block bootstrap** of the difference from B0 on val_calibrate (and on val_select). Blocks are 1,000 contiguous rows in stored order, with 1,000 replicates and seed 42. Reported for macro-F1, attack recall and benign false-positive rate.
  - **Statistically meaningful:** the 95% interval excludes 0.
  - **Operationally meaningful:** |Δ macro-F1| ≥ 0.005, **or** missed attacks or benign false alarms change by ≥ 10% relative **and** ≥ 20 flows.
- **By capture file and chronological block** (whole validation partition, diagnostic only): per-file macro-F1, attack recall and benign false-positive rate; recall per chronological decile for every attack group, as in the Hulk-tail analysis.

## 6. Investigations (diagnostic; train and validation only)

| # | Weakness | Method |
|---|---|---|
| I1 | Bot recall | Bot recall to port 8080 vs other ports, per candidate and per half; Bot score distribution. **No row is removed or relabelled.** |
| I2 | Validation → test degradation | Test can't be read. Use the val_select → val_calibrate drop per candidate as a time-ordered proxy, and refer to the existing review's test-time analysis. |
| I3 | Shortcut dependence | Single-feature-group models (stable config, 100 iterations): (a) `Destination Port` only; (b) `Init_Win_bytes_*` + `min_seg_size_forward` only. Report val_select macro-F1. Also report the share of each class's flows going to its most common port, in train and val. |
| I4 | HGB numerical stability | Curves to 300 iterations; largest absolute leaf value per iteration; largest raw score |
| I5a | Near-duplicate / boundary leakage | For a sample of up to 2,000 validation rows per class: nearest-training-row distance (log1p + standardised features) compared with the train-to-train baseline; the share of near-identical matches; whether they concentrate in the first 10% of each validation block, next to the training boundary |
| I5b | Capture-specific artefacts | Can a model tell which capture file a **Benign** flow came from (HGB trained on train Benign, scored on val Benign)? Also: per-file benign false positives and which attack class they are assigned to (same-day attack?). |
| I6 | Redundant inputs | Exact duplicate columns among the 69 inputs, checked on train (found during the SHAP rerun). Reported only; no change in S1. |

## 7. Claim discipline

- No claim of generalisation beyond CICIDS2017. Within-dataset results cannot show transfer to other networks; the reduced-feature models only remove known lab shortcuts.
- An improvement is called real only under the criteria in §5.
- Difficult observations (Bot, Hulk tail) stay in every evaluation.
- The test set is not read in S1.
