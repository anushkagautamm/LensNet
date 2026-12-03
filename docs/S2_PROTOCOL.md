# Phase 2B · S2 — Open-set detection, uncertainty and drift: pre-registered protocol

_Written 2026-11-13, **before** any S2 component was fitted or any S2 result was produced. Its SHA-256 is recorded when results are reported (`docs/S2_REPORT.md`), so later edits are detectable. The design follows the approved Phase 2 plan (`docs/PHASE2_PLAN.md`: experiments E2–E4, the D12 tier policy and the S2a/S2b/S2c acceptance tests). Every deviation from that plan is listed in §0 with its reason._

**Fixed context:**
- The active classifier is **S69** (`lensnet-hgb-stable-f69-cicids2017_v1-20261113-225200`), and S2 does not change it.
- **The test set is not read.** S1's single final evaluation has been used, and the owner has ruled out further test access.
- Every number in S2 comes from `train`, `val_select` and `val_calibrate`, plus the 47 out-of-scope rows (Infiltration and Heartbleed) that were excluded before the split.

## 0. Deviations from the approved plan, and why

| Plan item | What S2 does instead | Reason |
|---|---|---|
| S2b: "test coverage is reported once" | Not done | The owner forbids further test access (2026-11-13) |
| S2c: drift detection on the **Hulk-tail** segment | Reported as **not evaluable** | The Hulk tail lies entirely in the test block (S1 report §7 I2). Validation contains no comparable segment. Injected scenarios (§4.3) are added instead; they do not replace it |
| Class-wise conformal sets at α = 0.01 | Used, with a small-class rule (§3.3) | Bot and WebAttack have about 73–80 rows per calibration fold. Below about 1/α rows, a class-wise conformal threshold cannot exclude the class |
| Tier policy: the τ_low rule is unspecified | τ_low is fixed in §3.4 | It was needed to make the policy runnable |

## 1. Data roles

| Data | Role in S2 |
|---|---|
| `train` | Fitting: LOCO classifiers, open-set scorer references, drift reference statistics |
| `val_select` | **Choosing**: open-set method and feature space, calibrator. Unknown-detection thresholds for the selection-stage metrics. Null-stream calibration of drift thresholds |
| `val_calibrate` | **Fitting the deployed values** (temperature, conformal quantiles, τ_unk, τ_atk, τ_low) and **honest reporting**, by 2-fold **cross-fitting**. Fold A is the first ⌊n/2⌋ rows of every (file, raw label) group of `val_calibrate` in capture order, and fold B is the rest. Fit on A and evaluate on B, then fit on B and evaluate on A. Both directions are reported along with their mean. Nothing is *chosen* on `val_calibrate` |
| Excluded Infiltration (36) and Heartbleed (11) rows | Real out-of-scope traffic. **Reporting only** |
| `test` | **Not read** |

Seeds: 42 for classifiers and bootstraps; 0 for every subsample.

## 2. S2a — Open-set detection (experiment E2)

### 2.1 Leave-one-class-out (LOCO)

For each of the 6 attack classes c (DoS, DDoS, PortScan, BruteForce, WebAttack, Bot):
- **Classifier:** S69's configuration (lr 0.1, `l2_regularization=1.0`, 63 leaves, `class_weight="balanced"`, no early stopping, **70 iterations**, seed 42) is retrained on `train` without class c. The preprocessor is S69's.
- **Unknowns:** the rows of class c in `val_select` (selection) and in `val_calibrate` (reporting).
- **Knowns:** all other rows of the same half.
- **Bot fold:** Bot is already indistinguishable from Benign for the full classifier (S1). Its fold is kept, and it is expected to be hard.
- **Limitation, stated in advance:** every held-out attack in CICIDS2017 was launched from the same lab attack hosts as the remaining classes, so LOCO probably **overstates** how unfamiliar a new attack family looks to distance scorers that use host-fingerprint features. The F65 feature-space ablation (§2.2) addresses this partly.

### 2.2 Scorers (higher score = more unfamiliar)

| ID | Scorer | Feature space |
|---|---|---|
| **MSP** (baseline) | 1 − max softmax probability of the LOCO classifier | — |
| **ENERGY** (baseline) | −logsumexp of the classifier's raw scores | — |
| KNN1-F69, KNN1-F65 | Distance to the nearest reference row | Transformed 69 / 65 features |
| KNN10-F69, KNN10-F65 | Distance to the 10th nearest reference row | 69 / 65 |
| MAHA-F69, MAHA-F65 | Minimum over known classes of the Mahalanobis distance; class means and a shared Ledoit–Wolf covariance | 69 / 65 |
| IF-F69, IF-F65 | Isolation Forest (200 trees, `max_samples=256`, seed 0), score = −`score_samples` | 69 / 65 |
| CP | 1 − class-conditional conformal p-value of the classifier's top-class nonconformity (1 − p(ŷ)), against known flows of the same half predicted as ŷ. Computed by 2-fold cross-fit inside the half | — |

**Shared settings:**
- **Feature transform** (fitted on the reference): S69's preprocessor (imputation, the 69 kept features), then sign(x)·log1p(|x|), then a z-score using the reference mean and standard deviation (sd floored at 1e-6). F65 drops `Destination Port`, `Init_Win_bytes_forward`, `Init_Win_bytes_backward` and `min_seg_size_forward`.
- **Reference set:** a stratified random subsample of `train` (seed 0), excluding the held-out class. Benign up to 50,000 rows; each other class up to 10,000 rows.

### 2.3 Metrics (per fold, then the mean over the 6 folds)

**Threshold-free:**
1. **AUROC** (unknown vs known).
2. **FPR at 95% unknown recall:** the fraction of known flows flagged when the threshold flags 95% of unknowns.

**At the operating threshold:** the operating threshold τ flags ≤ 1% of known flows. On `val_select` it is set in-sample. On `val_calibrate` it is cross-fitted: the 99th percentile of known scores on the fit fold, applied to the other fold.

3. **Unknown recall.**
4. **Fate of unknown flows:** flagged `unknown`; not flagged but predicted as an attack (still alerted); not flagged and predicted Benign. The last of these is a **silent miss**.
5. **Benign false-flag rate:** the fraction of known Benign flows flagged `unknown`.
6. **Open-set macro-F1** over the known classes plus "unknown". A held-out flow's correct label is "unknown"; a flagged known flow counts as an error.
7. **Known-class macro-F1 drop:** the known-class macro-F1 on known flows before and after flagging.

### 2.4 Selection (`val_select` only) and the "better" claim

1. **Chosen scorer:** the non-baseline scorer with the highest mean `val_select` AUROC. Candidates within **0.005** of the best count as tied. Ties are broken first by **F65 over F69** (fewer shortcut features), then by the order **MAHA < IF < CP < KNN1 < KNN10** (cheaper first).
2. **Best baseline:** whichever of MSP and ENERGY has the higher mean `val_select` AUROC.
3. **"Better" claim** (plan S2a): the chosen scorer is called *better than the baselines* only if the 95% paired block-bootstrap interval for (mean-over-folds AUROC of the chosen scorer − that of the best baseline) on `val_select` **excludes 0**. The bootstrap uses blocks of 1,000 contiguous rows in stored order, 1,000 replicates and seed 42, and resamples the same blocks in every fold. The same interval is reported on `val_calibrate`, where it decides nothing.
4. **Role in deployment, fixed in advance:**
   - The chosen scorer becomes the `unknown` scorer **whether or not it beats the baselines**, because its job is feature-space unfamiliarity. Classifier confidence is handled by the `uncertain` tier (S2b).
   - If the chosen scorer is significantly **worse** than the best baseline (interval entirely below 0), the report says so. The bundle still uses it, and the owner decides whether to keep it.

### 2.5 Does unknown detection flag unfamiliar benign traffic?

- **Leave-one-file-out (benign):** for each of the 8 capture files F, the chosen scorer's reference is rebuilt without any rows from F. The τ is the 99th percentile of known `val_select` scores from the other files. The report gives the flag rate on F's `val_calibrate` Benign flows and, for comparison, on the other files' `val_calibrate` Benign flows. **Interpretation fixed now:** a held-out-file Benign flag rate **above 5%** means the scorer materially flags unfamiliar benign traffic.
- **Unseen ports:** the flag rate (deployed scorer and τ_unk) on `val_calibrate` Benign flows whose `Destination Port` never occurs among `train` Benign flows, against flows on seen ports.
- **Limitation:** MSP and ENERGY use S69, which saw every file, so the file probe applies only to feature-space scorers.

### 2.6 Determinism

The selection-stage scoring of one fold is computed twice in the same run, and the two runs must be identical. Unit tests check that every scorer is deterministic for a fixed seed.

### 2.7 S2a acceptance

**Pass** if:
- every scorer and both baselines report metrics 1–7 on all 6 folds;
- the "better" claim is made only under rule §2.4(3);
- the determinism check passes;
- §2.5 is reported.

**There is no performance pass mark for unknown detection.** The plan defines none, and an invented one could be tuned to. The numbers are reported as they are.

## 3. S2b — Calibration, conformal sets and the tier policy (experiment E3)

### 3.1 Calibrators

All calibrators work on S69's raw scores (`decision_function`), and **none changes S69's argmax**.

| ID | Calibrator |
|---|---|
| C0 | Raw softmax (as now) |
| C1 | Temperature scaling: one T, minimising NLL (bounded search, T in [0.05, 20]) |
| C2 | Isotonic regression of top-label correctness on top-label confidence (top-label confidence only) |

- **Selection (`val_select`):** 2-fold cross-fit inside `val_select` (the same fold rule as in §1). Choose the lowest mean top-label ECE (15 equal-width bins). Within 0.0005, prefer C1 over C2, because it is simpler and gives full class vectors.
- **Reporting (`val_calibrate`):** top-label ECE, class-wise ECE (one-vs-rest, 15 bins, support-weighted), multiclass Brier score and NLL (C0 and C1 only), cross-fitted, and per true class.

### 3.2 Uncertainty score

`confidence` = the chosen calibrator's top-label confidence.

Class-wise behaviour is reported:
- mean confidence on correct and on wrong predictions, per true class;
- the share of errors with confidence above 0.9;
- the area under the risk–coverage curve.

### 3.3 Conformal prediction sets

- **Nonconformity:** 1 − p_C1(class). Temperature-scaled class probabilities are always used, because conformal sets need a full vector.
- **Variants:** class-conditional (Mondrian, by true class) and marginal split conformal, at α = 0.05 and α = 0.01.
- **Small-class rule:** with n_c calibration rows, class c's quantile uses the rank ⌈(n_c + 1)(1 − α)⌉. If that rank exceeds n_c, class c's threshold is +∞, so the class is in every set, and the class is **flagged as "insufficient calibration data"**. This is the standard finite-sample rule, not a workaround.
- **Reported (held-out folds):** overall and per-class coverage, mean set size, the share of singleton sets, and the share of empty sets.
- **Assumption, stated in the report:** coverage holds only for exchangeable data. **There is no claim of coverage under drift** (owner condition 5).

### 3.4 Tier policy (D12)

The tier policy uses the deployed scorer from §2.4, and attack score **A = 1 − p_C1(Benign)**. Rules are evaluated in order:

| # | Tier | Rule |
|---|---|---|
| 1 | `invalid` | Feature validation fails. The flow is never scored |
| 2 | `unknown` | Open-set score > τ_unk |
| 3 | `known_attack` | The conformal set (deployed variant, §3.5) is exactly {one attack class} **and** A ≥ τ_atk |
| 4 | `benign` | The conformal set is exactly {Benign} **and** A < τ_low |
| 5 | `uncertain` | Everything else: a set with several classes or none, or A in [τ_low, τ_atk), or a single attack class with A < τ_atk |

**Thresholds** (fitted on the fit fold of `val_calibrate`, evaluated on the other fold):
- **τ_unk:** the 99th percentile of the open-set score over all known flows (≤ 1% of known flows flagged).
- **τ_atk:** the smallest threshold for which **≤ 0.05% of Benign flows land in `known_attack`**, giving the highest attack recall under that cap.
- **τ_low:** the smallest threshold for which **≤ 1% of Benign flows have A ≥ τ_low** (benign review budget). If it would exceed τ_atk, it is set to τ_atk.

**Each tier keeps S69's argmax** (`known_class`) as information. **`unknown` and `uncertain` are never reported as malicious.**

### 3.5 Choosing the deployed conformal variant (`val_select`)

The deployed variant is chosen from the 2-fold cross-fit inside `val_select`:
1. The variant whose overall coverage is closest to 1 − α at α = 0.01. Variants more than 1 percentage point away are excluded.
2. Among those left, the variant with the higher share of singleton sets.
3. If both are excluded, the marginal variant at α = 0.01 is used, and the report says so.

### 3.6 S2b acceptance (plan, applied to held-out `val_calibrate` folds)

| # | Criterion | Pass if |
|---|---|---|
| B1 | Calibration lowers ECE | The chosen calibrator's top-label ECE is below C0's in **both** cross-fit directions |
| B2 | Conformal coverage | Overall coverage at α = 0.01 of the deployed variant is within ±1 percentage point of 99% in both directions. Per-class coverage is reported, with the classes flagged under the small-class rule |
| B3 | D12 targets | Benign `known_attack` rate ≤ 0.05% and known-flow `unknown` rate ≤ 1% in both directions. **If missed, the gap is reported, not tuned away** |
| B4 | Comparison with S69 alone | Per-class tier distribution and silent misses (attack flows ending in `benign`), against S69's argmax. **Reported, no pass mark** |

## 4. S2c — Drift monitoring (experiment E4)

### 4.1 Windows and references

- **Window:** 250 consecutive flows in capture order; no overlap.
- **R-local (primary):** the `train` Benign rows of the stream's capture file (the same day, earlier in time). This is the deployment practice of monitoring against the network's own baseline.
- **R-global (secondary):** all `train` Benign rows. Reported.
- Reference statistics are fitted on a subsample of up to 20,000 rows (seed 0).

### 4.2 Detectors

| ID | Detector | Alarm rule |
|---|---|---|
| **D0** (baseline) | PSI per feature, 10 bins at reference deciles (smoothing 1e-4) | Any feature PSI > **0.25** (fixed rule of thumb) |
| D1 | Same PSI, maximum over features | Above a threshold calibrated on the `val_select` null stream (§4.4) |
| D2 | Two-sample KS per feature against the reference sample, Benjamini–Hochberg at q = 0.01 | At least one rejection (nominal) |
| D3 | Prediction mix: χ² of the window's S69 predicted-class counts against S69's predicted mix on the reference (classes with expected count < 1 pooled) | p < 0.01 (nominal) |
| D4 | Conformal power martingale (ε = 0.92, product over flows) on smoothed conformal p-values of the deployed open-set score against the reference's scores | Martingale ≥ **100**, giving a nominal false-alarm probability ≤ 0.01 under exchangeability (Ville). Reset after each alarm. Evaluated per window: an alarm at any time in the window counts for that window |
| D5 | Unknown-rate: binomial test of the window's `unknown` count against the reference unknown rate (computed on the reference with the deployed τ_unk) | One-sided p < 0.01 (nominal) |

**What each detector type can tell:**
- Feature drift: D0, D1, D2.
- Model-output drift: D3, D5.
- Novelty-score drift: D4.
- **None of them measures performance.** Performance is measured separately with the labels (oracle, offline only) as the per-window attack recall and benign false-positive rate. The report gives the **overlap between alarms and real performance decline**, to separate "the data changed" from "the model got worse".

### 4.3 Streams (all from `val_calibrate` unless stated; injections use fixed seed 0)

| Stream | Construction | Ground truth |
|---|---|---|
| **N-Mon** (acceptance) | Monday Benign flows, time-ordered (about 150 windows) | No drift |
| N-All | All `val_calibrate` Benign flows, file by file (Monday → Friday), time-ordered | Day changes at file boundaries; reported, no pass mark |
| **BOT** (acceptance) | Friday-Morning `val` rows (both halves, all labels) in capture order. **Onset** = the first window starting after the last Bot flow to a non-8080 port; from then on, every Bot flow targets 8080. Fixed from the data, without using the model. **Note:** half of this stream is `val_select`, used only as a replay | Concept change with performance decline (S1: Bot recall falls to 0) |
| INJ-ATK | N-Mon. From window 75, 5% of each window is replaced with `val_calibrate` PortScan flows | Feature drift; the model stays accurate (S69 PortScan recall ≈ 1) |
| INJ-LAT | N-Mon. From window 75, all timing features (duration, IAT, active, idle) × 1.5, and all per-second rates ÷ 1.5 | Covariate drift with **unknown** performance effect; measured from labels |
| HULK | — | **Not evaluable** (test-only) |

### 4.4 Calibration of D1

The D1 threshold is the **maximum** of the statistic over the null stream of `val_select` Monday Benign windows with the same reference. This is in-sample conservative.

### 4.5 Metrics

- **False alarms per 100 windows** on N-Mon (and on N-All, for information).
- **Detection delay** in windows from the onset window to the first alarm. Alarms before onset count as false alarms.
- **Per-window cost** (ms).

### 4.6 S2c acceptance (plan)

| # | Criterion | Pass if |
|---|---|---|
| C1 | No false alarms on stationary data | **N-Mon with R-local: ≤ 1 false alarm per 100 windows.** Judged per detector; the result is the set of detectors that pass |
| C2 | Bot change | Detection within **≤ 3 windows** of onset. Judged per detector; **if missed, the actual delay is reported** |
| C3 | Hulk tail | Not evaluable. Stated, not counted as a pass or a fail |

**Recommended monitor:** the detectors that pass C1. Among them, D2–D5 are preferred over D0 and D1 only if they also pass C1. **No drift alarm triggers retraining or a model change;** alarms are informational (owner requirement).

## 5. Overhead

Measured on this PC: median time for one flow and time for a 10,000-flow batch, for S69 alone against S69 + open-set scorer + calibration + conformal + tier policy, plus the drift cost per window.

## 6. Artefacts and implementation rules

- **New modules:** `ml/openset`, `ml/uncertainty`, `ml/drift`, `ml/decision`. **Existing modules are not rewritten**, and S69's predictor stays unchanged.
- **The deployed configuration** (scorer reference arrays, transform, calibrator, conformal quantiles, thresholds, drift references) is saved as a **separate, hash-manifested S2 bundle** under `models/s2_bundles/<bundle_version>/`. The bundle records S69's version and manifest hash and refuses to load against any other model.
  - Arrays use `.npz` (no pickle) and parameters use JSON. A pickle (joblib) is used only if Isolation Forest is chosen, and it is hash-checked before loading.
  - **The bundle is not activated or wired into the default inference path.** It loads only when named explicitly.
- **Outcomes are distinct values:** `invalid`, `unknown`, `uncertain`, `benign`, `known_attack`.
- **Results files:** `data/metadata/s2_openset.json`, `s2_uncertainty.json`, `s2_drift.json`.

## 7. Claim discipline

- No claim of generalisation beyond CICIDS2017. LOCO uses the same lab's attack hosts (§2.1).
- **`unknown` ≠ malicious.** Unknown flows are reported as "unfamiliar", never as attacks.
- No coverage guarantee under drift.
- No difficult flow (Bot, Hulk tail) is removed. No threshold is changed after results exist; a wrong rule is recorded and a new protocol written.
- The test set is not read.
