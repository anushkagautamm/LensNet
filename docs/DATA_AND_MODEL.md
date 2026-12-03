# LensNet — Data and Model

> Every number below comes from actually running the pipeline on 2026-11-13. Sources: `data/metadata/raw_audit.json`, `data/metadata/negative_values_report.json`, `data/processed/cicids2017_v1/manifest.json` and `preprocessing_report.md`, and `models/<version>/metrics.json`.

## 1. Dataset

**CICIDS2017 MachineLearningCSV.** There are 8 files in `data/raw/`, covering five capture days and totalling 884 MB. The files are **read-only**: their SHA-256 hashes are recorded in `raw_audit.json`, and an identical re-check after training passed.

| Verified fact | Value |
|---|---|
| Rows | 2,830,743 (a parser-independent line count matches in every file) |
| Columns | 79 in every file (77 features + 1 duplicate + Label) |
| Malformed rows / empty labels / non-numeric values | 0 / 0 / 0 |
| Duplicate column | `Fwd Header Length` (indices 34 and 55), identical in all 8 files, so one copy is dropped |
| Label encoding | The Web Attack labels contain bytes `EF BF BD` (U+FFFD) *in the file itself*. The original dash was lost before publication, so it is normalised to `-`. |
| Missing values | 1,358 (all in `Flow Bytes/s`) |
| Infinite values | 1,509 in `Flow Bytes/s` and 2,867 in `Flow Packets/s` (zero-duration flows: division by zero) |
| Constant features | 8 (bulk-transfer and flag features, always 0) |
| Exact duplicate rows | 308,381 extra copies (exact float64 comparison) |
| Feature vectors with conflicting labels | 698 vectors / 7,020 rows (BENIGN vs PortScan, DoS Hulk, DDoS, slowloris) |
| Impossible negative values | 2,926 rows (see section 3) |

The CSVs do **not** contain IPs, timestamps or flow IDs. Live flow metadata must be handled separately in later phases.

## 2. Label strategy (7 classes)

| Raw label(s) | Class | Rows used (after cleaning) |
|---|---|---:|
| BENIGN | Benign | 2,070,238 |
| DoS Hulk, DoS GoldenEye, DoS slowloris, DoS Slowhttptest | DoS | 193,418 |
| DDoS | DDoS | 127,994 |
| PortScan | PortScan | 90,255 |
| FTP-Patator, SSH-Patator | BruteForce | 9,146 |
| Web Attack - Brute Force / XSS / Sql Injection | WebAttack | 2,143 |
| Bot | Bot | 1,953 |
| Infiltration (36), Heartbleed (11) | **excluded** (decision D1) | 0 (kept in `excluded_labels.*`) |

Any label not in this table stops the pipeline with an error (`UnknownLabelError`).

## 3. Preprocessing pipeline and row ledger

Command: `python -m ml.preprocessing.build_dataset` (about 4 minutes). Output folder: `data/processed/cicids2017_v1/`.

| # | Step | Removed | Remaining |
|---|---|---:|---:|
| 1 | Read raw rows (chunked, 200k rows at a time) | 0 | 2,830,743 |
| 2 | Set aside Infiltration + Heartbleed → `excluded_labels.*` | 47 | 2,830,696 |
| 3 | Quarantine physically impossible negatives → `quarantine_invalid_values.*` | 2,921 | 2,827,775 |
| 4 | Remove **all** occurrences of ambiguous vectors → `removed_ambiguous.csv` | 7,144 | 2,820,631 |
| 5 | Remove exact duplicates, keeping the first in capture order → `removed_duplicates.csv` | 325,484 | **2,495,147** |

Every removed row can be traced back to its raw file and CSV line number.

**Impossible negatives (step 3)** come from two causes:
- **Timing glitches:** tiny negative values (−1 to −14 µs) in inter-arrival times and flow duration.
- **Corrupted header lengths:** as low as −3.2×10¹⁰, probably an integer overflow.

`Init_Win_bytes_*` = −1 is a legitimate "not observed" marker and is kept.

**Identity rule (steps 4–5):** feature values are compared at float32 precision, the precision the models use. Compared with exact float64 identity, this removes 22,861 more rows (124 more ambiguous and 22,737 more duplicates). Verified in the Phase 2A reconciliation.

**Fitted on the training set only** (`FeaturePreprocessor`, saved as `preprocessor.json`):
1. Drop 8 constant features, leaving **69 model features**.
2. Replace `±inf` with NaN.
3. Fill NaN with the **training** median of that feature.

The input feature order (77 names) and the model feature order (69 names) are both stored.

## 4. Split methodology

The split is an **ordered block split, 70/15/15, inside every (capture file, raw label) group**, done *after* duplicate removal. In original file order, the first 70% of each group goes to train, the next 15% to validation and the last 15% to test.

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Benign | 1,449,166 | 310,536 | 310,536 |
| DoS | 135,393 | 29,013 | 29,012 |
| DDoS | 89,596 | 19,199 | 19,199 |
| PortScan | 63,178 | 13,538 | 13,539 |
| BruteForce | 6,402 | 1,372 | 1,372 |
| WebAttack | 1,500 | 321 | 322 |
| Bot | 1,367 | 293 | 293 |
| **Total** | **1,746,602** | **374,272** | **374,273** |

**Validation results:**
- **0** identical feature vectors across train/val/test, confirmed byte for byte.
- Every class is present in every partition.
- Raw files unchanged.

**Duplicate-removal bias check:**
- Retained per class: PortScan 57.2%, BruteForce 66.1%, DoS 78.3%, Benign 91.2%; WebAttack, Bot and DDoS ≥ 98%.
- Class shares change by at most 2.5 percentage points (Benign 80.5% → 83.0%).
- Within each capture file, Benign retention ranges from 83.2% (Thursday afternoon) to 94.9% (Monday).

The full table is in `preprocessing_report.md`.

**Why not a random split?** Neighbouring flows from the same attack tool are near-copies. A random split scatters them across train and test, and scores look better than they really are.

## 5. Models and selection

Both models use `class_weight="balanced"`, are trained on the train partition only and are tuned on validation only.

| Model | Tuning (validation) | Chosen setting | Val macro-F1 |
|---|---|---|---:|
| RandomForest (100 trees, `max_samples=0.3`) | `min_samples_leaf` ∈ {1, 5} → 0.9165 / 0.8980 | `min_samples_leaf=1` | 0.9165 |
| HistGradientBoosting (lr 0.1) | `max_leaf_nodes` ∈ {31, 63} × iterations → 0.9157 / 0.9202 | `max_leaf_nodes=63`, 50 iterations | 0.9202 |

**Selection rule (approved D6):**
1. The two models were within 0.5 percentage points on validation macro-F1, which counts as a tie.
2. The tie was broken by security criteria on **validation**:
   - Attack detection recall: **HGB** (0.9964 vs 0.9922)
   - Benign false-positive rate: **RF** (0.014% vs 0.022%)
   - Mean Bot/WebAttack F1: **HGB** (0.722 vs 0.711)
3. → **HistGradientBoosting selected** (2 of 3).

The test results below were **not** used for selection.

> **Active model since 2026-11-13: S69** (stable HGB, `docs/S1_MODEL_COMPARISON.md`). The tables below are the Phase 1 results for B0 and RF. S69's **final** test result, from the single evaluation on 2026-11-13: macro-F1 **0.8264** (B0 0.8220); missed attacks **759** (B0 988); benign false alarms **119** (B0 100, **+19**); **Bot 0/293** (unchanged). The full per-class breakdown is in report §11.

### Test results (evaluated once)

| Metric | RandomForest | **HistGradientBoosting (selected)** |
|---|---:|---:|
| Accuracy | 0.9902 | 0.9934 |
| Macro precision | 0.8414 | 0.8077 |
| Macro recall | 0.8277 | 0.8422 |
| **Macro F1** | **0.8339** | 0.8220 |
| Weighted F1 | 0.9896 | 0.9930 |
| **Attack detection recall** (attack → any attack class) | 0.9594 (2,591 missed) | **0.9845 (988 missed)** |
| **Benign false-positive rate** (benign → any attack) | **0.010% (30)** | 0.032% (100) |

| Class (test) | RF P / R / F1 | HGB P / R / F1 |
|---|---|---|
| Benign | 0.992 / 1.000 / 0.996 | 0.997 / 1.000 / 0.998 |
| DoS | 0.999 / 0.892 / 0.942 | 0.998 / 0.933 / 0.964 |
| DDoS | 1.000 / 0.997 / 0.998 | 0.999 / 0.999 / 0.999 |
| PortScan | 0.929 / 0.995 / 0.961 | 0.913 / 0.995 / 0.952 |
| BruteForce | 0.999 / 0.964 / 0.981 | 0.999 / 0.979 / 0.989 |
| WebAttack | 0.971 / 0.947 / 0.959 | 0.747 / 0.991 / 0.852 |
| **Bot** | **0.000 / 0.000 / 0.000** | **0.000 / 0.000 / 0.000** |

**Test confusion matrix, HGB** (rows = true class, columns = predicted class, same order: Benign, DoS, DDoS, PortScan, BruteForce, WebAttack, Bot):

```
Benign      310436     50      2      5      1      8     34
DoS            568  27059     11   1277      0     97      0
DDoS            28      0  19171      0      0      0      0
PortScan        68      2      0  13466      0      3      0
BruteForce      29      0      0      0   1343      0      0
WebAttack        2      1      0      0      0    319      0
Bot            293      0      0      0      0      0      0
```

**Inference performance** (this PC, 4 logical cores):

| Model | One flow | 10,000-flow batch | File size (compressed) |
|---|---|---|---|
| HGB | median 10.8 ms | 0.27 s | 1.2 MB |
| RF | median 26.2 ms | 0.08 s | 6.3 MB |

**Out-of-scope check (not a detection claim):**
- Infiltration: the 35 valid rows are all predicted **Benign** (1 row rejected as invalid).
- Heartbleed: the 7 valid rows are all predicted **Benign** (4 rows rejected as invalid).

## 6. Important findings

1. **Bot is not detected on the test block (0/293).**
   - Every test-block Bot flow targets port 8080. On port 8080, Bot flows look like Benign flows to 8080 (there are 842 such Benign flows in train).
   - The model memorised the training Bot flows (training recall 100%) but caught only 19% of port-8080 Bot flows in validation and 0% in test.
   - Bot flows to other ports are detected 100% of the time in validation. None of them occur in the test block.
   - This confirms the original project's weak-Bot finding, and it is worse once leakage is removed.
2. **DoS Hulk drifts at the end of the capture.**
   - Validation DoS recall was 0.999; test recall is 0.933.
   - The last 15% of Hulk flows are partly predicted as PortScan (1,277), Benign (558) and WebAttack (93). This also causes most of the PortScan and WebAttack false positives.
3. **Validation did not predict test performance well.**
   - Validation macro-F1 was 0.92 and test macro-F1 is 0.82–0.83.
   - The ordered split exposes drift *within* each attack session, so the middle block (validation) is not representative of the final block (test).
   - This is a more honest estimate than a random split would give. It also means the tie-break between models had limited predictive value: on test, RF wins macro-F1 and benign false-positive rate, while HGB wins attack recall.
4. **HistGradientBoosting is unstable with balanced weights at learning rate 0.1.**
   - Validation macro-F1 peaks at 50–70 iterations, then collapses (to 0.13–0.39 by 150–200 iterations).
   - The saved model stops at 50 iterations, before the collapse. But the configuration is fragile, and a stabilised configuration is recommended (adopted in S1: the active S69 model is the stabilised HGB; see `DECISIONS_LOG.md`).
   - **S1 update:** with `l2_regularization=1.0` the curve stays flat to 300 iterations and raw scores stay ≤ 10 (B0: 327), at equal validation accuracy (`docs/S1_MODEL_COMPARISON.md`).
5. **Our numbers differ from the original report** (HGB block-split macro-F1 88.28%). The reasons: duplicates, ambiguous vectors and impossible values are removed here, and the label and split handling may differ. The two sets of results are not directly comparable.

## 7. Saved artefacts

Layout: `models/<model_version>/`, with `models/active.json` naming the version that inference loads. **Current active version (since 2026-11-13 18:11 UTC): `lensnet-hgb-stable-f69-cicids2017_v1-20261113-225200` (S69).** The previous active version, `lensnet-hgb-cicids2017_v1-20261113-035212` (B0), is preserved unchanged. Rollback: `python -m ml.activation lensnet-hgb-cicids2017_v1-20261113-035212 --reason "..."`. Every switch is backed up (`models/active.json.bak-<UTC>`) and logged (`data/metadata/model_activation_log.jsonl`).

| File | Contents |
|---|---|
| `model.joblib` | Trained HistGradientBoostingClassifier (a pickle, verified by hash before loading) |
| `preprocessor.json` | 77 input feature names (order), 69 kept features (order), 8 dropped features, training medians, rules |
| `label_mapping.json` | Class order, raw → class mapping, excluded labels |
| `model_config.json` | Estimator type, hyperparameters, feature order |
| `metrics.json` | Validation and test metrics for both models, tuning curves, latency, out-of-scope check, calibration note |
| `training_metadata.json` | Dataset version and raw-file SHA-256 (provenance), partition sizes, library versions, seed, timings |
| `manifest.json` | SHA-256 and size of every file above |
| `selection_log.json` | (S1 versions only) Protocol hash, partitions read before selection, selection inputs and rationale |

**S1 versions (saved 2026-11-13):**

| Version | What it is | Status |
|---|---|---|
| `lensnet-hgb-stable-f69-cicids2017_v1-20261113-225200` | Stable HGB (`l2_regularization=1.0`, 70 iterations), 69 features | **ACTIVE** since 2026-11-13 (owner-approved). Recommended by the S1 rule; test-evaluated once (**final**): accepted, with macro-F1 0.8264, 759 missed attacks, 119 benign false alarms and Bot 0/293 |
| `lensnet-hgb-stable-f68-cicids2017_v1-20261113-225200` | Same configuration without `Destination Port` (120 iterations) | Evidence only (measurably worse) |
| `lensnet-hgb-stable-f65-cicids2017_v1-20261113-225200` | Same configuration without the port and 3 TCP-handshake fields (80 iterations) | Evidence only (benign FPR 11%) |

Inactive: F68 and F65. All S1 versions take the same 77 inputs as B0. Removed features are listed in `preprocessor.json` under `excluded_by_design`. See `docs/S1_MODEL_COMPARISON.md`.

**S2 decision bundle (not active):** `models/s2_bundles/lensnet-s2-cp-c0-marginal-a0.01-20261113-211638/`.
- **What it adds to S69:**
  - an open-set (`unknown`) scorer, CP, which is confidence-based;
  - a calibration choice (C0: none);
  - marginal conformal sets at α = 0.01;
  - the five-outcome tier thresholds (Amendment 1 rule);
  - a drift reference.
- **What it does not change:** S69's arrays or files.
- **Safety:** hash-manifested, bound to S69's manifest, and loaded only when named explicitly by `ml.decision.pipeline.DecisionPipeline`.
- **Details:** see `docs/S2_REPORT.md`.

## 8. Inference

```python
from ml.inference import load_active_predictor
predictor = load_active_predictor()
result = predictor.predict({name: value, ...})   # all 77 input feature names
```

**Steps inside `predict`:**
1. Check the feature names exactly (no missing or extra features) and that every value is numeric.
2. `None` becomes a missing value.
3. Reject physically impossible negatives (`InvalidFeatureVectorError`).
4. Apply the saved preprocessing.
5. Run the model.

**Result fields:**
- `predicted_class`
- `is_attack`
- `scores` (one per class)
- `score_type`
- `model_version`
- `prediction_timestamp_utc`

The **scores are not calibrated probabilities**: calibration was not evaluated. A score of 0.9995 does not mean a 99.95% chance of being correct, and the Bot example above was scored 0.9995 "Benign" while being wrong.

Demo: `python -m ml.inference.predict_sample`.

---

## What the developer must understand

**How preprocessing works**
- Raw CSVs are streamed in chunks, never modified, and every value is first read as text.
- Headers are cleaned. The duplicate column is compared value by value before it is dropped. Labels are normalised (the broken dash) and mapped to 7 classes.
- Rows are then removed in a fixed, logged order: excluded labels, impossible values, ambiguous vectors, duplicates. Each removed row is saved or listed with its source file and line.
- The remaining rows are split in contiguous blocks per (file, label), and the split is checked for leakage.
- The only "learning" in preprocessing (constant features and medians) happens on the training partition. The exact same `FeaturePreprocessor` object, loaded from `preprocessor.json`, is reused at inference.

**Why the selected model was chosen**
- The approved rule, decided before seeing any test result: highest validation macro-F1, and if within 0.5 points, security tie-breakers.
- HGB and RF tied on macro-F1. HGB won 2 of 3 tie-breakers (attack recall, Bot/WebAttack F1).
- On test, the two models trade off: HGB misses fewer attacks (988 vs 2,591) but raises more false alarms (100 vs 30 benign flows) and has lower WebAttack precision. Neither model is clearly better.
- Switching models now *because of* test results would turn the test set into a tuning set, which is a form of leakage. Any change must be decided on validation evidence (see `DECISIONS_LOG.md`).

**How inference loads and uses the model**
1. `active.json` names the version (checked against path tricks).
2. Every file's SHA-256 is checked against `manifest.json` before anything is loaded.
3. The JSON preprocessor and label map are read; then the joblib model.
4. Consistency checks run: feature count, feature order and class list must all match.
5. For each flow, the input is validated, then transformed, then predicted.

Inference never imports training code; a test enforces this.

**How to read the metrics**
- *Accuracy* (0.99) is misleading here. Predicting "Benign" for everything would already score about 83%.
- *Macro-F1* averages the 7 classes equally, so the Bot failure pulls it down to about 0.82. This is the honest headline number.
- *Weighted F1* is dominated by Benign.
- *Attack detection recall* answers "of all attack flows, how many raised any alert?". A missed attack is the most dangerous error.
- *Benign false-positive rate* answers "how many normal flows caused a false alarm?" (0.032% = about 3 per 10,000 benign flows). In a busy network this still means many alerts per day.
- Always look at per-class recall and the confusion matrix, not just one number.

**Known limitations**
- Bot traffic to port 8080 is not detected: **0/293 on test for the active model S69, as for B0**.
- S69 raises **19 more benign false alarms than B0 on test** (119 vs 100), in exchange for 229 fewer missed attacks.
- Infiltration and Heartbleed are out of scope, and the model labels them Benign.
- Late-session DoS Hulk drift causes misclassifications.
- All results are from one lab dataset, CICIDS2017 (2017, simulated network). **These results do not show that LensNet is suitable for real production networks.**
- Scores are uncalibrated in the active path. S2 measured S69's top-label ECE at about 0.001, so average calibration is not the problem. **83% to 93% of S69's errors have confidence above 0.9** (every Bot error is about 0.999), so confidence cannot flag them.
- S2 open-set detection (not active) catches about 1% of an unseen PortScan family and 0% of unseen Bot or Infiltration at a 1% review budget. Unseen families mostly end as silent benign. See `docs/S2_REPORT.md`.
- `Destination Port` is a model feature, which risks the model relying on port numbers rather than behaviour.
- File order only approximates time.
- Near-duplicates (not exact duplicates) may still cross block boundaries.
- Features must be produced by a CICFlowMeter-compatible extractor with the same units and definitions. That has not been verified for any live extractor yet.
