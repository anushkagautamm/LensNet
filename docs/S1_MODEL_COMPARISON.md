# Phase 2B · S1 — Model reliability: comparison report

_2026-11-13. Results of the protocol in `docs/S1_PROTOCOL.md`._

| Item | Value |
|---|---|
| Protocol SHA-256 (recorded before training) | `3a16468396a1235d67ed3d4c7c1b67e7cf3fafa3c1cc7c39a526a4370e4397d0` |
| Protocol SHA-256 after the run | **identical**: the protocol was not edited after results existed |
| Partitions read before selection | `train`, `val_select` only (asserted in code; logged in every candidate's `selection_log.json`) |
| Partitions read in total | `train`, `val_select`, `val_calibrate`, `val` (diagnostics). **`test` was not read** (`data/metadata/test_access_log.jsonl` does not exist) |
| Active model | **unchanged**: `lensnet-hgb-cicids2017_v1-20261113-035212` (B0). Nothing was activated |
| Raw data, processed data, B0 artefacts | Verified unchanged: 8/8 raw CSV hashes match provenance, 14/14 processed-file hashes match the pre-S1 snapshot, and B0 loads with its manifest check |
| Machine-readable results | `data/metadata/s1_results.json`, `data/metadata/s1_investigations.json` |
| Run time | Training and reporting 101 min; investigations 14 min (4 logical cores) |

## 1. Summary

1. **The stable HGB (S69) does what it was meant to do.**
   - It no longer diverges: macro-F1 at iteration 300 equals the curve maximum (B0's configuration collapses to 0.13).
   - Its raw scores are bounded at 9.7, against **327** for B0.
   - It is as stable across seeds as B0.
   - **It is not more accurate.** On held-out `val_calibrate`, macro-F1 is identical to B0 (0.8555 vs 0.8555; 95% CI of the difference [−0.0002, +0.0008]). It raises 11 more benign false alarms per 155,269 benign flows (26 → 37). That difference is statistically detectable but below the pre-registered operational threshold.
2. **Removing `Destination Port` (S68) costs a real, measurable amount.**
   - On `val_calibrate`: macro-F1 −0.008, 77 more missed attacks and 103 more false alarms. All three changes are statistically and operationally meaningful.
3. **Removing the TCP handshake features too (S65) breaks the model on benign traffic.**
   - Benign false-positive rate rises from 0.02% to **11.4%** (17,715 false alarms on `val_calibrate`), mostly labelled WebAttack, Bot or BruteForce.
   - Attack recall stays at 0.99.
   - Three handshake fields alone detect 99.8% of attack flows (I3).
   - **In CICIDS2017, the attacking hosts' TCP fingerprints are what cleanly separate the minority attack classes from benign traffic.**
   - A post-hoc check (§7a, not pre-registered) shows the collapse comes mostly from **balanced class weights combined with** the missing features. The same 65 features without weighting reach `val_select` macro-F1 0.920 with a benign FPR of 0.04%, but they **halve Bot recall** and miss about 5 times as many attacks as S69.
4. **Bot is unchanged in every model.**
   - All 147 Bot flows in `val_calibrate` go to port 8080, and all are predicted Benign.
   - For 68% of validation Bot flows, the nearest training flow carries a different label.
   - This is a data and label problem. No S1 model change fixes it.
5. **The `val_select` → `val_calibrate` drop (≈ −0.10 macro-F1) is almost entirely Bot.**
   - Bot F1 falls from 0.74 to 0, which alone is −0.106 in macro-F1.
   - Every other class is stable across the two halves.
6. **Recommendation (pre-registered rule): S69, `lensnet-hgb-stable-f69-cicids2017_v1-20261113-225200`.**
   - It won on mean `val_select` macro-F1. No other candidate fell within the 0.005 tie margin, so the shortcut tie-break never applied.
   - **It is recommended as a more reliable model of equal accuracy, not as a better detector.**
   - Activation and the single test evaluation are owner decisions (§10).

## 2. Candidates and saved versions

| ID | Version (all **inactive**) | Features | Iterations k | Excluded by design |
|---|---|---:|---:|---|
| B0 | `lensnet-hgb-cicids2017_v1-20261113-035212` (active, untouched) | 69 | 50 | — |
| S69 | `lensnet-hgb-stable-f69-cicids2017_v1-20261113-225200` | 69 | 70 | — |
| S68 | `lensnet-hgb-stable-f68-cicids2017_v1-20261113-225200` | 68 | 120 | `Destination Port` |
| S65 | `lensnet-hgb-stable-f65-cicids2017_v1-20261113-225200` | 65 | 80 | `Destination Port`, `Init_Win_bytes_forward`, `Init_Win_bytes_backward`, `min_seg_size_forward` |

**Stable configuration:** lr 0.1, `l2_regularization=1.0`, `max_leaf_nodes=63`, `class_weight="balanced"`, `early_stopping=False`; random_state 42 for the saved model.

**Each version contains:**
- the usual seven files;
- `selection_log.json`: protocol hash, partitions read before selection, the selection inputs and the rationale.

All files are hashed in `manifest.json`.

**Input schema:** all three versions still require and validate **all 77 input features** in the same order as B0, so they are drop-in compatible with the predictor. Excluded features are validated, then left out of the model input. `preprocessor.json` lists them under `excluded_by_design`.

Training medians and constant-feature drops are refitted on `train`; they are identical to B0's for the 69 shared features.

## 3. Reliability gates and selection (`val_select` only)

| | G1 (F1 at 300 vs max) | G2 (max \|raw score\|) | G3 (seed range) | Seeds 42 / 43 / 44 | **Mean** |
|---|---|---:|---:|---|---:|
| B0 (information only) | **fail** (0.13 at 150 it, Reliability Review §2) | **327.3 fail** | 0.0043 pass | 0.9622 / 0.9578 / 0.9616 | 0.9605 |
| **S69** | pass (0.9602 / 0.9602) | 9.7 | 0.0053 | 0.9585 / 0.9551 / 0.9604 | **0.9580** |
| S68 | pass (0.9464 / 0.9464) | 10.0 | 0.0057 | 0.9449 / 0.9433 / 0.9491 | 0.9458 |
| S65 | pass (0.6329 / 0.6329) | 8.4 | 0.0031 | 0.6311 / 0.6295 / 0.6279 | 0.6295 |

- **Iteration choice:** the smallest k within 0.002 of the curve maximum. S69's curve rises to 0.9585 at 70 iterations and then stays within 0.002 of its maximum (0.9602) through to 300 iterations.
- **Selection:** all three passed the gates. The best mean is S69 at 0.9580. S68 is 0.012 behind, outside the 0.005 tie margin, so **S69 wins outright**. The tie-break favouring fewer shortcut features was never reached.
- **Leaf values (I4):** the largest absolute leaf value per iteration peaks at 1.1 (S69), 1.6 (S68) and 2.9 (S65) within the first 20 iterations, then falls below 0.05 over the last 50. The models converge rather than drift.

## 4. Held-out results

### 4.1 Headline (`val_select` → `val_calibrate`)

| Model | Macro-F1 | Attack recall | Missed attacks | Benign FPR | Benign false alarms |
|---|---|---|---|---|---|
| B0 | 0.9622 → 0.8555 | 0.99799 → 0.99476 | 64 → 167 | 0.028% → 0.017% | 43 → 26 |
| **S69** | 0.9585 → **0.8555** | 0.99799 → 0.99460 | 64 → 172 | 0.037% → 0.024% | 57 → 37 |
| S68 | 0.9449 → 0.8475 | 0.99592 → 0.99234 | 130 → 244 | 0.083% → 0.083% | 129 → 129 |
| S65 | 0.6311 → 0.6261 | 0.99357 → 0.98971 | 205 → 328 | 10.7% → 11.4% | 16,624 → 17,715 |

Each half has about 187,000 rows (155,267 / 155,269 benign; 31,865 / 31,871 attack).

### 4.2 Per class on `val_calibrate` (precision / recall)

| Class (support) | B0 | **S69** | S68 | S65 |
|---|---|---|---|---|
| Benign (155,269) | 0.9989 / 0.9998 | 0.9989 / 0.9998 | 0.9984 / 0.9992 | 0.9976 / 0.8859 |
| DoS (14,507) | 0.9996 / 0.9987 | 0.9993 / 0.9982 | 0.9954 / 0.9937 | 0.9924 / 0.9879 |
| DDoS (9,600) | 0.9999 / 0.9998 | 0.9998 / 0.9999 | 0.9998 / 0.9995 | 0.9975 / 0.9993 |
| PortScan (6,769) | 0.9999 / 1.0000 | 0.9997 / 1.0000 | 0.9999 / 1.0000 | 0.9999 / 1.0000 |
| BruteForce (687) | 0.9985 / 1.0000 | 1.0000 / 1.0000 | 0.9985 / 1.0000 | 0.2613 / 0.9942 |
| WebAttack (161) | 0.9877 / 0.9938 | 0.9877 / 0.9938 | 0.9029 / 0.9814 | 0.0213 / 0.9752 |
| **Bot (147)** | **0.000 / 0.000** | **0.000 / 0.000** | **0.000 / 0.000** | **0.000 / 0.000** |

On `val_select`, Bot recall is 0.644 for B0, S69 and S68 and 0.637 for S65. Bot precision is 0.87 (B0), 0.80 (S69), 0.70 (S68) and 0.01 (S65). All other classes are ≥ 0.99 recall for B0 and S69. The full confusion matrices are in `s1_results.json`.

### 4.3 Seed variants (`val_select`, information only)

| | Macro-F1 | Missed attacks | Benign false alarms |
|---|---:|---:|---:|
| B0 seed 42 / 43 / 44 | 0.9622 / 0.9578 / 0.9616 | 64 / 63 / 63 | 43 / 57 / 48 |
| S69 seed 42 / 43 / 44 | 0.9585 / 0.9551 / 0.9604 | 64 / 62 / 63 | 57 / 67 / 54 |

**The gap between B0 and S69 is smaller than either model's own seed range.** For example, B0 with seed 43 (0.9578) scores below S69 with seed 44 (0.9604).

## 5. Uncertainty: paired block bootstrap against B0

The bootstrap uses blocks of 1,000 contiguous rows, 1,000 replicates and seed 42. Each cell shows the difference (candidate − B0) and its 95% interval. **Stat** means the interval excludes 0. **Op** means the difference meets the pre-registered operational threshold: |Δ macro-F1| ≥ 0.005, or a change in missed attacks or false alarms of ≥ 10% **and** ≥ 20 flows.

| vs B0 | Half | Δ Macro-F1 | Δ Missed attacks | Δ Benign false alarms | Verdict |
|---|---|---|---|---|---|
| **S69** | select | −0.0037 [−0.0053, −0.0000] Stat, not Op | 0 [−3, +3] | +14 [+7, +22] Stat, not Op (< 20 flows) | **No operational difference** |
| **S69** | calibrate | +0.0000 [−0.0002, +0.0008] | +5 [−5, +21] | +11 [+5, +18] Stat, not Op (< 20 flows) | **No operational difference** |
| S68 | select | −0.0172 [−0.0202, −0.0003] Stat, Op | +66 [0, +196] | +86 [+61, +112] Stat, Op | **Worse** |
| S68 | calibrate | −0.0079 [−0.0106, −0.0003] Stat, Op | +77 [+3, +191] Stat, Op | +103 [+81, +127] Stat, Op | **Worse** |
| S65 | select | −0.331 [−0.369, −0.077] | +141 [+13, +342] | +16,581 [+14,755, +18,294] | **Much worse** |
| S65 | calibrate | −0.229 [−0.273, −0.070] | +161 [+18, +357] | +17,689 [+15,905, +19,476] | **Much worse** |

**Two caveats:**
- The bootstrap measures **data-sampling** uncertainty with the models held fixed. It does not include **training-seed** variance, which is about as large as the B0–S69 gap (§4.3). The small, statistically detectable S69 differences should not be read as a reliable ranking of the two configurations.
- B0 chose its iteration and leaf count on the whole validation partition (protocol §1), so these comparisons favour B0.

## 6. Calibration of raw probabilities (no calibration fitted)

| `val_calibrate` | ECE (top label, 15 bins) | Brier (multiclass) | Log-loss | Errors with confidence > 0.933 |
|---|---:|---:|---:|---|
| B0 | 0.00095 | 0.00208 | 0.0091 | 185 of 195 (95%) |
| **S69** | 0.00100 | 0.00215 | 0.0104 | 186 of 212 (88%) |
| S68 | 0.00173 | 0.00366 | 0.0163 | — |
| S65 | 0.0727 | 0.1385 | 0.2455 | — |

- The ECE is tiny only because 99.9% of rows land in the top bin with confidence ≈ 0.9999 and accuracy 0.999. **The headline ECE hides the problem that matters:** almost all mistakes are made with very high confidence, including all 147 missed Bot flows, which are confident "Benign".
- A confidence threshold on these probabilities would not catch the Bot failure. This is evidence for the S2 open-set and calibration work, which must not rely on max-softmax confidence alone.
- S69's bounded raw scores (max 9.7, against 327) are the better starting point for fitting calibration on `val_calibrate` in S2b. With scores of several hundred, the softmax saturates to exactly 0 or 1 for many rows.

## 7. Investigations

### I1 — Bot recall

| Model | `val_select` port 8080 | `val_select` other ports | `val_calibrate` port 8080 | `val_calibrate` other ports |
|---|---|---|---|---|
| B0, S69, S68 | 48 / 100 (0.48) | 46 / 46 (1.00) | **0 / 147** | (none) |
| S65 | 48 / 100 | 45 / 46 | **0 / 147** | (none) |

- **Chronologically:** validation Bot recall by decile is 1.0, 1.0, 1.0, 0.14, then **0** for the last six deciles, identically in every model. Detection stops abruptly about 35% of the way into the validation Bot block. After that point every Bot flow targets port 8080.
- **Ports:** in `train`, 52% of Bot flows go to port 8080. In `val` the share is 84%, and in test 100% (Phase 1 report).
- **Nearest neighbours (I5a):** for **68% of sampled validation Bot flows, the nearest training flow is not Bot**. Every other class's nearest-neighbour label agreement is ≥ 0.99.
- **Conclusion:** the late Bot flows are, in feature space, indistinguishable from flows labelled Benign. No S1 change (stability, removing the port, removing the TCP features) changes Bot recall at all. **No row was removed or relabelled.**
- What the fix needs is a data decision, not a model change. Options include re-examining the CICIDS2017 Bot labels on port 8080, a time-aware or session-level feature, or treating Bot as unsupported. This belongs with the owner.

### I2 — Validation → test degradation (proxy)

- Test can't be read in S1, so the proxy is `val_select` → `val_calibrate`, which is later in capture time inside every group.
- **Every model loses about 0.10 macro-F1, and Bot accounts for nearly all of it:** Bot F1 0.74 → 0 is −0.106 in macro-F1 on its own.
- DoS missed attacks rise slightly for B0 (8 → 19) and S69 (9 → 26). DoS Slowhttptest recall dips to 0.91–0.97 in deciles 4–7. Every other class is flat across the deciles.
- **Limitation:** the DoS Hulk tail drift found on test (Phase 1 report, §6.2) lies entirely in the test block. Hulk recall is 1.0 in every validation decile, so this proxy **cannot see it**. S1 therefore offers no evidence on whether S69 handles the Hulk tail better or worse than B0. Only the single test evaluation can show that.

### I3 — Shortcut dependence

| Single-group model (stable config, 100 it., `val_select`) | Macro-F1 | Attack recall | Benign FPR |
|---|---:|---:|---:|
| `Destination Port` only | 0.377 | 0.988 | 20.3% |
| `Init_Win_bytes_forward`, `Init_Win_bytes_backward`, `min_seg_size_forward` only | **0.692** | **0.998** | 6.0% |

**Share of each class's flows going to its most common destination port:**

| Class | Train | Val |
|---|---|---|
| DoS | port 80, 100% | port 80, 100% |
| WebAttack | port 80, 100% | port 80, 100% |
| DDoS | port 80, ≈ 100% | port 80, 100% |
| BruteForce | ports 21 / 22: 65% / 35% | ports 21 / 22: 65% / 35% |
| Bot | port 8080, 52% | port 8080, 84% |
| PortScan | spread (998 ports) | spread |
| Benign | spread (48,811 ports; 53, 443 and 80 lead) | spread |

**Reading:**
- Three TCP handshake fields **alone** catch 99.8% of attack flows: the attack machines in the 2017 lab have distinctive initial window sizes.
- S68 (port removed) is measurably worse. In S65 (handshake fields removed as well), benign traffic floods into the minority classes under balanced weighting; §7a shows that unweighted, it trades those false alarms for missed attacks instead. Together this is direct evidence that **part of the reported accuracy comes from lab-specific host and port characteristics**. It would not transfer to a network with different attacking hosts. This confirms finding C2 quantitatively.

**Post-hoc check (not pre-registered, no influence on selection):** is the S65 collapse caused by the removed features or by balanced class weights? Mostly by the combination of the two; see §7a.

### I4 — Numerical stability

See §3. In short:
- S69, S68 and S65 converge: leaf values shrink, F1 is flat to 300 iterations, and raw scores are ≤ 10.
- B0's configuration diverges after about 70 iterations, and the saved B0 already has raw scores up to 327.

### I5a — Near-duplicate and boundary leakage

The method: the nearest training row in log1p-standardised feature space, for up to 2,000 validation rows per class. A row counts as "near-identical" at distance < 0.01.

| Class | Val near-identical | Train→train baseline | First 10% of val block | Rest of block | Nearest-neighbour label agreement |
|---|---:|---:|---:|---:|---:|
| Benign | 9.0% | 14.3% | 10.9% | 8.8% | 0.997 |
| DoS | 5.4% | 10.9% | 6.6% | 5.3% | 0.994 |
| DDoS | 24.7% | 24.9% | 0.5% | 27.7% | 1.000 |
| PortScan | 80.6% | 85.5% | 81.1% | 80.5% | 1.000 |
| BruteForce | 19.8% | 27.7% | 18.4% | 20.0% | 1.000 |
| WebAttack | 82.6% | 76.5% | 87.1% | 82.1% | 0.997 |
| **Bot** | 18.1% | 42.9% | **44.8%** | 15.2% | **0.317** |

- **No evidence of boundary leakage.** Validation is not closer to train than train is to itself, and near-identical rows do not concentrate next to the split boundary (DDoS is the reverse).
- **Bot is the exception.** Rows next to the boundary resemble training Bot; later rows don't. This is consistent with the decay seen in I1.
- PortScan and WebAttack are highly repetitive by nature (scripted probes), so their high near-identical shares are expected, and the train→train baseline is just as high.

### I5b — Capture-file artefacts

- **Can an HGB tell which capture day a Benign flow came from?** Balanced accuracy is **0.201** against a chance level of 0.125, and 0.177 without the four shortcut features. There is only a weak day signature.
- **Per-file benign false alarms** (B0 / S69): 3–14 / 3–29 per file. They mostly go to DoS and Bot, **including Monday, which has no attacks**. False alarms do not cluster towards the same day's attack class, so there is no sign of a same-day capture artefact.

### I6 — Redundant inputs

Six pairs of model inputs are exactly identical on `train` and on `val`:
- `Fwd PSH Flags` = `SYN Flag Count`
- `Fwd URG Flags` = `CWE Flag Count`
- `Fwd Packet Length Mean` = `Avg Fwd Segment Size`
- `Bwd Packet Length Mean` = `Avg Bwd Segment Size`
- `Total Fwd Packets` = `Subflow Fwd Packets`
- `Total Backward Packets` = `Subflow Bwd Packets`

They do not hurt tree accuracy. They do split importance between twins, which matters for explanations (SHAP rerun, cardinality and ties). **Reported only; not changed in S1.**

### 7a — Post-hoc: does balanced weighting cause the S65 collapse?

**This check was added after the results were seen.** It was not pre-registered. It uses one seed and `val_select` only, and it has **no influence on selection**. Script: `ml/training/s1_posthoc_f65_weighting.py`. Output: `data/metadata/s1_posthoc_f65_weighting.json`. It read only `train` and `val_select`.

Same 65 features, same stable configuration, k = 80, with **`class_weight=None`** instead of `"balanced"`:

| F65 variant | Data | Macro-F1 | Attack recall | Missed attacks | Benign FPR | Benign false alarms | Bot recall | WebAttack recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Balanced (saved S65) | train | 0.697 | 0.9988 | 369 | 3.5% | 50,771 | 1.000 | 0.999 |
| Balanced (saved S65) | `val_select` | 0.631 | 0.9936 | 205 | 10.7% | 16,624 | 0.637 | 0.988 |
| **Unweighted** | train | 0.945 | 0.9940 | 1,770 | 0.05% | 688 | 0.505 | 0.933 |
| **Unweighted** | `val_select` | **0.920** | 0.9905 | 302 | **0.04%** | **69** | 0.322 | 0.950 |
| *S69, for reference* | `val_select` | 0.9585 | 0.9980 | 64 | 0.04% | 57 | 0.644 | 0.994 |

**Reading:**
- The S65 collapse is **mostly an interaction between class weighting and the removed features**, not a total loss of information.
- With the handshake fields gone, some benign flows become **indistinguishable from minority-class flows even on the training data**. Balanced weights make a WebAttack or Bot example count hundreds of times more than a benign one, so the model labels that whole overlap region as attack: 3.5% of *training* benign flows are false alarms.
- Without weighting, the overlap goes to Benign instead. False alarms fall to the B0/S69 level, but the minority classes pay: Bot recall halves (0.64 → 0.32), WebAttack recall drops (0.99 → 0.95), and missed attacks rise from 64 to 302.
- **So:** without the shortcut features, the 65 remaining flow statistics still separate most traffic. For the minority classes, the shortcut features were what removed the trade-off between missed attacks and false alarms. Without them, that trade-off is real and is set by the class weighting.
- **What this does not show:** whether an unweighted or partly weighted 65-feature model is a good detector. That would need its own pre-registered comparison, with weighting as a declared candidate dimension. It would also be judged on attack recall (D12) as well as false alarms. S1's recommendation is **not** changed by this check.

## 8. Is the improvement real?

| Question | S69 vs B0 |
|---|---|
| More stable training? | **Yes, decisively.** No divergence to 300 iterations; raw scores ≤ 10 vs 327; leaf values converge. |
| Statistically better detection? | **No.** `val_calibrate` macro-F1 Δ = +0.00003, with a CI that includes 0; missed attacks change n.s. |
| Statistically worse anywhere? | Benign false alarms are higher: +11 on `val_calibrate` and +14 on `val_select`, with CIs excluding 0. |
| Operationally meaningful difference? | **No.** Every difference is below the pre-registered thresholds. +11 false alarms per 155,269 benign flows is +0.007 percentage points of FPR. |
| Within training-seed noise? | Yes. The B0–S69 gap is smaller than either model's seed range. |

## 9. Limitations

- **One dataset and one lab.** No claim of generalisation beyond CICIDS2017. The reduced-feature models show the shortcut dependence; they do not show transfer.
- **The `val_calibrate` drift proxy covers Bot but not the DoS Hulk tail** (§7 I2). How S69 behaves on the test-period Hulk drift is unknown.
- **The bootstrap excludes training-seed variance** (§5).
- **B0 had seen all of validation during its own selection** (protocol §1). This is conservative for the candidates.
- **Bot has 146–147 flows per half and WebAttack 160–161.** Per-class rates for these classes move by about 0.7 percentage points per flow.
- **All models keep `class_weight="balanced"`** (pre-registered, unchanged from Phase 1). §7a shows that weighting matters a great deal once the shortcut features are removed. S1 therefore **does not establish how well a reduced-feature model could do**; it only shows that the protocol's configuration fails. The S65 result should not be cited as "the flow features are useless".
- **Calibration is not fitted in S1.** The probabilities are not decision-ready.
- **Runtime cost:** S69 has 70 trees against B0's 50, so single-flow latency should rise slightly. This was not measured in S1.

## 10. Recommendation

1. **Recommended candidate:** **S69** (`lensnet-hgb-stable-f69-cicids2017_v1-20261113-225200`), selected by the pre-registered rule.
   - Its case is **reliability**: training that cannot silently diverge if retrained, and bounded scores that S2b calibration and the S2 open-set work can use.
   - **It is not a better detector than B0.** Their in-distribution accuracy is the same.
2. **Do not adopt S68 or S65 as detectors.** They are kept as evidence of shortcut dependence, and as baselines for any future feature-robustness work. Do not run them on test either: that would only spend the test set on models already rejected on validation.
3. **Before activation** (owner decision): a **single** final test evaluation of S69, with these criteria stated now, before test is read:
   - **Accept** S69 for activation if its test macro-F1 is within 0.005 of B0's recorded 0.8220 or above it, **and** its test missed attacks and benign false alarms do not exceed B0's (988 and 100) by ≥ 10% **and** ≥ 20 flows.
   - **Otherwise keep B0 active** and record the result.
   - Either way, no further model change may be made in response to the test result.
4. **Bot needs an owner decision on data, not more modelling** (§7 I1).
4a. **If feature robustness is pursued** (decision S1-c), pre-register a new comparison of reduced-feature models with **class weighting as a declared dimension** (none / balanced / capped), judged on `val_select` and reported on `val_calibrate`, as here. §7a suggests this could recover most of the accuracy, at a cost in minority-class recall that must be stated openly.
5. **S2 must not rely on confidence alone.** Nearly all errors, including every missed Bot flow, are made at confidence above 0.93.

## What the developer must understand

**What S1 changed, and what it did not**
- Three new model versions were saved **beside** the active model. `models/active.json` still points to B0. Nothing in the inference path changes until the owner activates a version.
- `ml/splits.py` cuts validation into `val_select` (choosing) and `val_calibrate` (held-out reporting, and later calibration). `ml/data_access.py` serves both halves and records every partition load, so a script can **prove** which data it saw before choosing. The test lock is unchanged.
- `FeaturePreprocessor.fit(..., exclude=[...])` removes features from the **model input only**. Callers still send all 77 features and every one is still validated. A reduced model is therefore a drop-in replacement, and old `preprocessor.json` files still load.

**Why the stable model is "better" even though the numbers are the same**
- Gradient boosting with balanced class weights gives tiny classes (Bot, WebAttack) enormous weights. With no L2 penalty (`l2_regularization=0`), the leaf values for those classes can grow without limit. Raw scores explode, and after about 70 trees the model's predictions collapse.
- B0 escaped only because it stopped at 50 trees. Its scores already reach 327, a sign that it was close to the edge. `l2_regularization=1.0` shrinks those leaf values, so the model converges instead.
- Equal accuracy with a training process that cannot quietly break is a real improvement, but it is an **engineering** improvement, not a detection one.

**How to read the comparison**
- Compare on `val_calibrate`, not `val_select`. `val_select` was used to choose, so its numbers are slightly optimistic for the winner.
- A difference is "real" only if (a) its bootstrap interval excludes 0 **and** (b) it is big enough to matter to an operator (≥ 0.005 macro-F1, or ≥ 10% and ≥ 20 flows of missed attacks or false alarms). S69 vs B0 meets (a) for false alarms but not (b), so it is **not** an operational difference.
- Retraining the *same* configuration with a different seed moves macro-F1 by about 0.004–0.005. Any difference smaller than that is noise from the training process, whatever the bootstrap says.

**What the shortcut experiments mean**
- Three TCP handshake fields alone detect 99.8% of attacks. Remove them (and the port) and the model floods with false alarms. In this dataset, the model largely recognises **which machine** sent the traffic (the 2017 attack hosts' TCP stacks and target ports), not **what the traffic does**.
- That works inside CICIDS2017. It is exactly what would break on a different network. This is the strongest reason not to claim real-world readiness, and the strongest motivation for the S2 open-set and drift work.
- Do not "fix" this by simply deleting the features.
  - Under balanced class weights, S65 floods with false alarms.
  - Without weights (post-hoc, §7a), false alarms return to normal, but Bot recall halves and missed attacks rise roughly fivefold.
  - The handshake fields were hiding a genuine overlap between some benign flows and the minority attack classes. Removing them exposes a trade-off between missed attacks and false alarms. Class weighting decides which side the overlap falls on, which makes it a security decision, not just a tuning knob.

**Why Bot is still broken**
- After about 35% of the validation Bot session, every Bot flow targets port 8080. These flows look like flows labelled Benign: two-thirds of them have a Benign-labelled nearest neighbour in training.
- Every model gets 0% on them, with high confidence. This is a labelling or representation problem in the data. More trees, different seeds or fewer features do not touch it, and a confidence threshold will not catch it.

**What must not happen next**
- Do not run S68 or S65 on test, and do not try several models on test and keep the best. Exactly **one** final test evaluation, for the candidate the owner chooses, against the criteria in §10.3, which were written before test was read.
- Do not change the S1 protocol thresholds now that results exist. If a rule turned out to be wrong, record that and pre-register a new protocol.
- Do not remove or relabel Bot rows to improve the numbers.

---

## 11. Final test evaluation of S69 (appended after the test read)

_Approved by the owner on 2026-11-13 and run once with `python -m ml.training.s1_final_test`. **Everything above this section is unchanged since before test was read.** The first 28,284 bytes of this file hash to `b5d3598f3142f0b5d65d3e9a32ad60d030e8688036bb99ec4d9cca1146a82528`, the value recorded by the script before it loaded test. Results: `data/metadata/s1_final_test.json`._

**How the evaluation was run:**
- Test was read once, through the logged lock. `test_access_log.jsonl` has two entries from this run: features and provenance rows.
- S69 and B0 were both loaded through the hash-checked predictor.
- B0 was re-scored as a fixed comparator. Its recorded Phase 1 numbers reproduced exactly (macro-F1 0.82204, 988 missed attacks, 100 false alarms).
- `active.json` is unchanged.

### 11.1 Decision against the §10.3 criteria

| Criterion | B0 (recorded) | S69 | Change | Rule | Result |
|---|---:|---:|---:|---|---|
| Macro-F1 | 0.8220 | **0.8264** | +0.0043 | ≥ 0.8170 | pass |
| Missed attacks | 988 | **759** | −229 (−23%) | not (≥ +10% and ≥ +20) | pass |
| Benign false alarms | 100 | **119** | **+19** (+19%) | not (≥ +10% and ≥ +20) | pass, **by one flow** |

**Verdict: ACCEPT.** S69 meets the pre-stated criteria and is **eligible** for activation. **It has not been activated;** that is a separate owner decision.

### 11.2 Is the test difference real? (paired block bootstrap, S69 − B0, 374,273 rows)

| Metric | Difference | 95% CI | Statistically | Operationally (§5 thresholds) |
|---|---:|---|---|---|
| Macro-F1 | +0.0043 | [+0.0017, +0.0079] | yes | no (< 0.005) |
| Attack recall | +0.0036 | [+0.0017, +0.0062] | yes | — |
| Missed attacks | −229 | [−407, −97] | yes | **yes** (−23%, 229 flows) |
| Benign false alarms | +19 | [+7, +32] | yes | no (19 < 20 flows), **but the interval reaches 32** |
| Benign FPR | 0.032% → 0.038% | [+0.002, +0.010] pp | yes | — |

**Reading:**
- On test, S69 **misses fewer attacks**: −229, which is both statistically and operationally meaningful. In exchange it raises **slightly more false alarms**: +19, statistically real, and only just under the operational threshold. With an interval up to +32, another sample could well cross it.
- This is the same trade-off already seen on validation (§5), only larger on the detection side.
- **Caveat:** the bootstrap does not include training-seed variance (§5). On validation, S69 and B0 differed by less than their seed ranges. S69's test advantage could partly be seed luck. Seed variants were deliberately not run on test.

### 11.3 Where the change comes from (test)

| Class | B0 P / R | S69 P / R | Note |
|---|---|---|---|
| Benign | 0.9968 / 0.9997 | 0.9976 / 0.9996 | false alarms 100 → 119 |
| DoS | 0.9980 / 0.9327 | 0.9979 / **0.9456** | DoS missed 1,953 → 1,578 |
| DDoS | 0.9993 / 0.9985 | 0.9993 / 0.9985 | — |
| PortScan | 0.9131 / 0.9946 | 0.9239 / 0.9948 | false PortScan alerts 1,282 → 1,109 (mostly Hulk-tail flows) |
| BruteForce | 0.9993 / 0.9789 | 0.9978 / **0.9985** | missed 29 → 2 (SSH-Patator tail) |
| WebAttack | 0.7471 / 0.9907 | 0.7595 / 0.9907 | false WebAttack alerts 108 → 101 |
| **Bot** | 0.000 / 0.000 | **0.000 / 0.000** | 293 of 293 missed by both; all port 8080; false Bot alerts 34 → 48 |

- **DoS Hulk tail (what the validation proxy could not see, §7 I2):** recall in the last five test deciles is 0.98 / 0.97 / 0.94 / 0.93 / **0.42** for B0, against 0.98 / 0.98 / 0.97 / 0.97 / **0.50** for S69. S69 holds up somewhat better under the drift, but **the final decile still loses about half its flows.**
- **SSH-Patator:** B0's late-decile dips (0.85–0.94) almost disappear with S69.
- **Extra false alarms:** they spread across files, mostly to DoS and Bot. Monday, a no-attack day, goes from 18 to 27. They do not cluster on any attack day.
- **Calibration on test (raw, unfitted):** ECE 0.0051 → 0.0044, Brier 0.0109 → 0.0101, log-loss 0.0319 → 0.0313. Slightly better, but not meaningfully. Errors remain overwhelmingly high-confidence.

### 11.4 What this changes for the developer

- **The one test evaluation for S1 has been used.** No S1 model may now be changed, re-selected or re-run on test because of these numbers. S68 and S65 stay un-evaluated on test.
- Activating S69 would cut missed attacks by about a quarter and cost about 6 extra false alarms per million benign flows (19 / 310,536), with more reliable training. **It would not fix Bot, and it would not remove the Hulk-tail drift.**
- **If S69 is activated:** inference behaviour changes. Scores are bounded, and per-class counts shift as in §11.3. The exact flow-level disagreement rate was not measured, because measuring it would need another test read. The input contract is identical: 77 features, same order. Rollback is a one-line change to `models/active.json`, because B0's version is preserved and unchanged.
- **These results remain CICIDS2017-only.** The §9 limitations all still apply.

## 12. Activation record (appended 2026-11-13)

- **Owner approval:** S69 was activated at 2026-11-13 18:11 UTC with `python -m ml.activation`. The log entry is in `data/metadata/model_activation_log.jsonl`.
- **What was done:**
  - `models/active.json` was backed up first (`models/active.json.bak-20261113T181112378201Z`; SHA-256 `08277ef2…8caa`, identical to the previous pointer).
  - Only the pointer was changed (new SHA-256 `ecefb08b…263f`). All 31 other files under `models/` are hash-identical to the pre-activation snapshot, so B0, S68 and S65 are untouched.
- **Verification:**
  - `load_active_predictor()` returns S69 (77 inputs, 69 model features).
  - Single-flow (sequence and mapping) and batch predictions on 210 sampled `val_select` flows match the model called directly. Scores sum to 1. 3/3 malformed inputs are rejected.
  - `predict_sample` runs on the active model.
  - The smoke tests read `val_select` only, never test.
- **Rollback rehearsal (isolated copy of `models/`):** switching to B0 loads B0, and its predictions are identical to the project's B0 on 188 validation rows. Switching back to S69 also works. The project pointer was not touched during the rehearsal.
- **The test evaluation in §11 is final.** No retraining, tuning or threshold change may be based on it.
- **Known costs carried into production use:**
  - **Bot recall is 0/293 on test** (unchanged from B0).
  - **S69 raises 19 more benign false alarms than B0 on test** (119 vs 100).
  - The Hulk-tail drift remains.
