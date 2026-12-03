# Phase 2B · S2-F — Fused confidence-and-distance open-set scorer: pre-registered protocol (FROZEN)

**Status: APPROVED BY THE OWNER AND FROZEN, 2026-11-16 (revision 1, including the owner's G3 edit).**
- **Frozen before any implementation or run.** No fused score had been computed when this file was frozen.
- **The SHA-256 of this file is recorded in `DECISIONS_LOG.md`.** Every S2-F result file must carry that hash. Any later edit is detectable and makes the file no longer this protocol.
- **Changes after freezing are made only by a separate, hashed amendment,** following the S2 Amendment 1 practice. This file is never edited.
- Numbers marked *(proposed)* were approved as written and are now fixed.

**Origin:** owner decision S2-b, option 3 (2026-11-14), following `docs/S2_REPORT.md` §2.3 and §9.

**Fixed context:**
- **S69** (`lensnet-hgb-stable-f69-cicids2017_v1-20261113-225200`) stays the active model and is not modified.
- The S2 bundle `lensnet-s2-cp-c0-marginal-a0.01-20261113-211638` is preserved unchanged and is not activated.
- **The test set stays locked.** It is not read, not even to count rows.

**Out of scope: drift monitoring.**
- S2-F does **not** change, validate or recalibrate the D4 conformal martingale, or any other S2 drift detector (D0–D5).
- No drift stream is run, and no drift result from S2 is re-interpreted.
- If FUSE-MIN were adopted later, how it affects D4 would need its own separately pre-registered evaluation.

---

## 1. Question and hypotheses

**Question:** does combining S69's confidence with feature-space distance detect unseen attack families better than either signal alone, without flagging more unfamiliar benign traffic and at an acceptable cost?

- **H0:** the fused scorer is no better than the best of MSP, CP and KNN10-F69.
- **H1:** the fused scorer is better on both ranking (AUROC) and detection at the review budget.

**No improvement is assumed.** S2 suggested that the two signals fail on different families: confidence fails on PortScan, distance fails on WebAttack, and both fail on Bot. That is the reason for testing fusion. It is not evidence that fusion works, because the hypothesis was formed by looking at the same validation folds that this study will reuse (§9).

**Expected outcomes, stated before any result:**
- **Bot:** no meaningful gain is expected. Both components score it below AUROC 0.85 on `val_select` (MSP 0.843, KNN10-F69 0.627), and every S2 scorer detected 0% of it at the 1% budget.
- **PortScan at the operating point:** a gain may not happen. In S2, KNN10-F69 ranked unseen PortScan above 98.4% of known flows, yet caught only 1.2% of it at the 1% budget. The long tail of unusual *known* traffic sets the threshold, and fusion does not remove that tail.
- **Even a clear ranking gain may not turn into detection at the operating point.** This is why detection at the budget is a separate primary endpoint (P2).

---

## 2. Data roles (unchanged from S2)

| Data | Role |
|---|---|
| `train` | Fitting the LOCO classifiers, the leave-one-file-out classifiers, and the kNN reference sets |
| `val_select` | Primary estimates (§7). **No selection happens in this study** (§3.4), so `val_select` is used only to evaluate |
| `val_calibrate` | Conformal calibration and thresholds by the S2 two-fold cross-fit (fold A/B rule unchanged), plus replication of the `val_select` estimates |
| Out-of-scope rows (36 Infiltration, 11 Heartbleed) | Reporting only |
| `test` | **Locked.** `ml.data_access` records every partition read, and the script aborts if `test` appears |

**Seeds:** 42 for classifiers and bootstraps, 0 for subsamples (as in S2).

---

## 3. The fused scorer (fixed now)

### 3.1 Components

Both components are converted to **conformal p-values** against known flows. A small p means the flow is unusual compared with the calibration flows.

| Component | Raw score (higher = more unusual) | p-value |
|---|---|---|
| **Confidence: p_conf** | 1 − max softmax probability of the classifier (the MSP score) | Marginal conformal p-value: p = (1 + #{calibration scores ≥ s}) / (n + 1), against **all** known flows of the calibration reference. §3.5 defines which flows form that reference in each experiment |
| **Distance: p_dist** | KNN10-F69, the distance to the 10th nearest **`train`** reference row, exactly as in S2 (same feature transform, same reference rule: a stratified `train` subsample with up to 50,000 Benign rows and up to 10,000 rows per other class, seed 0, held-out class excluded) | Marginal conformal p-value, computed the same way against the same calibration reference |

The kNN **neighbour** reference (`train` rows) and the conformal **calibration** reference (validation rows) are different sets. The neighbour reference only defines the raw distance score. The calibration reference turns raw scores into p-values.

### 3.2 Merging rule (primary, the only scorer that can be accepted)

**FUSE-MIN:** p_fuse = min(1, 2 · min(p_conf, p_dist)). The open-set score is 1 − p_fuse.

**Why this rule:**
1. **It matches the structure of the hypothesis.** S2 suggests each unseen family is visible to *at most one* component. A flow should therefore be flagged when **either** signal finds it extreme, which is OR logic. The minimum does this.
   - Averaging p-values behaves like AND: a flow needs to be unusual on both signals. Under the hypothesis, that would discard exactly the flows fusion is meant to recover.
2. **It stays a valid p-value whatever the dependence between the components**, under the assumptions in §3.5. Twice the minimum is the Bonferroni merging rule. The two signals are clearly correlated, and the rule needs no independence assumption. "Flag when p_fuse ≤ α" therefore keeps its meaning: at most about α of exchangeable known flows are flagged.
   - **The study itself does not depend on this property.** Its thresholds are empirical percentiles (§5, E2), and realised flag rates are always reported.
   - The property matters only for how a deployed `unknown` threshold would be read. D4 is out of scope (see the opening section).
3. **It has no fitted parameters:** no weights, no k, no feature-space choice. The only degree of freedom is the choice of rule, and that choice is made here, before any result.
4. **The cost is stated in advance.** The 1% budget is effectively shared between the two signals, roughly 0.5% each minus their overlap. Each component alone therefore sees a tighter threshold than it did in S2.

**Why confidence enters through MSP rather than CP:**
- In S2, MSP ranked better than CP on both halves: mean AUROC 0.932 against 0.926 on `val_select`, and 0.953 against 0.949 on `val_calibrate`.
- MSP also caught more at the operating point: WebAttack recall 0.994 against 0.875.
- MSP is the simpler score.
- **This choice uses S2 results and is therefore disclosed as a source of optimism (§9).** The CP-based variant is run as ablation A2, so the effect of this choice is visible. A2 cannot be promoted.

### 3.3 Alternatives considered and rejected

| Alternative | Reason rejected |
|---|---|
| Learned stacker (for example, logistic regression on the two scores) | It needs "unknown" labels, which exist only as LOCO families. With 6 families, weights would be trained and judged on the same few families. It adds fitted parameters exactly where the overfitting risk is largest |
| Fisher's method | Assumes the components are independent, which they are not. The flag rate would no longer mean what τ_unk assumes |
| Fused score with a tuned weight w·p_conf + (1 − w)·p_dist | A weight chosen on these folds is selection on seen results |
| kNN with a different k, or another feature space | KNN10-F69 is fixed by S2 and by the owner's comparator list. Changing it would be tuning |

### 3.4 No selection step

- FUSE-MIN is the only candidate. Ablations (§4) are reported but **cannot be promoted**, whatever their numbers.
- If FUSE-MIN fails, the outcome is "fusion as specified did not pass". It is not a prompt to try a different variant on the same folds.

### 3.5 Conformal validity: assumptions and limits

This section applies to **both** marginal p-values (p_conf and p_dist), to the CP comparator, and to every p-value-based ablation.

1. **The score function is fixed before calibration.**
   - The classifier and the kNN neighbour reference are fitted on `train` only.
   - No calibration or evaluation row influences the raw score function.
2. **The calibration reference holds known flows only.**
   - **E1/E2 (LOCO):** rows of the held-out family are removed from the calibration reference using their labels. The reference stands in for labelled historical traffic, which by definition contains no examples of a family that has never been seen.
   - **E3 and E4:** every class is known, so the reference is every row of the designated calibration rows.
   - The 47 out-of-scope rows are never in any reference.
3. **A scored flow is never in its own calibration reference.** A flow whose score sets a threshold is also never in the reference used to compute that score. The sets used in each experiment:

   | Use | Scored flows | Calibration reference |
   |---|---|---|
   | E1 threshold-free metrics (AUROC, FPR at 95%) | Every flow of cross-fit fold A of the half | Known flows of fold B |
   | | Every flow of fold B | Known flows of fold A |
   | | *This is the S2 rule, unchanged; it keeps G0 comparable* | |
   | E2 operating point | Threshold-setting flows: known flows of sub-fold F2 of the fit fold F | Known flows of sub-fold F1 of F |
   | | Evaluated flows: every flow of the other fold E | Known flows of F1 |
   | | *The evaluated fold contributes nothing to its threshold* | |
   | E3 held-out benign | Threshold-setting flows: `val_select` flows from other files in fold A | Those flows in fold B, and vice versa |
   | | Evaluated `val_calibrate` flows | The same reference as the threshold flows in that direction |
   | E4 deployment form | Flows of the `val_calibrate` evaluation fold | Every flow of the fit fold |
   | | Fit-fold flows (to set τ_unk) | Every flow of the evaluation fold |
   | | *The S2 bundle rule, unchanged; see the E4 disclosure* | |

4. **Super-uniformity.** Suppose a known flow and the flows of its calibration reference are **exchangeable**, and the score function is fixed as in point 1. Then P(p ≤ t) ≤ t for every t in [0, 1].
   - This holds for each component separately.
   - Bonferroni merging (2 · min) keeps the property under **any** dependence between the components, by the union bound. FUSE-AVG (2 · mean) also keeps it.
   - The guarantee is **marginal over known flows**. It is **not** per class: some classes (for example, Benign on unusual ports) can be flagged above α while others are flagged below.
   - It says **nothing** about unseen-family flows. There is no detection guarantee.
5. **Ties are handled conservatively.** p-values are non-randomised. Reference scores **equal** to the scored value count as "≥", and the "+1" sits in both numerator and denominator. Both choices can only make p larger.
   - There is no smoothing and no random tie-breaking.
   - MSP has many exact ties at the confident end (probability 1.0). That makes p coarse there, which matters little because flags occur at the unusual end.
   - In AUROC, tied scores receive average ranks, as in S2.
6. **Where the assumption is known to be violated here:**
   - **The cross-fit folds are capture-order halves.** Fold B and sub-fold F2 are later in time than fold A and sub-fold F1, so they are not exchangeable with them. S2 already saw the effect: known→`unknown` was 1.41% against a nominal 1% (B→A).
   - Nominal rates are therefore treated as approximate, and **realised** known-flag rates are reported for every threshold.
7. **No guarantee under drift.** No validity is claimed for traffic from another time, another network, or a changed environment. That includes any deployment.

---

## 4. Comparators and ablations

| ID | Role | Definition |
|---|---|---|
| **MSP** | Comparator (best S2 baseline) | 1 − max softmax probability of the LOCO classifier |
| **CP** | Comparator (the scorer in the current S2 bundle) | As in S2: class-conditional conformal p-value, by predicted class |
| **KNN10-F69** | Comparator (best S2 feature-space scorer) | As in S2 |
| A1 FUSE-AVG | Ablation: AND-style merging | min(1, 2 · mean(p_conf, p_dist)), which is also valid under any dependence |
| A2 FUSE-MIN-CP | Ablation: confidence through CP | As FUSE-MIN, with the CP p-value in place of p_conf |
| A3 FUSE-MIN-F65 | Ablation: no host-fingerprint features | As FUSE-MIN, with KNN10-F65 in place of KNN10-F69 |

---

## 5. Experiments

### E1 — Leave-one-class-out (LOCO), one result per unseen family

- **Folds:** the six attack classes **DoS, DDoS, PortScan, BruteForce, WebAttack and Bot** are each held out in turn.
- **Classifier:** the S69 configuration, retrained without the held-out class. This is the same deterministic training as S2 (70 iterations, seed 42).
- **Reference set:** the S2 rule, excluding the held-out class.
- **p-values for the threshold-free metrics (M1, M2) on `val_select` and `val_calibrate`:** computed by two-fold cross-fit inside each half. Each fold's flows are scored against the **known** flows of the other fold, as CP was in S2 (§3.5, point 3). The metric is then computed once over all flows of the half.
- **p-values for the operating point:** computed under the E2 rule.
- **Reporting:** every metric is reported **per family**, and the mean over families is shown alongside. **PortScan, Bot and WebAttack** get their own acceptance rows (§8, G2).

### E2 — Detection at the review budget, per family

**One rule for both halves (revision 1).** S2 set the `val_select` threshold in-sample and cross-fitted it on `val_calibrate`. S2-F cross-fits on **both** halves, so the decisive `val_select` numbers are no longer in-sample.

**Folds.** Each half is split into cross-fit folds A and B (the S2 rule). Each fold is split again into sub-folds 1 and 2 by the same rule: the first ⌊n/2⌋ rows of every (file, raw label) group of that fold in capture order go to sub-fold 1, the rest to sub-fold 2. This gives A1, A2, B1 and B2.

**Two directions per half and per LOCO fold:**
- **Evaluate B with fit fold A** (written A→B).
- **Evaluate A with fit fold B** (B→A).

In each direction, F is the fit fold and E is the evaluated fold.

| Scorer type | Flows that set τ_F | τ_F | Flows evaluated |
|---|---|---|---|
| Raw-score scorers (MSP, KNN10-F69) | **Known** flows of F (F1 ∪ F2), scored with no calibration step | The 99th percentile (the S2 `threshold_for_rate` rule: ≤ 1% of those flows exceed τ) | **All** flows of E: known flows give the realised known-flag rate, held-out-family flows give recall and fates |
| p-value scorers (FUSE-MIN, CP, A1–A3) | **Known** flows of F2, scored against the known flows of F1 | Same rule | All flows of E, scored against the known flows of F1 |

**Properties of this rule:**
- **E contributes nothing to τ_F:** no rows, no labels, and no calibration reference.
- **Labels are used only where deployment would have them.** The held-out family is removed from the threshold-setting set and from the calibration reference of the fit fold (§3.5, point 2).

**Combining the directions:**
- **Recall per family:** the flagged held-out-family flows of both directions are pooled and divided by the pooled number of held-out-family flows. The same pooling is used for fates and flag rates.
- **Each direction is also reported on its own.**
- **P2 on `val_select`:** uses the pooled value.
- **P2 on `val_calibrate`:** requires the sign in **each** direction (§8).

**The realised known-flag rate on E is reported for every scorer and direction.** It can differ from 1% because the folds are not exchangeable (§3.5, point 6). Recall comparisons are made at these realised rates, and the rates sit beside them in the report.

**Comparability with S2:**
- The threshold-free metrics, and therefore G0, are unaffected.
- For raw-score scorers, the `val_calibrate` operating point is the S2 rule itself.
- For p-value scorers, S2 computed the fit-fold scores against the evaluated fold. S2-F does not, so CP's operating-point numbers will differ slightly from S2 §2.2.
- **For continuity only**, the report adds a descriptive table that applies the S2 rules exactly (in-sample on `val_select`; S2 cross-fit on `val_calibrate`) to every scorer. That table decides nothing.

**Sensitivity (descriptive only):** budgets of 0.5% and 2%, under the same rule.

**Fate of unseen-family flows:** flagged `unknown`; not flagged but alerted as another attack; silent benign.

### E3 — Unfamiliar benign traffic

1. **Held-out benign traffic evaluation** (leave one file's Benign rows out), for each of the 8 capture files F:
   - **What this is, and what it is not.** It measures how often benign traffic from a capture day that the classifier saw **no benign flows from** is flagged. It is **not** a fully independent held-out-file test.
     - **F's attack rows stay in classifier training.** Several attack classes come only from one file. For example, every BruteForce row is from Tuesday, so dropping all of F would remove a whole class.
     - Through those attack rows, the classifier still sees part of F's environment: the same day, the same victim hosts, and the same network conditions.
     - F's benign traffic is therefore only **partly** unfamiliar to the confidence component. The measured flag rates probably **understate** what traffic from a truly new network would produce.
     - The distance component's neighbour reference drops **all** of F's rows, as in the S2 supplementary probe. The two components are therefore held out unequally, and this is reported with the results.
   - **Classifier component:** an S69-configuration classifier retrained on `train` without F's Benign rows (all of F's attack rows kept).
   - **Distance component:** the neighbour reference is rebuilt without any rows from F (the S2 supplementary probe, unchanged).
   - **Raw-score scorers (MSP, KNN10-F69):** τ is the 99th percentile of the raw score on `val_select` flows from the other files. This is the S2 probe rule unchanged, and it lets KNN10-F69 reproduce `s2_supplementary_probe.json` (G0).
   - **p-value scorers (FUSE-MIN, CP).** *Proposed change (revision 1): a technical defect fix that needs owner approval.*
     - **The defect.** Revision 0 calibrated the p-values on the other files' `val_select` flows, then set τ on those **same** flows. Each threshold-setting flow was therefore in its own calibration reference, which breaks §3.5, point 3.
     - **The fix.**
       - Let C be the `val_select` flows from files other than F, and C_A and C_B its parts in the S2 folds A and B.
       - **Direction 1:** the calibration reference is the flows of C_B. τ is the 99th percentile of the C_A flows' scores against C_B. The evaluated `val_calibrate` flows are scored against C_B.
       - **Direction 2:** the same with A and B swapped.
     - **Reported for each file:** the Benign flag rate in direction 1, in direction 2, and the mean of the two. The mean is **descriptive only**; G3 is judged on the direction-specific rates (§8).
     - **What does not change:** the probe's data, files, classifiers, references and the 5% line. Only the calibration bookkeeping is fixed.
   - **Report:** the flag rate on F's `val_calibrate` Benign flows, against the rate on the other files' Benign flows, with counts.
   - **Scope:** run for FUSE-MIN, MSP, CP and KNN10-F69. For MSP and CP this is the first measurement, because only now does their classifier exclude F's benign traffic. The disclosure above applies to them.
2. **Unseen destination ports:** the flag rate on `val_calibrate` Benign flows whose port never occurs in `train` Benign, against flows on seen ports. Uses deployment-form scorers (E4) and cross-fitted τ_unk.
3. **Out-of-scope rows** (Infiltration, Heartbleed): the tier outcome per row under FUSE-MIN, set beside the S2 CP bundle. Descriptive only, given 47 rows.

### E4 — Tier policy and review workload (deployment form, full S69)

- **Deployment-form fused scorer:** S69 (all classes) supplies the confidence. The kNN reference is the S2 rule with all classes included. Both p-values are calibrated on known flows of the `val_calibrate` fit fold.
- **Everything else is unchanged from the S2 bundle:** the five-outcome tier policy, the Amendment 1 thresholds, and conformal marginal@0.01. Only the `unknown` rule's score changes. Results are cross-fitted A→B and B→A.
- **Calibration bookkeeping is the S2 bundle rule, kept so that the CP comparison is like-for-like (§3.5, point 3).**
  - Evaluation-fold flows are scored against the fit fold.
  - The fit-fold flows that set τ_unk are scored against the evaluation fold.
  - No flow is in its own reference, and no evaluation-fold labels are used, since every class is known.
  - **Disclosure:** the evaluation fold's unlabelled features do enter τ_unk through that reference. CP and FUSE-MIN are treated identically, and the effect is expected to be small.
- **Reported:**
  - per-class tier distribution, and silent misses (attack flows ending in `benign`);
  - known→`unknown` rate and benign→`known_attack` rate;
  - **review workload:** `unknown` + `uncertain` flows per 10,000 flows, overall and per capture file, and the share of the review queue that is truly attack;
  - all of the above beside the S2 CP bundle's numbers, recomputed in the same run.
- **No new bundle is saved** in this study. Building one would be a separate, approved step.

### E5 — Overhead and compatibility with S69

- **Overhead:** measured with the `s2_overhead` method on this PC, with no other heavy process running.
  - Median single-flow latency over 500 calls after 20 warm-up calls, and time for a 10,000-flow batch.
  - Compared: S69 alone; S69 + the current CP pipeline; S69 + the FUSE-MIN pipeline (in memory).
  - Memory: the size of the kNN reference and the calibration arrays.
- **Compatibility:**
  - S69's probabilities and argmax are bit-identical with and without the fusion layer.
  - The same five outcomes are produced, and `invalid` flows are never scored.
  - S69's preprocessor is reused unchanged.
  - The S69 model files and `active.json` are hash-checked before and after the run.

---

## 6. Metrics

| # | Metric | Where |
|---|---|---|
| M1 | AUROC (unseen family against all known flows), per family and mean | E1 |
| M2 | FPR at 95% unknown recall | E1 |
| M3 | Unknown recall at the cross-fitted 1% threshold (E2 rule), with the realised known-flag rate (and at 0.5% and 2%, descriptive) | E2 |
| M4 | Fate of unseen flows: flagged / alerted as another attack / **silent benign** | E2 |
| M5 | Benign false-flag rate; known-class macro-F1 drop | E2 |
| M6 | Held-out-file Benign flag rate, and its ratio to other files | E3 |
| M7 | Unseen-port Benign flag rate | E3 |
| M8 | Tier distribution, silent misses, D12 rates, review queue per 10,000 flows and its attack share | E4 |
| M9 | Single-flow median latency, 10k batch time, added memory | E5 |

---

## 7. Statistical analysis

### 7.1 Paired, class-stratified block bootstrap (revision 1)

S2 resampled 1,000-row blocks across a whole half and averaged with `nanmean`. A small family such as Bot (146 `val_select` rows) or WebAttack (160) could be missing from a replicate. That family was then silently dropped from the mean, which changes the family weights. S2-F replaces that scheme with the rules below. S2's own intervals are not recomputed.

1. **Strata.** Each half is resampled separately. Within a half, a stratum is one (sub-fold, true class) cell: 4 sub-folds (A1, A2, B1, B2, §5 E2) × 7 classes = 28 strata.
2. **Block formation.**
   - Within each stratum, rows keep their stored order: the order in the partition file, the same order S2 used.
   - They are cut from the start into blocks of L_s = min(1,000, max(1, ⌊n_s / 20⌋)) rows, where n_s is the stratum size. So a stratum has at least 20 blocks, unless it has fewer than 20 rows, in which case L_s = 1.
   - **Why this is "separately within each LOCO fold":** strata are by true class, so in every LOCO fold no block ever mixes the held-out family's rows with known rows, and no block crosses a fold or sub-fold boundary.
3. **Incomplete final block.**
   - A stratum's last block keeps its remainder of 1 to L_s rows.
   - It is drawn with the same probability as every other block.
   - There is no truncation, padding, merging or wrap-around.
   - A replicate draws b_s = ⌈n_s / L_s⌉ blocks per stratum with replacement, so its stratum size can differ from n_s by less than L_s. All metrics are rates, so this is harmless.
4. **Pairing.**
   - Each replicate makes **one** draw per stratum: `numpy.random.default_rng(42)`, strata visited in a fixed order (half, sub-fold, class), 1,000 replicates.
   - That same draw is applied to **every scorer** (paired) and to **all six LOCO folds**.
   - **Why the draw is shared across LOCO folds:** the folds share their known rows. Sharing keeps the real dependence between family metrics. Independent draws per fold would understate the variance of the mean.
5. **What is recomputed inside a replicate.**
   - Every metric.
   - Every E2 threshold τ_F, from the resampled threshold-setting rows of F.
   - **Fixed across replicates:** the classifiers, the kNN neighbour references, the conformal calibration references, and therefore every score.
   - **What the intervals do not include:** variability from retraining the classifiers or redrawing the references. They are conditional on the fitted components.
6. **Equal family weighting.** Every "mean over families" is (1/6) · Σ_c m_c, so each of the six families has weight 1/6 whatever its size. This applies to point estimates and to every replicate.
   - A difference of means is the mean of the per-family differences.
7. **Undefined metrics.**
   - Stratification guarantees that every family, and the known flows, are present in every replicate and in both directions.
   - **Before any scoring**, the script checks that all 28 strata of both halves are non-empty. If one is empty, it stops; that is a protocol defect, handled by amendment.
   - If any metric is still undefined (NaN) in a point estimate or a replicate, the script **stops**. Undefined values are never averaged away (no `nanmean`), and replicates are never dropped or redrawn.
8. **Intervals.** Percentile intervals over the 1,000 replicates (NumPy's default linear interpolation).
   - 95%: the 2.5th and 97.5th percentiles.
   - Bonferroni 98.33%: the 0.833rd and 99.167th percentiles.
9. **Known limitation.** Small families get short blocks (L_s = 1 to about 20). Serial dependence between consecutive flows of those families is only partly captured, so their intervals may be **too narrow**.
   - This matters most for the per-family claim rules (G2b, G2c), which are stated as one-sided "may claim" rules. The report repeats this caveat next to any such claim.
   - No bootstrap is applied to E3, E4 or E5. Those are point estimates with counts.

### 7.2 Comparisons

- **Primary comparisons:** FUSE-MIN against each of MSP, CP and KNN10-F69, on mean AUROC (P1) and mean recall at 1% (P2).
  - That is **3 comparisons per endpoint**, so Bonferroni-adjusted **98.33%** two-sided intervals are used.
- **Per-family comparisons:** 95% intervals, reported for all 6 families and all 3 comparators. These are **descriptive**, except for the G2 rows in §8.
- **Replication:** every primary estimate is recomputed on `val_calibrate`. There, the requirement is the **sign** of the estimate (§8), not a second significance test.
- **Ablations:** point estimates and 95% intervals. Ablations are never tested for acceptance.

---

## 8. Acceptance criteria (fixed before any experiment)

**Overall verdict:**
- **ACCEPT as candidate:** every criterion passes. FUSE-MIN may then be *proposed* to the owner as the `unknown` scorer for a future bundle. **This is not activation.**
- **PARTIAL:** P1 passes but P2 does not, meaning better ranking without better detection at the budget. Fusion is **not** recommended for deployment, and the result is reported as is.
- **REJECT:** anything else.
- **Whatever the verdict, nothing is activated.** If a target is missed, the gap is reported; nothing is re-tuned to close it.

| # | Criterion | Pass if |
|---|---|---|
| **G0** | Reproduction gate | The MSP, CP and KNN10-F69 per-family AUROCs reproduce `data/metadata/s2_openset.json` to within 1e-6 on both halves. The KNN10-F69 file probe reproduces `s2_supplementary_probe.json`. **The script checks this before it computes any fused score, and stops if it fails** |
| **P1** | Ranking (primary) | For **each** comparator (MSP, CP, KNN10-F69): the 98.33% interval for the difference in mean `val_select` AUROC (FUSE-MIN − comparator) lies entirely above 0, **and** the `val_calibrate` estimate is > 0 |
| **P2** | Detection at the budget (primary) | The same test for mean recall at the cross-fitted 1% threshold (§5, E2 rule, used on both halves): the 98.33% interval on `val_select` (directions pooled) lies entirely above 0, **and** the `val_calibrate` estimate is > 0 in **each** direction |
| **G1** | No family sacrificed | For every family, FUSE-MIN's AUROC is no more than **0.02** *(proposed)* below the better of MSP and KNN10-F69 for that family, on both halves |
| **G2a** | WebAttack (where distance fails) | FUSE-MIN's recall at 1% is no more than **5 percentage points** *(proposed)* below MSP's, on both halves |
| **G2b** | PortScan (where confidence fails) | **Reported with intervals, no pass mark.** An improvement may be claimed only if the 95% interval against each comparator lies entirely above 0 |
| **G2c** | Bot | **Reported with intervals, no pass mark.** The same rule applies to any claim of improvement. No gain is expected (§1) |
| **G3** | Unfamiliar benign | FUSE-MIN's held-out-file Benign flag rate (§5, E3) is ≤ **5%** (the S2 line) **in each of the two cross-fit directions for every one of the 8 held-out files**. Equivalently, the maximum of all 16 file-direction rates is ≤ 5%. The per-file mean of the two directions is reported but plays no part in this gate. Unseen-port rates are reported |
| **G4** | D12 targets (deployment form) | Known→`unknown` ≤ 1% **and** benign→`known_attack` ≤ 0.05%, in **both** cross-fit directions. The review workload is reported beside the CP bundle; it has no separate pass mark, because its limit is the S2-c owner decision |
| **G5** | Overhead | Single-flow median **and** 10k batch time ≤ **2×** *(proposed)* those of S69 + the current CP pipeline, measured in the same run. Added memory ≤ **250 MB** *(proposed)* |
| **G6** | Compatibility | Every check in E5 passes. The S69 files, `active.json` and the S2 bundle hashes are unchanged |
| **G7** | Hygiene | Determinism (one fold scored twice, identical); `test` absent from the partitions read; the protocol hash matches |

---

## 9. Risk of overfitting the existing validation folds

**The problem.** Every partition this study can use has already been seen.
- S2 computed MSP, CP and KNN10-F69 on these exact folds. The idea of fusing them came from reading those per-family results.
- Testing that idea on the same folds is circular to some degree. A combination of two signals can look complementary on 6 particular families by chance.
- The choice of MSP over CP (§3.2) was also informed by S2 numbers.
- The result will therefore be **optimistically biased**, by an amount this study cannot measure.

**There is no clean data to confirm on:**
- the test set is locked;
- the out-of-scope rows are only 47 and were already viewed in S2;
- new data (another dataset or a new capture) would need separate owner approval for downloads or capture.

**What this protocol does to limit the bias:**

1. **One candidate, fixed now, with no fitted parameters.** There is no selection among variants, and ablations cannot be promoted (§3.4).
2. **Comparators are reproduced exactly** (G0). The baselines therefore cannot drift in the fused scorer's favour.
3. **Conservative statistics:** Bonferroni-adjusted intervals, and both halves must agree in sign.
4. **Two primary endpoints**, including the operating-point endpoint that S2 showed to be hard. A ranking gain alone does not pass.
5. **Expected failures are stated in advance** (Bot, and possibly PortScan at the budget). A miss there is not a reason to change anything.
6. **Single run.** The full study runs once, after a smoke run on a subsample.
   - If a logical defect in a rule is found, it is handled as Amendment 1 was in S2: written and hashed before any re-run, with both results reported.
   - A disappointing number is never treated as a defect.
7. **Reuse budget.** This is declared the **last open-set scorer comparison on these validation folds**. Any further scorer change needs new, independent data.
8. **Claim limits.** Even an ACCEPT is reported as "passed on reused validation data". It is weaker evidence than a fresh holdout. Before any claim beyond this lab, **confirmation on independent data is recommended**, which would be a separate owner decision.

---

## 10. Order of work and stop rules

1. **Implement** new modules only: `ml/openset/fusion.py` (p-value conversion and merging rules) and `ml/training/s2f_fusion.py` (the experiments). Existing modules are imported, not rewritten.
2. **Unit tests**, including:
   - the merging rules on hand-worked cases;
   - under a synthetic null, with **strongly correlated** components, the flag rate at α is ≤ α (up to sampling error);
   - determinism;
   - code constants equal the protocol values;
   - **revision 1 rules:**
     - no scored flow appears in its own calibration reference, and the evaluated fold contributes nothing to its E2 threshold (§3.5, point 3);
     - p-values are conservative at ties, and super-uniform on exchangeable synthetic data;
     - bootstrap blocks never cross a stratum, and the incomplete final block is kept;
     - a NaN metric stops the run;
     - family weights are equal.

   The full test suite must pass.
3. **Smoke run** on a subsample, writing only to the scratchpad.
4. **Full run**, executed once, in the background and one stage at a time, in this order:
   1. E1/E2, starting with the G0 gate;
   2. E3;
   3. E4;
   4. E5 last, with nothing else running.
5. **Report:** `docs/S2F_REPORT.md`, including the section "What the developer must understand". The project docs are updated.

**Stop rules:**
- If G0 fails, stop before any fused score exists, then investigate and report.
- If any integrity check fails (S69 files, `active.json`, the S2 bundle, the test-access log), stop and report.

---

## 11. Artefacts

| Kind | Items |
|---|---|
| New result files (each refuses to overwrite) | `data/metadata/s2f_fusion.json` (E1–E4), `data/metadata/s2f_overhead.json` (E5) |
| New code | `ml/openset/fusion.py`, `ml/training/s2f_fusion.py`, plus tests |
| **Not created** | Any model, any bundle, any change to `active.json`, to S69, to B0 or to the S2 bundle |

---

## 12. Compute estimate (this PC: 4 logical cores, 12 GB RAM)

| Stage | Work | Estimate |
|---|---|---|
| E1/E2 | 6 LOCO retrains; KNN10 on F69 and F65 | About 1.5 h |
| E3 | 8 leave-one-file-out retrains plus kNN. The S2 supplementary probe alone took 80 min | About 2 h |
| E4 + E5 | Tier policy and overhead | About 20 min |
| **Total** | Run sequentially in the background | **About 4 h** |

---

## 13. What approval authorises, and what it does not

**Authorises:**
- implementing §10 (new modules and tests);
- a smoke run;
- one full run on `train`, `val_select` and `val_calibrate`;
- writing the result files and the report;
- updating the docs.

**Does not authorise:**
- reading the test set;
- saving or activating a bundle;
- changing S69, B0, `active.json` or the S2 bundle;
- installing software;
- downloading data;
- live capture.

---

## 14. Revision history

**Revision 0 (2026-11-14):** first draft.

**Revision 1 (2026-11-16):** owner review. No change to the FUSE-MIN formula, comparators, ablations, hypotheses, primary endpoints, acceptance criteria, review budget or the one-run rule.

| # | Owner request | Change |
|---|---|---|
| 1 | Conformal validity assumptions | New **§3.5**: fixed score function; known-only calibration references; a scored flow never in its own reference (table per experiment); super-uniformity under exchangeability, marginal only, and kept by Bonferroni merging under any dependence; conservative non-randomised ties; known violations (capture-order folds); no guarantee under drift. §3.1 now separates the kNN neighbour reference (`train`) from the calibration reference (validation) |
| 2 | E3 disclosure | Renamed **held-out benign traffic evaluation**. States that F's attack rows stay in classifier training, that the components are held out unequally, and that flag rates probably understate a truly new network. Experiment otherwise unchanged, except one **proposed defect fix**: in revision 0, threshold-setting flows were in their own calibration reference (two-direction scheme for p-value scorers; raw-score rule and G0 unchanged) |
| 3 | Bootstrap specification | **§7.1**: class × sub-fold strata within each half; blocks never mix a held-out family with known rows; one draw shared by all scorers and all LOCO folds; final partial blocks kept; equal 1/6 family weights; an undefined metric stops the run (no `nanmean`); what is and is not resampled; known limitation for small families |
| 4 | E2 thresholds | One **cross-fitted** rule on both halves, replacing in-sample `val_select`. For p-value scorers, a sub-fold split so that the evaluated fold contributes nothing to its threshold. Pooling of directions defined; realised known-flag rates reported; a descriptive S2-rule table kept for continuity. P2 text and M3 aligned with the rule |
| 5 | D4 | Opening section and §3.2: S2-F does not change, validate or recalibrate D4 or any drift detector |

**Owner edit to revision 1 (2026-11-16):**
- **What changed:** G3 is now judged on each of the 16 file-direction rates, every one of which must be ≤ 5%. It was previously judged on the per-file mean of the two directions.
- **E3 reporting:** E3 reports both direction-specific rates and their mean. The mean is descriptive only.
- **Nothing else changed.**
