# Phase 2B · S2: Open-set detection, uncertainty calibration and drift monitoring (report)

_2026-11-14. These are the results of the protocol in `docs/S2_PROTOCOL.md`, as amended by `docs/S2_PROTOCOL_AMENDMENT_1.md`. S69 is the active model, and it was not changed._

| Item | Value |
|---|---|
| Protocol SHA-256 (recorded before any S2 result) | `bdb82d825ce18b289b5b5c95689f4c222763e435c4e4fca1a14a318e74b6d9dd` |
| Protocol SHA-256 after all runs | **identical** |
| Amendment 1 SHA-256 | `7b1aae83959405ec9b58e10623ec0d7d084ded2803d73bd035a80f7d342f6273`. It was written after the first calibration run and before any bundle or drift result (§4.4) |
| Partitions read | `train`, `val_select`, `val_calibrate` only. **`test` was not read.** `data/metadata/test_access_log.jsonl` still has only the two entries from the single S1 final evaluation |
| Active model | S69 (`lensnet-hgb-stable-f69-cicids2017_v1-20261113-225200`). `models/active.json` was not modified (asserted by every S2 script) |
| New artefact | The S2 bundle `models/s2_bundles/lensnet-s2-cp-c0-marginal-a0.01-20261113-211638/`. It is **not activated** and not wired into inference |
| Result files | `data/metadata/s2_openset.json`, `s2_uncertainty.json`, `s2_uncertainty_run1_prereg_rule.json`, `s2_bundle.json`, `s2_drift.json`, `s2_supplementary_probe.json`, `s2_overhead.json` |

---

## 1. Summary

1. **Open-set (S2a).**
   - **Selected scorer:** the pre-registered rule selected **CP**, the class-conditional conformal p-value of S69's own confidence (mean val_select AUROC 0.9255).
   - **CP versus the baseline:** CP is **significantly worse than the best baseline, MSP** (ΔAUROC −0.0065, 95% CI [−0.0101, −0.0022]). The "better" claim therefore fails.
   - **Feature-space scorers (kNN, Mahalanobis, Isolation Forest):** none beat the classifier-based scores on average.
     - kNN is by far the best scorer for an unseen **PortScan** family (AUROC 0.995 against 0.80 for MSP).
     - kNN is close to useless for **WebAttack** and **Bot** (AUROC 0.46 to 0.63).
   - **AUROC overstates practical value.** At the deployable operating point (1% of known flows flagged), every scorer catches **about 1% of unseen PortScan** and **0% of unseen Bot**. Most unseen-family flows end as **silent benign**.
2. **Calibration (S2b).**
   - S69 is already almost perfectly calibrated *on average*: top-label ECE is about 0.001.
   - **Calibrator selection:** val_select chose **C0 (no calibration)**, so **B1 fails by construction**.
   - **The real problem is confident errors, not miscalibration.** 83% to 93% of S69's errors have confidence above 0.9, and every Bot error has confidence of about 0.999. No calibrator can fix that.
   - **Conformal coverage:** marginal sets at α = 0.01 give 98.8% to 99.2% coverage, so **B2 passes**.
3. **Tier policy (D12).**
   - **Pre-registered rule:** as written, it left the `benign` tier **empty** (99% of benign flows became `uncertain`). This is a rule defect, recorded and fixed by Amendment 1 (§4.4).
   - **Under A1:** 98.7% to 99.0% of benign flows are `benign`. Benign `known_attack` is 0.004% to 0.013%, which **passes B3 (a)**.
   - **The known-flow `unknown` rate** is 0.69% in one direction and **1.41%** in the other, so **B3 (b) fails** in one direction (reported, not tuned).
   - **Cost and gain against S69:** about 1% of benign flows go to review (`unknown` or `uncertain`). In return, silent misses of non-Bot attacks fall from 2 to 0 in one direction and from 23 to 0 in the other. **Bot stays almost entirely silent** (74/74 and 71/73 Bot flows end as `benign`).
4. **Drift (S2c).**
   - **No detector passes both C1 and C2.**
   - **C1 (≤ 1 false alarm per 100 windows on N-Mon with R-local):** only D1 (calibrated max-PSI) and D4 (conformal martingale) pass.
     - **D1 never alarms on any stream**, so it is quiet but blind.
     - **D4** detects the Bot change after **15 windows** (3,750 flows; C2 needs ≤ 3), and only with R-local. It does not detect the PortScan injection or the latency shift.
   - **Per-feature tests (D0 PSI > 0.25 and D2 KS + BH)** alarm on **every** window, including stationary Monday traffic. They are unusable at 250 flows per window.
   - **Feature or output drift is not performance decline.** The PortScan injection and latency shift trigger D3 and D5 even though S69's accuracy did not fall.
5. **Overhead.** The pipeline roughly doubles per-flow latency (12.9 → 25.9 ms) and multiplies batch time by about 3.9 (1.20 → 4.71 s per 10,000 flows). See §6.

**Nothing was activated.** The bundle is a candidate. Whether to use it, and in what form, is an owner decision (§9).

---

## 2. S2a: Open-set detection (LOCO)

Method (protocol §2): the S69 configuration is retrained six times, each time without one attack class. Scorers are fitted on a stratified train reference that excludes the held-out class. Thresholds are cross-fitted between the halves of a partition.

### 2.1 AUROC (val_select; unknown = the held-out class against all known flows)

| Held-out | MSP* | ENERGY* | **CP** | KNN1-F69 | KNN10-F69 | MAHA-F69 | MAHA-F65 | IF-F69 |
|---|---|---|---|---|---|---|---|---|
| DoS | 0.974 | 0.980 | 0.971 | **0.994** | 0.990 | 0.966 | 0.967 | 0.950 |
| DDoS | 0.988 | 0.914 | 0.987 | **0.993** | 0.986 | 0.953 | 0.957 | 0.934 |
| PortScan | 0.797 | 0.793 | 0.779 | **0.995** | 0.984 | 0.901 | 0.884 | 0.924 |
| BruteForce | 0.990 | **0.992** | 0.990 | 0.990 | 0.974 | 0.877 | 0.882 | 0.915 |
| WebAttack | **0.999** | 0.996 | 0.997 | 0.461 | 0.845 | 0.857 | 0.879 | 0.915 |
| Bot | 0.843 | **0.880** | 0.828 | 0.565 | 0.627 | 0.771 | 0.761 | 0.739 |
| **Mean (val_select)** | **0.932** | 0.926 | **0.9255** | 0.833 | 0.901 | 0.887 | 0.888 | 0.896 |
| Mean (val_calibrate, report only) | 0.953 | 0.934 | 0.949 | 0.800 | 0.895 | 0.922 | 0.924 | 0.944 |

\* Baseline. The F65 variants of kNN and IF are in `s2_openset.json`. Their means are within 0.012 of F69 (§2.3); per fold they differ by up to 0.065, most on Bot and WebAttack.

- **Selection** (pre-registered: best non-baseline mean val_select AUROC; ties within 0.005; F65 first, then cost order): **CP**. Nothing else was within 0.005.
- **"Better" claim:** paired block bootstrap of the mean AUROC difference against MSP, 1,000 resamples.
  - val_select: **−0.0065 [−0.0101, −0.0022]**, so CP is **significantly worse**.
  - val_calibrate (report only): −0.0032 [−0.0049, −0.0020].
- **Determinism check:** the scoring of one fold was computed twice and matched exactly for all eight feature-space scorers.
- **Consequence (protocol §2.4):** CP becomes the deployed `unknown` scorer even though it does not beat MSP. CP and MSP are close relatives: both are monotone in S69's top-class confidence, and CP adds a per-class rank. **In the deployed bundle, `unknown` is therefore classifier-confidence based, not feature-space based.** The protocol (§2.4) intended `unknown` to measure feature-space unfamiliarity. The selection rule did not enforce that, and the data favoured the classifier-based score. This is reported, not changed.

### 2.2 At the operating point (threshold flags 1% of known flows; val_select)

| Held-out (rows) | Scorer | Unknown recall | Flagged unknown | Alerted as another attack | **Silent benign** | Benign false-flag rate | Known macro-F1 drop |
|---|---|---|---|---|---|---|---|
| DoS (14,506) | MSP | 0.628 | 9,103 | 1 | 5,402 | 1.10% | 0.002 |
| | CP | 0.612 | 8,871 | 127 | 5,508 | 1.01% | 0.003 |
| | KNN10-F69 | 0.632 | 9,161 | 51 | 5,294 | 1.11% | 0.001 |
| DDoS (9,599) | MSP | 0.762 | 7,316 | 0 | 2,283 | 0.92% | −0.007 |
| | CP | 0.698 | 6,702 | 610 | 2,287 | 0.89% | 0.004 |
| | KNN10-F69 | 0.244 | 2,344 | 3,613 | 3,642 | 1.12% | 0.001 |
| PortScan (6,769) | MSP | 0.016 | 107 | 0 | **6,662** | 0.93% | −0.007 |
| | CP | 0.014 | 96 | 9 | **6,664** | 0.92% | 0.003 |
| | KNN10-F69 | 0.012 | 78 | 24 | **6,667** | 1.14% | 0.001 |
| BruteForce (685) | MSP | 0.669 | 458 | 0 | 227 | 0.96% | 0.002 |
| | CP | 0.654 | 448 | 0 | 237 | 0.89% | 0.003 |
| WebAttack (160) | MSP | 0.994 | 159 | 0 | 1 | 1.00% | −0.007 |
| | CP | 0.875 | 140 | 19 | 1 | 0.90% | 0.004 |
| | KNN10-F69 | 0.037 | 6 | 141 | 13 | 1.18% | 0.001 |
| Bot (146) | all scorers | **0.000** | 0 | 0 | **146** | 0.8% to 1.2% | ≤ 0.005 |

What this shows:
- **Ranking is not detection.** KNN10-F69 ranks unseen PortScan above 98.4% of known flows (AUROC 0.984). Yet the top 1% of known flows still outscore almost all PortScan flows, so recall at the operating point is 1.2%. Known traffic has a long tail of unusual flows, and that tail sets the threshold.
- **Silent benign is the dominant failure.** When a whole attack family is new, the most common outcome is that S69 calls it benign *and* no scorer flags it. This holds for PortScan, Bot and about 37% of the DoS family.
- **Distance scorers re-route rather than flag.** For DDoS and WebAttack, kNN often leaves the flow as "alerted as another attack": the unseen family sits near a known attack family in feature space. That is arguably acceptable, since the flow is still surfaced, but it is not "unknown".
- **Bot is invisible to every method.** It is in no scorer's top 1%.

### 2.3 Distance-based against model-based, and the F65 ablation

- **Model-based scores (MSP, ENERGY, CP)** are strong when the unseen family is confidently "something else" to the classifier (WebAttack, BruteForce). They are weak when the classifier confidently calls it Benign (PortScan, Bot).
- **Distance-based scores** are strong when the unseen family is geometrically isolated (PortScan, the DoS variants). They are weak when the family is a small cluster near other attack traffic (WebAttack, which sits next to BruteForce on the same web server), and for Bot.
- **This complementarity is a hypothesis for later work, not a result.** A fused scorer was not pre-registered and was **not tested**. Building one now and judging it on these same validation folds would be selection on seen results.
- **F65 ablation** (dropping Destination Port and the three TCP-window fingerprint features): it changes the feature-space scorers' mean AUROC by −0.012 to +0.001. The host-fingerprint features therefore do **not** drive unknown detection. The pre-stated concern (§2.1 of the protocol) that LOCO inflates distance scores through lab fingerprints is not borne out at the level of averages, though it cannot be ruled out per family.

### 2.4 Does unknown detection flag unfamiliar *benign* traffic?

- **Pre-registered leave-one-file-out probe (protocol §2.5):** not applicable to the selected scorer. CP uses S69, and S69 was trained on every capture file (a limitation the protocol states in advance).
- **Supplementary probe (not pre-registered; changes no decision):** the same probe was run on the best feature-space scorer, **KNN10-F69**, chosen by a fixed rule in `ml/training/s2_supplementary.py`. Results are in `data/metadata/s2_supplementary_probe.json` and in the table below.

| Held-out capture file | Benign rows held out | Flag rate on held-out file | Flag rate on other files | Ratio |
|---|---|---|---|---|
| Tuesday-WorkingHours | 30,350 | 3.90% | 1.10% | 3.6× |
| Monday-WorkingHours | 37,676 | 1.65% | 1.18% | 1.4× |
| Friday-WorkingHours-Afternoon-DDos | 6,692 | 1.64% | 1.04% | 1.6× |
| Wednesday-workingHours | 30,009 | 1.00% | 1.03% | 1.0× |
| Friday-WorkingHours-Morning | 12,695 | 0.80% | 1.08% | 0.7× |
| Friday-WorkingHours-Afternoon-PortScan | 8,517 | 0.70% | 1.11% | 0.6× |
| Thursday-WorkingHours-Afternoon-Infilteration | 17,945 | 0.64% | 1.19% | 0.5× |
| Thursday-WorkingHours-Morning-WebAttacks | 11,385 | 0.61% | 1.10% | 0.6× |

  - **How to read it.** For each capture file, KNN10-F69 is refitted without that file's benign flows, its threshold is set so that about 1% of the remaining benign flows are flagged, and the held-out file's benign flows are then scored.
  - **Result against the pre-set line.** The largest held-out flag rate is **3.9%** (Tuesday) and the mean is **1.37%**. Neither exceeds the 5% materiality line, so by the protocol's own criterion the scorer does **not** materially flag unfamiliar benign traffic.
  - **But it is not free.** Tuesday's benign traffic is flagged about 3.6 times as often as familiar benign traffic, and Monday's and Friday-DDoS's about 1.4 and 1.6 times as often. Five of eight files are flagged *less* often than the base rate.
  - **Limits.** Every file comes from the same lab network, users and week. Truly foreign benign traffic (another site, other applications) is likely to be flagged more often. The result applies to KNN10-F69, not to the deployed CP scorer.

- **Unseen destination ports (deployed CP and τ_unk, val_calibrate cross-fit):**

| Direction | Benign flows on ports never seen in train Benign | `unknown` rate on unseen ports | `unknown` rate on seen ports |
|---|---|---|---|
| A→B | 1,039 | **2.0%** | 0.72% |
| B→A | 862 | **3.2%** | 1.29% |

  Benign traffic on new ports is flagged `unknown` **2.5 to 2.8 times as often** as other benign traffic. That is still well below the 5% materiality line set for the file probe. Because `unknown` is never treated as malicious, this costs review time, not false accusations.

- **Out-of-scope classes** (47 rows never used anywhere: 36 Infiltration and 11 Heartbleed), run through the saved bundle:

| Label | Rows | invalid | unknown | uncertain | benign | known_attack | S69 alone: predicted Benign |
|---|---|---|---|---|---|---|---|
| Heartbleed | 11 | 4 | **6** | 0 | 1 | 0 | 7 |
| Infiltration | 36 | 1 | **0** | 0 | **35** | 0 | 35 |

  Heartbleed (very long, high-volume flows) is mostly caught as `unknown` or `invalid`. **Infiltration is almost entirely silent `benign`.** Its flows look like ordinary benign traffic to S69, so S69 is confident, and a confidence-based `unknown` scorer cannot see them.

---

## 3. S2b: Calibration, conformal sets and the tier policy

### 3.1 Calibration

| | C0 (raw) | C1 (temperature) | C2 (isotonic, top label) |
|---|---|---|---|
| **val_select cross-fit mean top-label ECE (selection)** | **0.00057** | 0.00085 | 0.00082 |
| val_calibrate A→B ECE | 0.00090 | 0.00019 | 0.00004 |
| val_calibrate B→A ECE | 0.00111 | 0.00050 | 0.00017 |
| val_calibrate class-wise ECE (A→B / B→A) | 0.00079 / 0.00096 | 0.00026 / 0.00051 | n/a |
| NLL (A→B / B→A) | 0.0098 / 0.0110 | 0.0077 / 0.0088 | n/a |
| Brier (A→B / B→A) | 0.00192 / 0.00238 | 0.00193 / 0.00242 | n/a |

- **Selection on val_select chose C0.** On val_select, both calibrators *increased* ECE.
- **On val_calibrate,** C1 and C2 both lower ECE: the fitted temperature is T = 1.44, which softens S69. The two halves disagree, and the protocol decides on val_select. **B1 (chosen calibrator beats C0 in both directions) therefore fails trivially**, because the chosen calibrator *is* C0.
- **The honest reading:** S69's average calibration error is about 0.1% whichever way it is measured, so calibration is not where the risk is.
- **Confidence on errors (val_calibrate, C0):**

| | A→B | B→A |
|---|---|---|
| Errors | 92 | 120 |
| Share of errors with confidence > 0.9 | **93%** | **83%** |
| Bot errors (all Bot rows) | 74, mean confidence **0.9998** | 73, mean confidence **0.9988** |
| Benign errors: mean confidence | 0.90 | 0.91 |
| WebAttack errors: mean confidence | 0.48 (1 error) | none |

  S69's errors are overwhelmingly *confident*. A confidence threshold, calibrated or not, cannot separate them from correct predictions. This is why the uncertain tier catches almost nothing (§3.3).

### 3.2 Conformal prediction sets (nonconformity 1 − p_C1; val_calibrate cross-fit)

| Variant | Coverage A→B / B→A | Singleton share | Empty sets | Classes flagged "insufficient calibration data" |
|---|---|---|---|---|
| marginal @0.05 | 0.952 / 0.948 | 0.95 | 4.8% / 5.3% | none |
| **marginal @0.01 (deployed)** | **0.992 / 0.988** | 0.99 | 0.7% / 1.1% | none |
| Mondrian @0.05 | 0.953 / 0.947 | 0.95 | 1.8% | none |
| Mondrian @0.01 | 0.991 / 0.988 | **0.00** | 0% | WebAttack, Bot |

- **Variant choice (val_select):** marginal@0.01. The "closest coverage" and "higher singleton share" readings of §3.5 agree.
- **Mondrian @0.01 is unusable here.** WebAttack (~80 rows) and Bot (~74) are below the small-class limit at α = 0.01, so the protocol's small-class rule puts them in **every** set and no set is a singleton.
- **B2 passes.** Coverage is within ±1 pp of 99% in both directions.
- **Per-class coverage of the marginal sets hides a hole: Bot coverage is 0%.** Every Bot flow gets the set {Benign}, because S69 gives Bot near-zero probability. Marginal coverage guarantees an average over flows, not per class, and Bot is too rare to move the average.
- **No coverage claim under drift.** The guarantee assumes exchangeable data.

### 3.3 Tier policy (D12): the pre-registered rule against Amendment 1

**What went wrong (Amendment 1, §1):**
- τ_atk is the smallest threshold keeping ≤ 0.05% of benign flows in `known_attack`. Fewer than that share of benign flows ever get a single-attack set, so the budget never binds and τ_atk = 0.
- The pre-registered cap "τ_low ≤ τ_atk" then forced τ_low = 0, and `benign` became unreachable.
- A1 applies the cap only when the budget binds. No other rule, setting or choice changed.

Benign flows, val_calibrate cross-fit, held-out fold:

| | Pre-registered rule A→B | Pre-registered rule B→A | **A1 A→B** | **A1 B→A** |
|---|---|---|---|---|
| τ_unk / τ_atk / τ_low | 0.9919 / 0 / 0 | 0.9878 / 0 / 0 | 0.9919 / 0 / 0.0088 | 0.9878 / 0 / 0.0085 |
| `benign` | **0%** | **0%** | 99.04% | 98.66% |
| `uncertain` | 99.26% | 98.67% | 0.22% | 0.01% |
| `unknown` | 0.74% | 1.31% | 0.74% | 1.31% |
| `known_attack` (B3 (a): ≤ 0.05%) | 0.004% ✔ | 0.013% ✔ | 0.004% ✔ | 0.013% ✔ |
| Known-flow `unknown` rate (B3 (b): ≤ 1%) | 0.69% ✔ | **1.41% ✘** | 0.69% ✔ | **1.41% ✘** |

**B3 (b) fails in the B→A direction.** τ_unk is the 99th percentile on one half, and on the other half 1.41% of known flows exceed it. The two halves differ: B is later in capture order. **The gap is reported, not tuned away.**

**B4: comparison with S69 alone (A1, held-out folds)**

| | A→B | B→A |
|---|---|---|
| Attack flows | 15,939 | 15,932 |
| S69 attack recall (argmax ≠ Benign) | 99.52% | 99.40% |
| Attack → `known_attack` | 98.91% | 97.64% |
| Attack surfaced (`known_attack` + `unknown` + `uncertain`) | 99.54% | 99.55% |
| **Silent misses (attack → `benign`)**: S69 alone | 76 | 96 |
| **Silent misses**: S2 policy (A1) | **74 (all Bot)** | **71 (all Bot)** |
| Benign flows sent to review (`unknown` + `uncertain`) | 0.96% | 1.32% |
| S69 benign false-positive rate, for comparison | 0.019% | 0.028% |

Per class (A1):
- DoS, DDoS, PortScan, BruteForce and WebAttack end in `known_attack` 97% to 100% of the time; the remainder go to `unknown` (for example, 214 DoS flows in B→A) and never to `benign`.
- **Bot: 74/74 and 71/73 end in `benign`.**

**What the policy buys:** every non-Bot silent miss of S69 in these folds (2 in A→B: 1 DoS and 1 DDoS; 23 DoS in B→A) becomes a reviewable outcome, and so do 2 of the 73 Bot flows in B→A. The other Bot flows stay silent.

**What it costs:** about **50 times** S69's own benign false-alarm volume, now as `unknown` or `uncertain` review items (not as attack alerts). On a network with 1 million benign flows a day, that is about 10,000 review items a day. That is the price of a 1% `unknown` budget. **The budget is a pre-registered setting, not something S2 optimised,** and it is the most important dial for the owner (§9).

---

## 4. S2c: Drift monitoring

Window = 250 flows. Alarms per 100 windows on the null streams; delays are in windows after onset. In the delay columns, the D0 and D2 "0" results are not detections: those detectors alarm on every window anyway.

| Detector | N-Mon R-local (**C1**) | N-Mon R-global | N-All R-global | BOT R-local delay (**C2**) | BOT R-global delay | INJ-ATK R-local delay | INJ-LAT R-local delay |
|---|---|---|---|---|---|---|---|
| D0 PSI > 0.25 (baseline) | 100 ✘ | 100 | 98.9 | 0* | 0* | 0* | 0* |
| D1 max-PSI (null-calibrated) | **0 ✔** | 0 | 0.97 | not detected ✘ | not detected | not detected | not detected |
| D2 KS + BH | 100 ✘ | 100 | 99.2 | 0* | 0* | 0* | 0* |
| D3 prediction mix χ² | 10.0 ✘ | 1.33 | 0.97 | 10 ✘ | not detected | **0** (7 false alarms before onset) | 29 |
| D4 conformal martingale | **0 ✔** | 0 | 0 | **15 ✘** | not detected | not detected | not detected |
| D5 unknown-rate binomial | 7.3 ✘ | 7.3 | 6.1 | 24 ✘ | 24 | 37 | 11 |

\* D0 and D2 alarm on every window, so these "detections" carry no information.

**Ground truth from labels (oracle, offline only):**

| Stream | Before onset | After onset | Real performance change? |
|---|---|---|---|
| BOT | attack recall 0.66 | attack recall **0.00** | **Yes:** S69 misses all post-onset Bot flows |
| INJ-ATK | benign FPR 0.037% | benign FPR 0.050%; attack recall 1.00 | No |
| INJ-LAT | benign FPR 0.037% | benign FPR 0.059% | Negligible |

**Acceptance and recommendation:**
- **C1 passed by D1 and D4.** These are the protocol's "recommended monitor".
- **C2 passed by none.** The actual delays are D4 15 windows, D3 10 windows (but D3 fails C1) and D5 24 windows. D1 never detects.
- **C3 (Hulk tail) is not evaluable:** the tail lies in the test block.
- **D1 is effectively inert.** Its threshold is the *maximum* max-PSI over the val_select Monday null stream (3.12), and that is so high that no tested shift exceeds it.
- **In practice D4 is the only detector that is both quiet on stationary traffic and responsive to a real change.** It detects the Bot change after 15 windows (about 3,750 flows), and only with the same-day reference.
- **Note on the BOT stream:** the data-defined onset is window 1, because every Bot flow after the first window targets port 8080. The test therefore measures "time to first alarm after Bot-heavy traffic starts", with only one pre-onset window.

**Feature drift is not performance decline.**
- In INJ-ATK the model stays accurate (PortScan recall 1.0), yet D3 alarms immediately and D5 eventually.
- In INJ-LAT, D3 and D5 alarm with no material performance change.
- In BOT, performance collapses, yet D1 is silent and D4 needs 15 windows. D4 looks at CP scores, and S69 is *confident* on Bot, so the Bot signal is weak.

**No current detector distinguishes "the data changed" from "the model got worse".** Only labels can tell those apart. Alarms must be treated as "look at this", never as "retrain".

**Why the per-feature tests fail:**
- **Train and validation differ.** Even same-day Monday train and validation benign traffic differ significantly on some of the 69 features in essentially every window. The data is not stationary in the strict sense these tests assume.
- **PSI on discrete features is unstable.** Decile bins collapse on discrete features, so PSI explodes when a window has mass in a near-empty reference bin.

**Per-window cost:** a median of about 175 ms per 250-flow window for all six detectors (about 0.7 ms per flow). **No detector triggers retraining or a model change.**

---

## 5. Acceptance summary

| # | Criterion | Result |
|---|---|---|
| S2a | Selection, determinism, report | Done. Selected **CP**. Determinism ✔. "Better than baseline" claim **fails** (significantly worse than MSP) |
| B1 | Calibration lowers ECE in both directions | **✘** (C0 chosen on val_select, so no calibration) |
| B2 | Coverage at α = 0.01 within ±1 pp | **✔** (99.2% / 98.8%), but Bot per-class coverage is 0% |
| B3 (a) | Benign → `known_attack` ≤ 0.05% | **✔** (0.004% / 0.013%) |
| B3 (b) | Known → `unknown` ≤ 1% | **✘ in B→A** (0.69% / 1.41%) |
| B4 | Comparison with S69 | Reported (§3.3): non-Bot silent misses fall to 0; Bot unchanged; about 1% benign review load |
| C1 | ≤ 1 false alarm per 100 windows (N-Mon, R-local) | ✔ D1, D4; ✘ D0, D2, D3, D5 |
| C2 | Bot change detected ≤ 3 windows | **✘ all detectors** (best compliant: D4, 15 windows) |
| C3 | Hulk tail | Not evaluable (test-only) |

---

## 6. Overhead (this PC: 4 logical cores, 12 GB RAM)

Measured by `python -m ml.training.s2_overhead` (`data/metadata/s2_overhead.json`) on val_select flows, with no other heavy process running. Single-flow figures are the median of 500 calls after 20 warm-up calls.

| Measurement | S69 alone | S69 + S2 pipeline | Added cost | Ratio |
|---|---|---|---|---|
| One flow (median) | 12.9 ms | 25.9 ms | +13.0 ms | 2.0× |
| Batch of 10,000 flows | 1.20 s | 4.71 s | +3.51 s | 3.9× |
| Drift monitoring | — | about 175 ms per window | — | — |

- **Correctness of the speed-up.** The pipeline now uses a precomputed conformal scorer (`ConformalPValueScorer`), which sorts the calibration scores once instead of on every call. The script checks that its scores are **identical** to the reference `conformal_pvalue_score` on 2,000 flows (`cp_scores_identical_to_reference: true`). The tiers do not change.
- **Before the change** the same comparison gave 20.4 ms against 63.1 ms for one flow and 1.86 s against 6.32 s for 10,000 flows. Absolute timings vary between runs on this PC (S69 alone also moved from 20.4 to 12.9 ms), so the ratios are the more reliable comparison.
- **Throughput.** At 4.7 s per 10,000 flows, the pipeline handles roughly 2,121 flows per second on this machine, before any parallelism.
- **Harmless warning.** joblib prints a warning that it cannot count physical cores (it falls back to logical cores). It does not affect results.

---

## 7. Deviations from the protocol, and supplementary work

1. **Amendment 1 (τ_low cap).** A rule defect fixed after the first run, documented and hashed before the re-run. Both results are reported (§3.3).
2. **Bundle scope.**
   - Out-of-scope rows were evaluated in the bundle stage through the saved pipeline, not in the uncertainty stage. CP needs the deployed calibration set, which exists only once the bundle is fitted.
   - The bundle stores the pre-registered-rule thresholds next to the A1 thresholds for traceability.
3. **Supplementary benign-file probe on KNN10-F69.** Not pre-registered; it informs, it does not decide (§2.4).
4. **Precomputed CP scorer.** After the bundle stage, the pipeline's CP scoring was changed to sort the calibration scores once instead of on every call. The outputs are identical: this is unit-tested and checked against the saved bundle in `s2_overhead.json`. The bundle files are unchanged. The overhead in §6 is from the re-measurement.

No threshold, setting or selection was changed because of a result, apart from the documented A1 rule correction.

---

## 8. Limitations

- **One dataset, one lab.** No claim of generalisation beyond CICIDS2017. LOCO uses the same attack hosts as the remaining classes.
- **The unknown scorer is confidence-based.** It cannot see novel traffic that S69 is confident about: Bot, Infiltration and most of an unseen PortScan family.
- **Coverage and calibration guarantees assume exchangeable data** and do not hold under drift.
- **Validation halves are capture-order halves.** B3 (b)'s failure shows that thresholds drift between them, and production traffic will differ more.
- **The drift streams are partly synthetic** (injection and latency). The only real concept change available (Bot on 8080) has its onset at window 1.
- **Overhead was measured on one laptop-class PC.**
- **Bot is still undetected end to end** (S1: 0/293 on test; here, 0% at every S2 layer).

---

## What the developer must understand

1. **`unknown` means "unusual", never "malicious".** In the S2 bundle, `unknown` is driven by **S69's own confidence**, through a conformal rank of 1 − max probability. It is **not** a measure of distance from the training data. The protocol's selection rule chose CP over the feature-space scorers because it ranked best on average, and the protocol also made CP the deployed scorer even though it is statistically worse than plain MSP. If the owner wants `unknown` to mean feature-space novelty, that is a new pre-registered decision, not a tweak.
2. **High AUROC does not mean unseen attacks get caught.** At a 1% review budget, an unseen PortScan family is caught about 1% of the time and an unseen Bot family 0%, by every method tested. Most unseen-family flows end as **silent benign**. Open-set detection here is a safety net for some families (DoS, DDoS, BruteForce, WebAttack), not a general novelty detector.
3. **S69's errors are confident errors.** Average calibration is already about 0.1% ECE, and 83% to 93% of errors carry confidence above 0.9. No calibration method can fix that. The `uncertain` tier therefore catches almost nothing, and that is correct behaviour, not a bug.
4. **The five outcomes are distinct and must stay distinct downstream:**
   - `invalid`: data quality.
   - `unknown`: unusual; review.
   - `uncertain`: model unsure; review.
   - `benign`.
   - `known_attack`: the only outcome that is an alert.

   Never collapse `unknown` or `uncertain` into "attack" in the UI or API.
5. **The policy trades about 1% of benign traffic sent to review for zero non-Bot silent misses** in these folds. The 1% is the pre-registered `unknown` budget. Changing it is a policy decision for the owner, and it must be made on validation data with a new protocol entry, **never on the test set** (already used once, in S1).
6. **The pre-registered tier rule had a defect,** and it was fixed openly (Amendment 1). Both results are in the report. Do not "fix" thresholds silently. Any rule change goes through a dated, hashed amendment written before the re-run.
7. **Drift alarms are not performance alarms.**
   - The per-feature tests (PSI, KS) fire on every window, so they cannot be used as alarms at 250 flows.
   - The only quiet-and-useful detector (D4) took 15 windows to notice the Bot change.
   - The injections show that alarms fire without any loss of accuracy, and that accuracy can collapse (Bot) almost silently.

   **No alarm may trigger retraining or a model change automatically.** A human checks labelled samples.
8. **Bot remains invisible:** 0/293 on test (S1) and silent `benign` at every S2 layer. **Infiltration is also silent.** S2 does not change this. It needs better features or training data (for example, beaconing and periodicity features), not a better threshold.
9. **The bundle is tied to S69.** It refuses to load against any other model (manifest hash). If S69 is ever replaced, the S2 bundle must be refitted on validation data under a protocol. It is not reusable.
10. **Nothing is active.** `models/active.json` still names S69. The bundle loads only when named explicitly (`DecisionPipeline(predictor, bundle_dir, model_dir)`), and the default inference path is unchanged.

---

## 9. Decisions for the owner

1. **Use the bundle at all?** Using it would add tiers and the review queue to the API and dashboard. That would be a separate, approved activation step, like S69's.
2. **The `unknown` scorer.**
   - **Option 1:** keep CP as selected.
   - **Option 2:** use MSP, which is simpler and significantly better on AUROC, though not pre-registered as the deployed choice.
   - **Option 3:** pre-register a new study of a fused confidence-and-distance score.

   Options 2 and 3 need a new protocol.
3. **The review budget** (`unknown` at 1% of known flows). It is the main cost driver.
4. **Drift monitoring.**
   - **Option 1:** use D4 (with a same-day reference) as an informational signal only.
   - **Option 2:** pre-register a redesign, for example larger windows or a null-calibrated per-feature test.
