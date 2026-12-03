# S2-F Protocol — Amendment 1 (G5 timing method) — APPROVED

**Status: APPROVED BY THE OWNER AND IN FORCE, 2026-11-16.**
- **Frozen at approval.** The SHA-256 of this file is recorded in `DECISIONS_LOG.md`.
- **Approved before any full-run result existed.**
- The 4 GB preflight headroom marked *(proposed)* was approved as written.
- The frozen protocol file itself is unchanged.

- **Amends:** `docs/S2F_FUSION_PROTOCOL.md` (sha256 `797b7a1a31d9d3f46edb72a122aa3c5ba459ff98e16b15372333bb05eeb4be75`), §5 E5 (measurement method only).
- **Written:** 2026-11-16, after the smoke run and **before** any full-run result exists.
- **Trigger:** the smoke run showed a measurement defect in the frozen single-flow method. No S2-F result was disappointing, because no full-run result exists. The smoke data is a 10-iteration subsample whose metrics mean nothing.

---

## 1. The defect

The frozen E5 uses "the `s2_overhead` method". That method times each configuration in its own sequential block: 500 S69 calls, then 500 CP calls, then 500 FUSE-MIN calls. Any change in machine state between blocks is therefore attributed to a configuration.

**Evidence: two smoke runs of the same code on the same flows, minutes apart**

| Run | CP single-flow median | FUSE-MIN single-flow median | FUSE / CP |
|---|---|---|---|
| Smoke run 1 | 22.8 ms | 61.8 ms | **2.71** (would fail G5) |
| Smoke run 2 | 50.2 ms | 32.2 ms | **0.64** (impossible: FUSE-MIN does strictly more work than CP) |
| Diagnostic: same two pipelines, calls **interleaved** per flow, 500 each | 49.8 ms | 51.7 ms | **1.04** |

- **Cost of the fusion layer alone:** profiling put it at 2.5 ms per flow at the smoke reference size and about 8.5 ms at full size.
- **What the swings show:** they come from machine state, not from the scorer. With sequential blocks, the single-flow half of G5 can pass or fail by chance.

**Batch timing does not show the defect.** Both smoke runs agreed: 2.10 and 2.14. One timed batch of a few seconds per configuration is short compared with the drift seen.

---

## 2. Amended method (the smallest change)

**Only the order of the calls changes.** Counts, flows, statistics and limits stay as frozen.

1. **Single flow**
   - Same 500 flows. 20 warm-up calls and then **500 measured calls per configuration**, exactly as frozen.
   - Calls are **interleaved per flow**, with the order rotated to cancel position effects:
     - flow i ≡ 0 (mod 3): S69, CP, FUSE-MIN;
     - flow i ≡ 1 (mod 3): CP, FUSE-MIN, S69;
     - flow i ≡ 2 (mod 3): FUSE-MIN, S69, CP.
   - The statistic is unchanged: the **median** per configuration.
   - **Warm-up:** the 20 warm-up calls per configuration use the **same interleaved, rotating order** as the measured calls, on **identical warm-up inputs** for all three configurations (the same 20 flows). Warm-up calls are **excluded from every timing statistic**.
2. **Batch preflight (resource safety)**
   - Immediately before the batch phase, available physical memory is read and **recorded** in the overhead record.
   - **Required headroom:** at least **4 GB** of available physical memory *(proposed)*. That is about twice the ~1.9 GB transient peak seen in the full-size synthetic kNN diagnostic (§4).
   - **If the headroom is insufficient, E5 stops:**
     - no batch is timed;
     - the overhead record is marked **INCOMPLETE**, with the memory reading;
     - G5 is reported as **not evaluated**.
   - **The batch size is never reduced and the algorithm is never changed** to make the batch fit.
3. **Batch**
   - Unchanged count: **one timed run per configuration** on the same 10,000 flows, after the single-flow phase, so every configuration is already warm.
   - **Order fixed as CP → FUSE-MIN → S69**, so the two configurations that are compared run back to back.
4. **Memory**
   - The G5 gate keeps the frozen definition (E5): the size of the kNN reference and the calibration arrays, **not** netted against CP. This is conservative.
   - Two descriptive figures are added; neither affects the gate:
     - the **net** figure against the CP scorer's arrays;
     - the **transient peak** during one FUSE-MIN 10,000-flow batch. This is measured with `tracemalloc` in **one separate, untimed run after all timing**, so it cannot affect any timing.
5. **Anomalies are reported, never acted on.** Reported for each configuration:
   - dispersion: p10, p90, max, and outliers above 3× the median;
   - within-block drift: the median of the last 100 calls against the first 100.

   Machine conditions are also recorded: RAM, AC power, battery saver, CPU idle share before timing, thread pools and library versions. An anomaly never causes a re-measurement, an exclusion or a change to the gate.

**What does not change:**
- G5's two ratios, each **≤ 2.0**, and the **≤ 250 MB** memory limit;
- the comparison of S69 alone, S69 + CP and S69 + FUSE-MIN;
- the one-run rule, and every other rule and criterion.

---

## 3. Alternatives considered

| Alternative | Why not |
|---|---|
| Keep sequential blocks | The single-flow ratio is not reproducible (0.64 to 2.71 on the same code) |
| Repeat the timing blocks and take the median of repetitions | Adds repetitions; interleaving fixes the confound without adding calls |
| Repeat batch runs | Not needed: the batch ratio was stable across runs. It would add repetitions |
| Move G5 to another machine | Changes "this PC" in the protocol, and adds an external dependency |

---

## 4. Disclosed before the full run: expected G5 batch outcome

This is **not** a reason for the amendment, and nothing will be changed because of it.

- **The cost.** On synthetic data at the full reference size (≤ 110,000 rows × 69 features), the exact brute-force KNN10 used by S2 and S2-F took **27.4 s for 10,000 flows**.
  - S2's CP pipeline took **4.71 s** for the same batch size (`s2_overhead.json`).
  - **The FUSE-MIN/CP batch ratio is therefore expected to be well above 2.0.** On that evidence, G5 (batch) is likely to fail, and with it the overall ACCEPT.
- **Transient memory.** On the same synthetic test, the process peak rose by about **1.9 GB** during the 10,000-flow kNN batch. The persistent arrays the gate measures are about 60 MB. This will be reported.
- **No change is proposed to speed up kNN.** Any change would be an implementation change made after seeing cost evidence, so it is left to the owner as a separate decision.

---

## 5. If approved

1. The approval is recorded and this file's SHA-256 goes into `DECISIONS_LOG.md`.
2. `ml/training/s2f_fusion.py` E5 is changed to the method in §2, with unit tests for the rotation order and equal call counts.
3. The full test suite and the overhead smoke stage are re-run.
4. The full run starts only after a separate, explicit owner approval.
