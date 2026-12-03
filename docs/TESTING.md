# LensNet — Testing

## How to run

```bash
.venv/Scripts/python.exe -m pytest
```

Most tests use small synthetic data. The whole suite takes about 1 minute.

**Dataset-dependent tests.** 3 tests need the processed dataset (`data/processed/cicids2017_v1/`) and fail with `FileNotFoundError` without it (checked 2026-12-03 in a copy of the project with no `data/` folder: 326 passed, 3 failed):

| Test | Needs |
|---|---|
| `test_conformance.py::test_rules_hold_on_training_rows` | `train.npz` |
| `test_live.py::test_compatibility_gate_and_classification_switch` | the validation split (`splits/val_halves_v1.npz`, from `python -m ml.training.s1_reliability split`) |
| `test_prototype.py::test_s69_classifier_marks_invalid_rows_individually_and_matches_predictor` | the validation split |

Dashboard wording tests (Node.js 18 or later, no packages). `test_dashboard_visibility.py::test_frontend_label_unit_tests_pass_in_node` runs them from pytest, so that one Python test fails if `node` is not on PATH:

```bash
node --test tests/frontend/labels.test.mjs
```

## Latest result (2026-12-03)

**329 passed, 0 failed** (Python) and **8 passed** (Node), on 2026-12-03 after the main-dashboard replay and the repository restructure. Earlier totals: 323 after live Step 3 and dashboard visibility; 242 on 2026-11-18 (after the S2-F implementation and the demo prototype; 204 after S2; S1 with its final test evaluation and the S69 activation ended at 168, S0 at 125, Phase 1 at 95). The tests were run on Windows 11, Python 3.12.10, scikit-learn 1.6.1 and pandas 2.2.3.

One harmless joblib notice is filtered in `pytest.ini`: joblib cannot count *physical* CPU cores on this machine and falls back to logical cores.

## What is covered

| Required area | Test file | What the tests check |
|---|---|---|
| Label mapping | `test_schema_and_labels.py` | All 13 in-scope raw labels map to the right class, including the U+FFFD and en-dash Web Attack spellings. Infiltration and Heartbleed map to "excluded", not to another class. Unknown and empty labels raise errors. Exactly 7 target classes. |
| Header normalisation | `test_schema_and_labels.py` | Leading and trailing spaces, inner whitespace and a byte-order mark are cleaned. Duplicate names become unique. Empty headers are rejected. |
| Duplicate-column handling | `test_schema_and_labels.py` | Identical duplicates are dropped (NaN counts as equal to NaN). A duplicate that differs in even one row is **refused**. |
| Missing and infinite values | `test_numeric_conversion.py`, `test_transform.py` | Empty, `NaN`, `Infinity`, `-Infinity`, `inf` and unparseable values are counted correctly. `inf` and NaN are filled with the **training** median. |
| Impossible values / sentinel | `test_cleaning_and_split.py`, `test_transform.py` | −1 in `Init_Win_bytes_*` is accepted. −2 there, negative durations and `-inf` are flagged and rejected. |
| Feature ordering | `test_transform.py`, `test_artifacts_and_inference.py` | The kept-feature order survives save and load. Input given as a mapping gives the same result regardless of key order. Model and preprocessor feature order must match, or loading fails. |
| Preprocessing consistency | `test_transform.py` | Save → load → transform gives identical output. Transforming other data never changes the fitted state. Constant features are dropped. |
| Train/test leakage safeguards | `test_cleaning_and_split.py` | Duplicate removal keeps the first occurrence. *All* occurrences of an ambiguous vector are removed. The block split is ordered, deterministic, per group and reaches every partition. The overlap detector finds shared vectors. Removing duplicates then splitting gives 0 overlap. |
| Model saving and loading | `test_artifacts_and_inference.py` | Random Forest and HGB both reload with identical scores. Versions cannot be overwritten. A modified model or preprocessor file is refused when it no longer matches the manifest (SHA-256 integrity check; this does not protect against someone who also rewrites the manifest). Loading outside the trusted folder is refused. Bad version names in `active.json` (`..`, `.`, empty, path separators, drive letters, leading punctuation, over 200 characters) are rejected. A missing manifest is refused. |
| Single-flow inference | `test_artifacts_and_inference.py` | Output has the agreed fields. Scores sum to 1. The score is labelled "not a calibrated probability". `None` and `inf` are imputed rather than rejected. |
| Invalid input handling | `test_artifacts_and_inference.py`, `test_transform.py` | Missing or unexpected feature names, text, booleans, wrong length, wrong type and impossible negatives all raise `InvalidFeatureVectorError`. |
| Batch inference (S0) | `test_artifacts_and_inference.py` | `predict_batch` gives exactly the same scores as repeated `predict`; an invalid flow rejects the whole batch with its index; an empty batch returns `[]`. |
| Test-set lock (S0) | `test_data_access.py` | Test data can't be loaded without `final_evaluation=True` and a non-empty purpose; every allowed access is logged with time, purpose and caller; train and val load freely; unknown partitions are rejected. |
| Dataset build end to end (S0) | `test_build_dataset_e2e.py` | On synthetic CSVs: ledger totals; every raw row in exactly one output file; excluded, quarantined, ambiguous (both occurrences) and duplicate (within and across files) rows land in the right files; the −1 sentinel and +inf rows are kept; U+FFFD labels normalised; ordered blocks; 0 overlap; raw files unchanged; a non-identical duplicate column or an unknown label aborts the build. |
| S2-F fusion study | `test_s2f_fusion.py` | Conservative marginal p-values and merges (super-uniform under correlated components); no flow in its own calibration reference and the evaluated fold never sets its threshold; class-stratified block bootstrap (blocks, partial final block, NaN stops); verdict logic; constants and hashes of the frozen protocol and Amendment 1; interleaved timing order and memory preflight; fused pipeline keeps S69 output. |
| Demo prototype | `test_prototype.py` | pcap and pcapng parsing and CICFlowMeter-style flow features on hand-built packets; zero-duration rate = +inf (imputed); bad files rejected; S69 wrapper matches `predict_batch` and marks invalid flows individually; alerts only for `known_attack`; engine limit/stop/error; API end to end on a PCAP source; bad requests, path traversal and remote binding refused; clear resets totals. |
| Validation halves (S1, D7) | `test_s1_components.py` | `val_select` is the first half of each (file, label) group in capture order, even when rows are stored out of order. The halves are disjoint and complete, and every select row precedes every calibrate row in its group. The index file is idempotent; it refuses to overwrite a different split and detects a changed `val.npz` or a tampered index. The halves load through `ml.data_access` without touching the test lock. |
| Partition access record (S1) | `test_s1_components.py` | Every successful load is recorded in order; a refused test load is not recorded. |
| Feature exclusion by design (S1, D8) | `test_s1_components.py` | Excluded features leave the model input but stay required and validated on input. Unknown names are refused. Save/load round trip works, and Phase 1 `preprocessor.json` files (no `excluded_by_design` key) still load. A reduced-feature model loads through the hash-checked predictor. |
| Extra artefact files (S1) | `test_s1_components.py` | `selection_log.json` is hashed in the manifest; tampering with it blocks loading; unsafe or reserved file names are refused before anything is written. |
| S1 metrics | `test_s1_components.py` | Confusion-matrix summary equals `evaluate()`. ECE, Brier and log-loss on hand-checked cases. The paired block bootstrap gives a zero interval for identical models, detects a clear improvement, and is reproducible with a fixed seed. |
| S1 selection rules | `test_s1_selection.py` | The code constants match the pre-registered protocol. Iteration choice (smallest within 0.002 of the maximum). Gates G1 to G3, including the strict `< 100` bound. Candidate choice: tie margin, fewer shortcut features first, failed gates excluded, no candidate → no recommendation. Per-file summaries and chronological recall. |
| S1 final-test acceptance rule | `test_s1_final_test.py` | The code constants match the criteria pre-stated in `docs/S1_MODEL_COMPARISON.md` §10.3. The macro-F1 boundary is inclusive at −0.005. A false-alarm or missed-attack regression needs both ≥ 10% and ≥ 20 flows (boundaries tested on both sides). The script refuses a second run once a result file exists. |
| Model activation and rollback | `test_activation.py` | Activating a version backs up `active.json`, switches it and reloads the new version. Rolling back restores the old version. No file inside a model directory changes. A tampered target is never activated (no backup and no log entry). Bad version names and an empty reason are refused. |
| S2 components | `test_s2_components.py` | Open-set scorers: kNN matches a brute-force reference, Mahalanobis is near zero at class means and round-trips, Isolation Forest is deterministic, MSP/energy/conformal p-value on hand cases, the precomputed CP scorer identical to the reference function, threshold and AUROC/FPR helpers. Feature space save/load. Temperature scaling, isotonic calibration, conformal quantile and the small-class rule, Mondrian and marginal coverage. Tier rules in order; threshold caps; **Amendment 1 against the pre-registered rule** (the pre-registered rule empties `benign` when the budget does not bind; A1 does not). Drift detectors (PSI, KS + BH, prediction mix, unknown rate, martingale). The S2 bundle is immutable, hash-checked and refuses a different base model; the decision pipeline returns five distinct outcomes, marks invalid flows, and keeps S69's output unchanged. |
| S2 experiment logic | `test_s2_experiments.py` | Code constants match the pre-registered protocol. Scorer selection and tie-breaks, the supplementary scorer pick, open-set metrics and fates, fast AUROC, the paired block bootstrap, cross-fitting, calibrator and conformal choice, tier summaries, the latency injection, windows and detection delay, and a monitor that is quiet on a null stream and fires on a shift. |
| Live capture and API | `test_live.py`, `test_live_flows.py` | Flow table matches file extraction; idle sweep; live session; compatibility gate and the classification switch; non-admin capture error; full API path with a test-fixture capture. |
| Flow lifecycle | `test_flow_lifecycle.py` | End rules (FIN, 120 s, RST + 2 s, UDP idle 10 s, post-close tails, capture stopped); feature parity with the CICFlowMeter rules when no later packet arrives; continuation and early-end counting. |
| Start / Stop / restart | `test_live_restart.py` | Every Start gets fresh state; Start while running refused (409); Stop repeatable; stopping → stopped only after all finalized flows are processed. |
| Dashboard visibility | `test_dashboard_visibility.py` | Eligibility consistent with outcome on every live record; integrity counters; "stopping" until every flow is processed; `labels.js` served before `monitor.js` with security headers; table column widths; every tooltip key exists; runs the Node label tests (**needs Node.js on PATH**). |
| Live / replay separation | `test_replay_separation.py` | Replay never evicts live records; per-session counters; scoped clear; each replay run gets its own session; dashboard wiring. |
| API security | `test_api_security.py` | Host allow-list (421), JSON-only POST (415), cross-origin refusal (403), body size limit (413), security headers, loopback-only binding. |
| Live conformance | `test_conformance.py` | Extractor invariants on synthetic packets and on training rows (needs the dataset). |
| Dashboard wording (Node) | `tests/frontend/labels.test.mjs` | Eligibility labels, "not proof" tooltips, source badges. |
| Training/inference separation | `test_artifacts_and_inference.py` | Importing `ml.inference` does not import `ml.training` or the dataset builder (checked in a fresh process). |

## Checks on the real data (run outside pytest)

| Check | Command | Result |
|---|---|---|
| Raw dataset audit | `python -m ml.preprocessing.audit` | 2,830,743 rows; all assumptions verified |
| Negative-value investigation | `python -m ml.preprocessing.investigate_negatives` | 2,926 affected rows, broken down by cause |
| Build + split validation | `python -m ml.preprocessing.build_dataset` | 0 cross-partition duplicates; all classes in all partitions; raw SHA-256 unchanged |
| Training smoke test | `python -m ml.training.train --smoke <scratch dir>` | Whole pipeline runs on a subsample |
| Full training | `python -m ml.training.train` | Both models evaluated; artefacts saved (about 25 minutes) |
| Single-flow demo | `python -m ml.inference.predict_sample` | Uses **validation** flows since S0, because the test set is locked |
| Ambiguous-flow effect | `python -m ml.training.evaluate_ambiguous` | Validation: macro-F1 0.9202 with or without the 720 validation-period ambiguous rows; benign FPR 0.0222% → 0.0242%. Test period (1,167 rows) not evaluated: locked. |
| Phase 2A audit | `python -m ml.training.phase2a_audit` | Counts reconcile; schema and inference consistent; out-of-distribution and feature-reliance findings |
| S1 validation halves | `python -m ml.training.s1_reliability split` | `val_select` 187,132 / `val_calibrate` 187,140 rows; index file `data/processed/cicids2017_v1/splits/val_halves_v1.npz` (idempotent) |
| S1 smoke run | `python -m ml.training.s1_reliability train --smoke <scratch dir>` | Whole S1 pipeline on a subsample; versions written to the scratch directory only |
| S1 full run | `python -m ml.training.s1_reliability train` | 3 inactive versions saved; selection read only `train` + `val_select`; `active.json` unchanged (about 100 minutes). Results: `docs/S1_MODEL_COMPARISON.md` |
| S1 investigations | `python -m ml.training.s1_reliability investigate` | I3, I5a, I5b, I6 in `data/metadata/s1_investigations.json` (about 15 minutes) |
| S1 final test evaluation (one shot; owner-approved) | `python -m ml.training.s1_final_test` | Run once on 2026-11-13: S69 **ACCEPT** against §10.3; refuses to run again because `data/metadata/s1_final_test.json` exists |
| Model activation (owner-approved) | `python -m ml.activation <version> --reason "..."` | 2026-11-13: S69 activated; pointer backed up; 31/31 model files unchanged; active-model smoke tests on `val_select` passed; rollback to B0 rehearsed on an isolated copy |
| S1 post-hoc weighting check (not pre-registered) | `python -m ml.training.s1_posthoc_f65_weighting` | `data/metadata/s1_posthoc_f65_weighting.json`; reads `train` and `val_select` only (about 6 minutes) |
| S2 smoke runs | `python -m ml.training.s2_experiments {openset,uncertainty,bundle,drift} --smoke <scratch dir>` | Every stage end to end on a subsample; writes only to the scratch directory |
| S2 open-set study | `python -m ml.training.s2_experiments openset` | `data/metadata/s2_openset.json` (about 2.5 hours) |
| S2 calibration / tiers | `python -m ml.training.s2_experiments uncertainty` | `s2_uncertainty.json` (about 1 minute) |
| S2 bundle (not activated) | `python -m ml.training.s2_experiments bundle` | Bundle under `models/s2_bundles/`; pipeline reproduces offline tiers on 2,000 flows; `s2_bundle.json` |
| S2 drift | `python -m ml.training.s2_experiments drift` | `s2_drift.json` (about 7 minutes) |
| S2 supplementary probe (not pre-registered) | `python -m ml.training.s2_supplementary` | `s2_supplementary_probe.json`; refuses to overwrite |
| S2 overhead | `python -m ml.training.s2_overhead` | `s2_overhead.json`; checks CP scores against the reference function first |
| Raw data integrity after everything | SHA-256 re-check against `raw_audit.json` | All 8 files unchanged (re-checked after S1, together with the 13 processed files and `active.json`) |

## Not yet tested
- Detection accuracy on live traffic: real capture on 2026-12-03 verified the pipeline only; there is no ground truth.
- The live extractor against the Java CICFlowMeter on the same packets (see `LIVE_FEATURE_COMPATIBILITY.md`).
- The S2 decision pipeline under real traffic: it is validated offline only and is not wired into inference.
- Performance under sustained load.
