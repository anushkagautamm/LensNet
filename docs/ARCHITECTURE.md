# LensNet — Architecture

> Status (2026-12-03): the ML pipeline, live capture, flow assembly, the eligibility gate, the local API and the dashboard (live and replay views) are implemented and tested; live capture was verified on real traffic on 2026-12-03. Not implemented: database, authentication, website/application attribution, open-set tiers in the dashboard. Live path details: `LIVE_CAPTURE.md`. How to run it: `USER_GUIDE.md`.

## 1. Running system

```
 network adapter ──► monitoring_agent/capture.py ──► backend/services/live.py ──► backend/services/classifier.py
 (this PC, Admin)      raw socket SIO_RCVALL           FlowTable: packets → flows      eligibility gate
                       or pktmon; headers only         end rules: FIN, RST+2 s,        (incomplete / incompatible /
                                                       UDP idle 10 s, 120 s, stop      unknown range check) → S69
                                                       → 77 raw features                → outcome, class, probabilities
                                                                                                │
 replay sources (backend/services/sources.py):                                                  ▼
   recorded CICIDS2017 flows (validation partition) ─┐                        backend/services/replay.py
   saved .pcap/.pcapng in data/pcap (pcap.py)       ─┴─► S69 directly ───────► EventStore: live and replay
                                                        (benign / known_attack     buckets, per-session counters,
                                                         / invalid)                alerts for known_attack only
                                                                                                │
                                                                                                ▼
                                       backend/api/server.py (stdlib HTTP, 127.0.0.1:8765, host allow-list,
                                       JSON-only POST, same-origin check, size limit, security headers)
                                                                                                │
                                                                                                ▼
                                       frontend/index.html + monitor.js + labels.js (main dashboard)
                                       frontend/advanced.html + app.js (older full replay console)
```

Packets, network flows and model feature vectors are three different things. The model only ever receives a validated **feature vector**; flow metadata (addresses, ports, timestamps) is kept beside it for display and is masked for private hosts in the live view.

## 2. ML pipeline (implemented)

```
data/raw/*.csv  (read-only, never modified)
      │
      ▼  ml.preprocessing.audit                 → data/metadata/raw_audit.json
      ▼  ml.preprocessing.investigate_negatives → data/metadata/negative_values_report.json
      │
      ▼  ml.preprocessing.build_dataset   (offline, run by a developer)
      │     stream CSV chunks → normalise headers → verify/drop duplicate column
      │     → numeric conversion → label normalisation/mapping
      │     → set aside excluded labels → quarantine impossible values
      │     → remove ambiguous vectors → remove duplicates
      │     → ordered block split → leakage/bias validation
      ▼
data/processed/cicids2017_v1/
      train.npz / val.npz / test.npz (+ *_rows.csv provenance)
      excluded_labels.*  quarantine_invalid_values.*  removed_*.csv
      manifest.json  preprocessing_report.md
      │
      ▼  ml.training.train   (offline, run by a developer — never at import/serve time)
      │     fit FeaturePreprocessor on TRAIN only → tune on VAL → select on VAL
      │     → evaluate both models once on TEST → export
      ▼
models/<model_version>/   (immutable, SHA-256 manifest)
models/active.json        (which version inference loads)
      │
      ▼  ml.inference.LensNetPredictor   (loads artefacts, never trains)
            verify hashes → load preprocessor (JSON) + model (joblib)
            → validate input → transform → predict → result dict
```

## 3. Package layout

| Path | Responsibility | Imports training code? |
|---|---|---|
| `ml/config.py` | Paths, seed, label mapping, class order | no |
| `ml/preprocessing/io.py` | Read-only chunked CSV access, numeric conversion with counts | no |
| `ml/preprocessing/schema.py` | Header normalisation, duplicate-column verification | no |
| `ml/preprocessing/labels.py` | Label normalisation (U+FFFD fix) and class mapping | no |
| `ml/preprocessing/cleaning.py` | Pure functions: impossible values, hashing, ambiguity, dedup, block split, overlap check | no |
| `ml/preprocessing/transform.py` | `FeaturePreprocessor` (fit on train; JSON save/load; input validation) | no |
| `ml/preprocessing/audit.py`, `investigate_negatives.py` | Read-only dataset investigations | no |
| `ml/preprocessing/build_dataset.py` | Orchestrates the processed dataset build | — |
| `ml/training/metrics.py` | Multi-class and security (binary) metrics | — |
| `ml/training/train.py` | Tuning, selection, test evaluation, export | — |
| `ml/artifacts.py` | Artefact layout, hashing, writer | no |
| `ml/activation.py` | Safe switch of `models/active.json`: hash-check the target, back up the pointer, verify the reload, log the change; rollback uses the same call | no |
| `ml/inference/predictor.py` | `LensNetPredictor`, `load_active_predictor` | **no** (enforced by a test) |
| `ml/inference/predict_sample.py` | Command-line demonstration of single-flow inference | no |
| `ml/openset/` | S2 unknown-traffic scorers (kNN, Mahalanobis, Isolation Forest, MSP, energy, conformal p-value) and open-set metrics. A high score means "unusual", never "malicious" | no |
| `ml/uncertainty/` | Temperature scaling, top-label isotonic calibration, split/Mondrian conformal sets, calibration metrics | no |
| `ml/drift/` | Windowed drift detectors: PSI, KS + Benjamini–Hochberg, prediction-mix χ², unknown-rate binomial, conformal power martingale | no |
| `ml/decision/` | Five-outcome tier policy (`invalid`, `unknown`, `uncertain`, `benign`, `known_attack`); hash-manifested S2 bundle tied to one model's manifest; `DecisionPipeline` wrapping the unchanged `LensNetPredictor`. **Not wired into default inference** | no |
| `ml/training/s2_experiments.py`, `s2_stages.py`, `s2_supplementary.py`, `s2_overhead.py` | S2 experiments (docs/S2_PROTOCOL.md + Amendment 1); never read `test`, never write `active.json` | — |
| `ml/openset/fusion.py`, `ml/training/s2f_fusion.py` | S2-F fused open-set study (frozen protocol + Amendment 1); full run **paused** | — |
| `backend/services/` | Demo: S69 classifier wrapper (per-flow `invalid`, `benign`/`known_attack`, substitution explanation), recorded-flow and PCAP replay sources, pure-Python pcap/pcapng flow extractor, replay engine and in-memory store | no |
| `backend/api/server.py`, `frontend/` | HTTP API (standard library, 127.0.0.1 by default) and dashboard. See `USER_GUIDE.md` | no |
| `monitoring_agent/capture.py` | Live capture backends (raw socket `SIO_RCVALL`, pktmon chunks); headers only; Administrator required | no |
| `backend/services/live.py` | Live session: packets → `FlowTable` → 77-feature batches, LAN address pseudonyms | no |

`backend/database/` is an empty placeholder: storage is not implemented.

## 4. Key design rules
- **Raw data is read-only.** Every output goes to `data/processed/` or `data/metadata/`. SHA-256 hashes of the raw files are recorded before and after each build.
- **No leakage.** Every fitted statistic (constant features, medians) comes from the training partition. Model selection uses validation. Test is used once.
- **One preprocessing implementation.** Training, evaluation and inference all call the same `FeaturePreprocessor.transform`.
- **Training and serving are separate.** Importing `ml.inference` never imports `ml.training`, and nothing trains on import.
- **Fail loudly.** Unknown labels, column mismatches, unparseable values, non-identical duplicate columns, artefacts that no longer match their manifest (integrity, not authenticity), locked test-data access and invalid inputs all raise errors instead of being silently skipped.
