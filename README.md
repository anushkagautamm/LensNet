# LensNet

**LensNet is a local, explainable network intrusion detection prototype for Windows.** It watches network flows (summaries of connections, not their contents), asks a machine-learning model whether each flow looks like normal traffic or one of six attack types, and shows the result on a web dashboard together with the reasons and the limits of that answer.

It is a university project and a working prototype. It is **not** a production security product.

## The problem it addresses

Network intrusion detection systems often give a verdict with no explanation, or are trained and tested only on lab data and then trusted on real networks. LensNet tries to be honest about both:

- every flow shows **why** it was or was not classified (for example "Insufficient Data" when a connection is still open);
- every AI result is labelled a **prediction, not proof**;
- flows the model was not trained to judge (for example IPv6, or values outside the training range) are **rejected**, never silently called benign.

## What it can do

### Implemented

| Capability | Notes |
|---|---|
| **Live capture** on this Windows PC | Windows raw socket (default) or `pktmon`. Needs Administrator. IPv4 only. No Npcap or other driver is installed |
| **Flow assembly** | Packets are grouped into flows with CICFlowMeter-style rules: FIN, 120 s maximum, RST + 2 s, UDP idle 10 s, end of capture |
| **Eligibility gate** | Each finished flow is checked before the model sees it: AI Classified, Insufficient Data, Rejected (not supported / outside training range / invalid values), Not Evaluated |
| **Classification** | One HistGradientBoosting model ("S69"): 69 input features, 7 classes (Benign, DoS, DDoS, PortScan, BruteForce, WebAttack, Bot). Model files are hash-checked on load |
| **Alerts** | Raised only when the predicted class is an attack class |
| **Explanation** | For each scored flow, which features most changed the model's answer (feature substitution against typical benign traffic; not causal) |
| **Replay** | Recorded CICIDS2017 flows (validation data) or a saved `.pcap`/`.pcapng` file, shown in the same dashboard, kept separate from live data |
| **Dashboard** | Local web page: live view, replay view, flow table, filters, alerts, a detail drawer per flow. An "Advanced" page keeps the older full replay console |
| **Security controls** | Binds to `127.0.0.1` only; host allow-list; JSON-only POSTs; same-origin (CSRF) check; request size limit; security headers. Internal addresses are masked in the live view |

### Planned, not implemented

- Website or application attribution for flows (designed, deferred to the next semester).
- Open-set "unknown attack" tiers (S2): researched and evaluated, **not** activated in the dashboard.
- Database storage, user accounts and authentication.
- IPv6 classification, Linux or macOS capture.

## Tech stack

- **Python 3.12** (standard-library HTTP server; no web framework)
- **scikit-learn 1.6.1**, NumPy, SciPy, pandas, joblib (versions pinned with hashes in `requirements.txt`)
- **Plain HTML, CSS and JavaScript** for the dashboard (no build step, no external scripts)
- **pytest** for Python tests; **Node.js** (optional) for the small dashboard label tests
- Training data: **CICIDS2017** (Canadian Institute for Cybersecurity)

## Architecture

```
 Network adapter ──► monitoring_agent/      raw socket or pktmon capture (Administrator)
                          │ packets
                          ▼
                     backend/services/live.py     flow assembly + end-of-flow rules
                          │ finished flows (77 raw features)
                          ▼
                     backend/services/classifier.py   eligibility gate ──► S69 model (models/)
                          │ outcome, class, probabilities, explanation
                          ▼
                     backend/services/replay.py   event store (live and replay kept apart), alerts
                          │ JSON API on 127.0.0.1:8765
                          ▼
                     frontend/                    dashboard in your browser

 Replay sources: recorded CICIDS2017 flows (data/processed) or a PCAP file (data/pcap) ─► same model
```

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Folder layout

```
backend/            HTTP server (backend/api/server.py) and services: live sessions, classifier, replay, PCAP reading
monitoring_agent/   packet capture back ends (raw socket, pktmon)
frontend/           dashboard: index.html (main), advanced.html (older full console)
ml/                 data preparation, training, evaluation and inference code
models/             model versions; active.json names the one in use
tools/              developer checks (e.g. comparison with the reference CICFlowMeter)
tests/              pytest suite; tests/frontend has the Node label tests
data/               not included; created locally: raw/ (CICIDS2017 CSVs), processed/ (built dataset), pcap/ (your PCAPs)
docs/               user guide, architecture, data and model, decisions, testing, protocols
```

## Prerequisites

- **Windows 10 or 11.** Live capture uses Windows-only interfaces.
- **Python 3.12** (tested with 3.12.10), installed from python.org.
- **Administrator rights**, only if you want live capture. Replay works without them.
- **The CICIDS2017 "MachineLearningCSV" files** (8 CSVs, about 884 MB) and about 2 GB of free disk space. The server currently loads the processed dataset at startup, so it will not start without it (see Limitations).
- **Node.js 18 or later**, only for the tests: the dashboard label tests use it, and one Python test runs them. The application itself does not need Node.

## Installation

Open PowerShell in the project folder (the folder that contains this README).

1. Create a virtual environment:

```powershell
python -m venv .venv
```

2. Install the pinned packages (hash-checked):

```powershell
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements.txt
```

3. Create the folder `data\raw\` and put the 8 CICIDS2017 MachineLearningCSV files in it. They are read only, never changed.

4. Build the cleaned and split dataset (about 4 minutes):

```powershell
.\.venv\Scripts\python.exe -m ml.preprocessing.build_dataset
```

You do **not** need to train a model: the active model is already in `models\`.

## Configuration

There is no configuration file. The server takes these options:

| Option | Default | Meaning |
|---|---|---|
| `--port` | `8765` | Port for the dashboard |
| `--host` | `127.0.0.1` | Address to bind. Non-loopback addresses are refused unless `--allow-remote` is given (not recommended) |
| `--no-live-classify` | off | Capture and assemble live flows but do not run the model |

The active model is named in `models\active.json`.

## Running LensNet

### Start the backend

For live capture, open **PowerShell as Administrator** (Start menu → type PowerShell → right-click → Run as administrator), go to the project folder, then run:

```powershell
.\.venv\Scripts\python.exe -m backend.api.server
```

Wait for `LensNet demo ready: http://127.0.0.1:8765`. The first line says whether Administrator rights are present.

### Open the dashboard

Open **http://127.0.0.1:8765** in your browser.

### Use it

- **Live view:** press **Start Monitoring**, use the PC normally (for example open and then close a few websites), then press **Stop Monitoring**. Flows appear in the table; finished ones get a result.
- **Replay view:** choose a recorded CICIDS2017 day or a PCAP file, press **Start replay**.
- Click any row to see the details, the model's probabilities and the explanation.

The step-by-step guide is in [docs/USER_GUIDE.md](docs/USER_GUIDE.md) ("How to Use LensNet").

### Stop it

Press **Stop Monitoring** in the dashboard if a capture is running, then press **Ctrl+C** in the PowerShell window running the server.

## Running the tests

Python tests (about 1 minute):

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Dashboard label tests (needs Node.js):

```powershell
node --test tests/frontend/labels.test.mjs
```

Most tests use small synthetic data. **3 tests need the processed dataset** and fail with `FileNotFoundError` without it; two of them also need the validation split, created once after building the dataset:

```powershell
.\.venv\Scripts\python.exe -m ml.training.s1_reliability split
```

Details: [docs/TESTING.md](docs/TESTING.md).

## Where the model files are

- `models\active.json` names the active model: `lensnet-hgb-stable-f69-cicids2017_v1-20261113-225200`.
- Only this model version is included in the repository. That folder holds `model.joblib`, `preprocessor.json`, `manifest.json` (with SHA-256 hashes) and supporting files. A file whose hash does not match is refused at load time.
- Do not edit files inside a model folder. New versions go in new folders.

How the model was built and evaluated: [docs/DATA_AND_MODEL.md](docs/DATA_AND_MODEL.md).

## Limitations

- **Lab-trained.** The model learned from CICIDS2017, recorded in a lab in 2017. Its scores say nothing reliable about real networks; real traffic was only used to check that the pipeline works, not to measure accuracy.
- **Predictions are not proof.** An alert means the model's most probable class is an attack class, nothing more.
- **Known weaknesses:** Bot traffic is mostly missed; some decisions lean on shortcut features such as the destination port.
- **IPv4 only, Windows only, this PC only.** It captures traffic to and from this computer, not a whole network.
- **Feature approximation.** Live and PCAP features are rebuilt to imitate CICFlowMeter; some (e.g. bulk features) are not reproduced exactly. See [docs/LIVE_FEATURE_COMPATIBILITY.md](docs/LIVE_FEATURE_COMPATIBILITY.md).
- **Dataset needed at startup.** The server loads the processed CICIDS2017 data for recorded replay and for the training ranges used by the live gate; without it, it stops with an error.
- **No storage, no login.** Results live in memory and are lost when the server stops.

## What is not included in this repository

- **The CICIDS2017 dataset** and anything derived from it (the processed dataset, the S2 research bundle, evaluation outputs). Download the dataset from its publisher and build it locally (Installation).
- **Packet captures and logs.** No real traffic from any network is included.
- **Older and experimental model versions.** Only the active model is included.

## Dataset and licence

- LensNet's model was trained on **CICIDS2017**, published by the Canadian Institute for Cybersecurity (University of New Brunswick). Its publisher asks users to cite: I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018. Check the publisher's current terms before redistributing the dataset or anything derived from it.
- **No licence has been chosen for this code yet.** Until one is added, default copyright applies and others may not reuse the code.

## Further documents

| Document | Purpose |
|---|---|
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | How to Use LensNet, step by step, with troubleshooting |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components and data flow |
| [docs/DATA_AND_MODEL.md](docs/DATA_AND_MODEL.md) | Dataset, cleaning, split, models, results |
| [docs/LIVE_CAPTURE.md](docs/LIVE_CAPTURE.md) | Live capture design and flow rules |
| [docs/TESTING.md](docs/TESTING.md) | Test coverage and results |
| [docs/DECISIONS_LOG.md](docs/DECISIONS_LOG.md) | Approved decisions and their measured effect |
