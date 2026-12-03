# LensNet user guide

Installation is covered in the [README](../README.md). This guide assumes the virtual environment exists, the packages are installed and the processed dataset has been built.

## How to Use LensNet

### 1. Start the server

1. Close any other LensNet server, so port 8765 is free.
2. For **live capture**, open **PowerShell as Administrator**: Start menu → type `PowerShell` → right-click → *Run as administrator*. For **replay only**, a normal PowerShell window is enough.
3. Go to the project folder (the one with `README.md`), for example with `cd "<path to the project folder>"`.
4. Start the server:

```powershell
.\.venv\Scripts\python.exe -m backend.api.server
```

5. Wait for `LensNet demo ready: http://127.0.0.1:8765`. The first console line must say `Administrator (needed for live capture): yes` if you want live capture.
6. Open **http://127.0.0.1:8765** in a browser.

Without Administrator rights the server, replay and dashboard all still work; only live capture is refused, with a clear message.

### 2. The dashboard at a glance

- **Header:** connection state, the active model, the data source and whether the AI is on.
- **View switch:** *Live capture* or *Replay*. A badge shows the current source: **LIVE CAPTURE**, **RECORDED DATASET REPLAY** or **PCAP REPLAY**. Live and replay results are stored and counted separately; switching view never mixes them.
- **Pipeline strip:** Live capture → Packet capture → Flow extraction → Classification → Alert generation, each with a running count.
- **Metrics:** packets, active and completed flows, AI classified, attack alerts, duration, processing delay.
- **All Network Flows:** one row per flow, with filters and a search box.
- **Attack Alerts:** flows whose predicted class is an attack class.
- **ⓘ icons:** hover for a definition.

### 3. Live monitoring (traffic of this PC)

1. Choose the **Live capture** view. Leave *Network adapter* on the main connection (the one with internet access).
2. Optional: tick **Save packet headers (payload zeroed)** to keep a `data/pcap/live-*.pcap` file for later checks. Every payload byte is zeroed.
3. Press **▶ Start Monitoring**. The banner says capture has started and turns green only when packets actually arrive.
4. Use the PC normally. For example open two or three websites in another tab, then **close those tabs** so the connections end.
5. Rows appear within about a second, first as **Active**. A flow is **Completed** when:
   - the connection closes (TCP FIN), or is reset (RST, plus 2 s);
   - a UDP flow is idle for 10 s;
   - it reaches 120 s;
   - or capture stops.
6. Each completed flow shows one result:

   | Result | Meaning |
   |---|---|
   | **AI Classified** → BENIGN or an attack class | The model scored the flow. The confidence is the model's probability for that class |
   | **Insufficient Data** | Only one packet was seen; the model learned from flows with at least two |
   | **Rejected: outside training range** | Some feature values are outside anything seen in training |
   | **Rejected: not supported** | The model cannot judge this flow type (for example IPv6) |
   | **Rejected: invalid values** | Impossible feature values |
   | **Not Evaluated (AI off)** | The server was started with `--no-live-classify` |

   Rejected and not evaluated flows are **never counted as benign**. Every AI result is a **prediction, not proof**.
7. Press **■ Stop Monitoring**. Flows still open are finished and processed; wait until the banner says monitoring has stopped.

### 4. Replay (recorded dataset or PCAP)

1. Choose the **Replay** view.
2. **Replay source:**
   - a recorded **CICIDS2017** day (validation data, never used for training; the locked test data is never read), or
   - a `.pcap` / `.pcapng` file you placed in `data\pcap\` (create the folder if needed, then reload the page).
3. For recorded data, **Start at** can jump to the first flow of a given class in the same day.
4. **Flows per second** (0 = as fast as possible) and **Maximum flows** (0 = whole source).
5. Press **▶ Start replay**. Each run gets its own session and counters. Recorded rows also show the dataset's **lab label** beside the prediction, for comparison only; the model never sees it.

Suggested demonstration: *Wednesday-workingHours* from the beginning at 200 flows/s shows DoS alerts. *Friday-…-Morning* from the first Bot flow shows a known weakness: most Bot flows are predicted Benign.

### 5. Investigate a flow

Click a row or an alert. The drawer shows:

- connection details (addresses masked in the live view for private hosts);
- the result, the predicted class and all class probabilities;
- the explanation: which features, when replaced by typical benign values, most lower the model's probability (the model's own response; it ignores feature interactions and is not causal);
- for unscored flows, the reason they were not classified.

### 6. Clear and stop

- **Clear** empties only the current view (live or replay), and only when nothing is running.
- Stop the server with **Ctrl+C** in its PowerShell window. Results are held in memory and are lost when the server stops.

### 7. Advanced page

The **Advanced** link opens the older full replay console (`advanced.html`). It is kept for reference and works against the same server.

## Optional checks on a saved capture

With a file saved in step 3.2:

```powershell
.\.venv\Scripts\python.exe -m backend.services.conformance --pcap data\pcap\<file>.pcap
```

Comparing with the reference CICFlowMeter needs a separate environment (`.venv-ref`, see [LIVE_FEATURE_COMPATIBILITY.md](LIVE_FEATURE_COMPATIBILITY.md)):

```powershell
.\.venv\Scripts\python.exe -m tools.reference_compare data\pcap\<file>.pcap
```

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| "Administrator rights are required…" | Server not elevated. Restart it from an Administrator PowerShell |
| Port 8765 in use | Another server is running. Close it, or add `--port 8800` and open that port |
| Server stops at "Loading recorded flows" | The processed dataset is missing. Build it (README, Installation step 4) |
| Packets stay at 0 | Wrong adapter (pick the one with internet access), or no traffic. Open a website |
| Most flows are "Rejected: not supported" | Probably IPv6 traffic; the model is IPv4-only |
| *pktmon* method error | Use the raw socket method. pktmon fails if another pktmon session runs (`pktmon stop` in an Administrator shell ends it) |
| Page says it cannot reach the server | The server stopped. Start it again; the page reconnects by itself |
| Request refused (421) | Open the dashboard as `http://127.0.0.1:8765` or `http://localhost:8765`; other host names are blocked on purpose |

## Security notes

- The server listens on `127.0.0.1` only. It is not reachable from other machines.
- Browser requests from other sites are refused (same-origin check); POSTs must be JSON.
- Nothing changes Windows security or firewall settings. If a Windows Firewall prompt appears, *Cancel* leaves the firewall unchanged.
- Capture only on networks and devices you own or are authorised to monitor.
