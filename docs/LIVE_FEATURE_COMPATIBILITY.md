# Live feature compatibility with S69 (CICFlowMeter-V3 / CICIDS2017)

_2026-11-22. Train and validation partitions only; the locked test partition was not read (`test_access_log.jsonl` unchanged)._

## 1. Problem
S69 was trained on CICIDS2017 flow records produced by **CICFlowMeter-V3** (Java + jnetpcap). Live flows must reproduce the conventions of *that output*, including its quirks, or S69 sees inputs unlike its training data. The first live run (2026-11-21) showed real flows failing the training-range gate on `ACK Flag Count`.

## 2. What could be used as a reference
| Option | Status |
|---|---|
| Original CICFlowMeter-V3 (Java) on our PCAP | **Not runnable here.** No Java; jnetpcap needs the Npcap/WinPcap driver (a system driver install, not approved). CICIDS2017 raw PCAPs (tens of GB) are not available locally |
| Python `cicflowmeter` 0.5.0 (PyPI) | Installed in an isolated `.venv-ref`. Its definitions **contradict CICIDS2017** in 7 documented ways (§5), so it cannot serve as ground truth. Used only for features whose definitions coincide |
| **The CICIDS2017 training rows themselves** | Used as the primary oracle. Identities between the features reveal the V3 conventions exactly (§3) |

## 3. Conventions measured on 300,000 training rows (`data/metadata/live_extractor_conformance.json`)
| Convention in CICIDS2017 rows | Evidence | LensNet extractor before | Now |
|---|---|---|---|
| Flow-level length stats count the **first packet's payload twice**: Packet Length Mean = (total + first)/(n+1), Average Packet Size = (total + first)/n | 100% of rows; variance of {a,a,b} matches 100% of 1+1-packet flows (versus 26% for {a,b}) | standard | ✔ |
| `Init_Win_bytes_backward` = window of the **last** backward packet | Handshake flows with ≥3 backward packets show scaled windows (229, 235, …), not SYN-ACK windows | first | ✔ |
| UDP "header" = 20 bytes per packet (V3/jnetpcap artefact); 8 never occurs | 94,707 UDP rows: per-packet header 20 or 32, never 8 | 8 | ✔ (20) |
| Active periods recorded only when a >5 s idle gap closes them | Active = Idle = 0 for 100% of flows shorter than 5 s | final segment added | ✔ |
| Flows always have ≥ 2 packets (CICFlowMeter does not output 1-packet flows) | 100% | 1-packet flows scored | ✔ marked `incomplete`, never scored |
| Flow ends on the first FIN or a packet >120 s after the flow start; no idle split | duration ≤ 120 s in 100% | 10 s idle split live | ✔ (live emits at FIN or start + 120 s, identical to offline) |
| The ten TCP-flag features are 0/1 and **internally duplicated** (Fwd PSH = SYN, Fwd URG = CWE, RST = ECE on every row); Bwd PSH/URG always 0 | 100% | per-packet counts (out of range) | see §4 |
| Packet lengths are payload bytes; header length is the TCP header; sample std; Down/Up = floor; subflow = totals; µs times; rates per second | 100% (IAT rows differ only by CSV rounding to 3 significant figures) | ✔ | ✔ |

## 4. TCP flags: not recoverable, neutralised, impact measured
The flag columns' row-wise duplicates and implausible rates (URG set in 7% of flows) show that V3 did not record real flag counts. Their meaning cannot be reconstructed without the original packets. S69's sensitivity was measured on `val_select` (187,132 rows):

| Flag features set to | Agreement with S69's original predictions | Macro-F1 (baseline 0.9585) |
|---|---|---|
| **0 (chosen)** | **99.99%** | **0.9584** |
| permuted between flows | 97.3% | 0.905 |
| 1 ("seen in the flow") | 92.9% | 0.887 (benign FPR 8.6%) |

Setting them to 0 changes 0.01% of S69's validation predictions, whereas any guess at real counts damages it. The real flags are kept as flow metadata (`tcp_flags_seen`) for display.

Other sensitivities, for context: header length +20 bytes/packet (IP+TCP): macro-F1 0.920; backward window permuted: 0.835. This is why §3 matters.

## 5. Independent reference comparison (identical PCAP input)
`tools/reference_compare.py` runs both extractors on the same PCAP and matches flows by 5-tuple. On the synthetic edge-case PCAP (`data/metadata/live_extractor_reference_compare_synthetic.json`):
- **CICIDS2017 conformance rules fully satisfied:** LensNet **22/22**, reference **16/22**.
- **Features with coinciding definitions** (duration, backward counts and IATs, flow/forward IAT max and total, idle, destination port), after converting the reference's seconds to µs: agree, except where the reference deviates (sample vs population std; a spurious first idle period).
- **Reference deviations from CICIDS2017:** seconds instead of µs; first packet duplicated in *all* statistics including counts; whole-frame packet length; IP-header bytes; per-packet flag counts and first window; population std; spurious initial idle.

The same tool runs on real captures: start live monitoring with "Save packet headers to a file" ticked (payload bytes zeroed), then run it on the file in `data/pcap/`.

## 6. Per-flow gate in the live pipeline
1. Fewer than 2 packets → `incomplete` (never scored).
2. IPv6, non-TCP/UDP, NaN or impossible values → `incompatible`.
3. Any feature outside the training min–max → `unknown` (S69 has no basis; not the S2 open-set scorer).
4. Otherwise S69 → `benign` or `known_attack` (alert).

None of 1–3 is ever counted as benign.

## 7. Residual limits (stated, not hidden)
- No byte-for-byte comparison with Java CICFlowMeter-V3 was possible (§2). Equivalence is established by the dataset's own identities and the flag sensitivity bound, not by a run of the original tool.
- Windows raw-socket capture sees outbound packets before NIC segmentation offload (LSO), so very large outbound "packets" can appear. CICIDS2017 was captured on the wire.
- S69's known weaknesses remain: Bot recall 0/293 on test; a heavy reliance on `Destination Port`; the S2 `unknown`/`uncertain` tiers are not activated.
