# UDP idle rule vs CICFlowMeter: feature-parity investigation (2026-12-03)

**Status: decided (owner, 2026-12-03): keep 10 s (option A)** — `DECISIONS_LOG.md` L2-UDP-1. The live UDP idle limit (`UDP_IDLE_US = 10 s` in `backend/services/live.py`) is unchanged; revisit after a real-capture parity measurement.

**Reproduce:** `.venv\Scripts\python.exe -m tools.udp_idle_parity --json data\metadata\udp_idle_parity.json`.
- It uses the project's own `FlowTable` and `Flow.features`; nothing is re-implemented.
- It uses the active S69 model, unchanged.
- Packets are synthetic, and nothing is captured.

## 1. The two rules

| | CICFlowMeter-V3 (S69's training data) | LensNet live (Step 3) |
|---|---|---|
| A UDP flow ends | 120 s after its first packet (there is no idle rule) | after **10 s of silence**, or at 120 s |
| A later packet on the same 5-tuple | joins the same flow (if within 120 s of the start) | starts a **new** flow; `early_end_conflicts` +1 |
| Typical DNS answer reported after | up to 120 s | about 10 s |

## 2. Which of the 69 model inputs can change

When a UDP flow is split, each part is described from its own packets only.

| Group | Inputs | Can a split change it? | Seen changing in the synthetic tests |
|---|---|---|---|
| Duration, counts, bytes, rates | Flow Duration, Total Fwd/Bwd Packets, Total Length of Fwd/Bwd Packets, Flow Bytes/s, Flow Packets/s, Fwd/Bwd Packets/s, Subflow ×4, act_data_pkt_fwd, Fwd/Bwd Header Length, Average Packet Size | Yes, always | Yes |
| Inter-arrival times | Flow IAT Mean/Std/Max/Min, Fwd IAT Total/Mean/Std/Max/Min, Bwd IAT Total/Mean/Std/Max/Min | Yes. **The long gap itself disappears**: Flow IAT Max can never exceed 10 s live | Yes |
| Active / Idle periods | Active Mean/Max/Min, Idle Mean/Max/Min (also Active Std / Idle Std when there are 2+ periods) | Yes. **Idle periods ≥ 10 s cannot exist live**, so Idle Max/Mean/Min collapse to 0 | Yes (Std not in these cases) |
| Packet-length statistics | Fwd/Bwd Packet Length Max/Min/Mean/Std, Min/Max Packet Length, Packet Length Mean/Std/Variance, Avg Fwd/Bwd Segment Size | Yes, when packet sizes differ before and after the gap | Yes (varied-size scenarios) |
| Direction | Destination Port, and fwd ↔ bwd for every directional input | Yes, if the **other side** speaks first after the gap (the new flow's "forward" is reversed) | Yes (`quic_gap_15s_server_speaks_first`) |
| Down/Up Ratio | | Yes, in principle (an asymmetric split) | Not in these cases |
| Cannot change for UDP | 11 TCP-flag inputs (always 0 live), Init_Win_bytes_forward/backward (−1 for UDP), min_seg_size_forward (constant UDP header) | No | No |

**In total: 55 of the 69 inputs can be affected, and 53 changed in at least one synthetic split.**

## 3. Synthetic results

The table shows how many flows each rule produces, and the S69 outcome of each flow.

| Scenario | CIC 120 s | Live 10 s | Live 30 s | Live 60 s |
|---|---|---|---|---|
| DNS query/answer | 1 · Benign | identical | identical | identical |
| NTP request/reply | 1 · Benign | identical | identical | identical |
| QUIC burst, no gap | 1 · Benign | identical | identical | identical |
| QUIC, 9 s gap | 1 · Benign | identical | identical | identical |
| QUIC, 15 s gap, client resumes | 1 · Benign | **2** · Benign, Benign (49 / 46 inputs differ) | identical | identical |
| QUIC, 15 s gap, **server** speaks first | 1 · Benign | **2** · Benign, Benign (2nd direction-flipped) | identical | identical |
| QUIC, 45 s gap | 1 · Benign | **2** · Benign, Benign | **2** · Benign, Benign | identical |
| Keep-alive every 15 s, 110 s | 1 · Benign | **8** two-packet flows · all Benign | identical | identical |
| Keep-alive every 25 s, 110 s | 1 · Benign | **5** two-packet flows · all Benign | identical | identical |
| One-way announcement every 20 s (SSDP/mDNS-like) | 1 · Benign | **6 one-packet flows · all "Too little data"** (never classified) | identical | identical |
| Voice-like stream, 20 ms packets, 60 s | 1 · Benign | identical | identical | identical |

**What this shows:**
- Flows without a gap longer than the limit are **identical** to CICFlowMeter. This covers most DNS/NTP exchanges and continuous streams.
- With a gap longer than the limit, up to 49 inputs differ. **In these benign-looking cases S69's verdict did not change.**
- One effect does lose information: periodic one-way traffic becomes many **one-packet flows** that are never classified.
- These are synthetic patterns. They show *which* inputs move and in which direction. They are **not** a measurement on real traffic.

## 4. Evidence from S69's training partition

UDP rows are identified as `Init_Win_bytes_forward = −1`. There are 1,746,602 training rows.

- **UDP rows:** 553,292 (31.7 %).
- **By class:** **553,291 Benign and 1 PortScan.** S69 has essentially **no UDP attack examples**.
- **UDP rows with a gap the live rule would split:**

  | Gap longer than | Rows | Share of UDP | Main destination ports |
  |---|---|---|---|
  | 10 s | 36,100 | 6.5 % | 53 DNS (28,385), 123 NTP (6,278) |
  | 30 s | 29,412 | 5.3 % | 53, 123 |
  | 60 s | 21,184 | 3.8 % | 53, 123 |

- **UDP rows with at most 2 packets:** 41 %, so short DNS-like flows are very common in training.

**Implications:**
1. **Detection:** S69 cannot recognise UDP attacks under either rule, because it never learned any. The UDP rule cannot make UDP attack detection better or worse.
2. **False alarms:** the rule can change S69's verdicts on benign UDP traffic. No change appeared in the synthetic cases, but this is unmeasured on real traffic.
3. **Raising the limit is a weak fix:**
   - Most training flows that the rule would split are repeated DNS/NTP exchanges on the same 5-tuple, often with gaps over 60 s.
   - Raising the limit from 10 s to 60 s still leaves 3.8 % of UDP-like flows split, and it raises DNS result latency from about 10 s to about 60 s.
   - 30 s does remove the 15–25 s keep-alive and announcement splits in the synthetic tests.

## 5. Recommendation (for the owner's decision)

| Option | Latency (DNS result) | Parity | Effort / risk |
|---|---|---|---|
| **A. Keep 10 s (current)** | ≈10 s | identical for gap-free flows; 6.5 % of training-like UDP flows would be split; periodic one-way traffic becomes unclassified | none |
| B. 30 s | ≈30 s | removes 10–30 s splits (keep-alives every 15–25 s); 5.3 % still split | one constant |
| C. 60 s | ≈60 s | 3.8 % still split | one constant |
| D. CICFlowMeter's 120 s only | up to 120 s | exact | one constant; brings back the 2-minute delay Step 3 removed |
| **E. Provisional + final** (validated alternative) | ≈10 s provisional, final at 120 s | **exact for every final result** | new "supersede" semantics in the store and the alerts; separate approval needed |

**Recommendation: keep option A for now. Do not change the timeout yet.**
- The measurable parity cost is confined to benign UDP, where S69 has no attack knowledge.
- No synthetic split changed a verdict.
- B and C trade much more latency for a modest parity gain.

**Next step, before any change:** measure on real traffic (needs your approval for a capture session).
1. Count `early_end_conflicts` per UDP flow.
2. Compare S69's verdicts on the split flows with the same packets re-assembled under the CICFlowMeter rule.
3. Use a header-only PCAP and the offline extractor, which keeps the CICFlowMeter rule.

If that shows verdict changes or false alarms, option E is the principled fix:
- A UDP flow gets a *provisional* result at 10 s of silence.
- Its packets are kept until CICFlowMeter would end it (120 s after the start).
- If more packets arrive, the merged flow is classified again and the provisional record is superseded.
- If none arrive, the provisional result is already exact (proven by `tests/test_flow_lifecycle.py::test_early_end_keeps_cicflowmeter_features_when_no_more_packets`).

**Independently of the timeout:** UDP attacks (floods, amplification, scans over UDP) are outside S69's training. Detecting them needs the separate behavioural path planned in the brief (Priority Six), not the UDP timeout.
