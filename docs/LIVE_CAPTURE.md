# LensNet — Live capture

## Pipeline
```
interface ──► monitoring_agent/capture.py ──► backend/services/pcap_flows.FlowTable ──► backend/services/live.py
 (real packets)   raw socket | pktmon            bidirectional flows, 77 features         batches, IP pseudonyms
      ──► S69Classifier.compatibility (gate) ──► [classification ON] S69 ──► alerts (known_attack)
                                               └► [OFF or gate failed] monitored / incompatible
      ──► ReplayEngine + EventStore ──► /api/status, /api/events, /api/alerts ──► dashboard (1 s polling)
```

## Capture methods (no third-party driver; Npcap is not installed)
| Method | How | Scope | Rights |
|---|---|---|---|
| `rawsocket` (default) | `SIO_RCVALL` raw IPv4 socket bound to one local address | IPv4 packets sent and received on that interface. Not loopback, not IPv6 | Administrator |
| `pktmon` | Windows Packet Monitor, rotating 4 s chunks at NIC level, 128-byte snap length → `etl2pcap` → parsed → chunk files deleted. Duplicate records are removed | IPv4/IPv6, results delayed by about 4 s | Administrator |

Only headers are decoded: addresses, ports, lengths, TCP flags and window. No payload is stored. Capture runs only between Start and Stop.

## Flows and features
- **Key:** bidirectional 5-tuple. The first packet defines "forward".
- **A flow ends on (`end_reason`, Step 3, 2026-11-30):**
  - `fin`: the first TCP FIN (CICFlowMeter-V3 rule, always on);
  - `max_duration`: 120 s after the flow's first packet (CICFlowMeter rule, always on);
  - `rst` (live only): a TCP flow that has seen an RST, after 2 s of silence (`RST_GRACE_US`). Trailing packets inside the grace still join the flow. CICFlowMeter-V3 itself does not end flows on RST;
  - `idle` (live only): a UDP flow after 10 s of silence (`UDP_IDLE_US`). TCP without FIN/RST keeps the 120 s rule (`TCP_IDLE_US = None`) because idle keep-alive connections are common;
  - `post_close_idle` (live only): packets trailing a FIN-closed connection (`tail_of`) end after 2 s of silence;
  - `capture_stopped`: flows still open when monitoring stops are finalized and processed, not dropped;
  - `end_of_file`: PCAP replay. **File replay uses only the CICFlowMeter rules** (no early rules), as before.
- **Parity:** the early rules change only *when* a flow ends, never how its features are computed. If no further packet arrives on that 5-tuple within the 120 s window, the features are identical to CICFlowMeter's (tested). When one does arrive, the new flow carries `continuation_of` and `early_end_conflicts` counts it. This is the measurable cost of the lower latency.
- **Lifecycle fields** on every live flow record: `end_reason`, `insufficient_data` (fewer than 2 packets: kept and shown, never scored), `post_close_tail` / `tail_of` (one-packet fragment after a FIN close), `continuation_of`, `latency_s` (last packet → result), and the gate's `eligibility` (`classified`, `insufficient_data`, `outside_training_range`, `not_supported`, `eligible_not_scored`).
- **Sessions (fix, 2026-12-01):** every Start creates fresh runtime state: a new capture, flow table, assembler thread and its **own** stop event. Start/Stop requests are serialized; a Start while running is refused (409) without changing anything; Stop is safe to repeat. (Before this fix, a Start after a Stop reused the engine's still-set stop event and produced a dead session; `tests/test_live_restart.py`.)
- **Stopping vs stopped (2026-12-03):** after Stop, a live session reports `state = "stopping"` (health `stopping`) until every flow finalized at Stop has been checked, and only then `stopped`. This holds even when the work outlasts the server's 5 s Stop wait. The dashboard shows "Stopping — finishing open connections…" in that phase.
- **Dashboard visibility (2026-12-03):** the live table has a **Model eligibility** column. Its wording was revised the same day to AI Classified / Insufficient Data / Rejected: outside training range / Rejected: not supported / Rejected: invalid values / Not Evaluated (AI off) / Not Evaluated yet, with tooltips stating that a prediction is not proof. Plain-language reasons appear in the flow panel. The tiles **Skipped: AI behind** (`flows_dropped_backlog`) and **Early-end splits** (`early_end_conflicts`) show the pipeline-integrity counters. Wording lives in `frontend/labels.js` (unit-tested with Node: `node --test tests/frontend/labels.test.mjs`). UDP idle-rule parity: see `docs/UDP_IDLE_PARITY.md`.
- **Threads:** a flow-assembler thread drains the capture queue and finalizes flows; the classifier runs on the engine thread. A slow classifier therefore cannot stall packet handling. Finished flows wait in a bounded list (100,000); overflow would be counted in `flows_dropped_backlog`, never hidden. The store refuses a second record of the same `(session_id, flow_id)` (`duplicates_skipped`).
- **Measured latency** (synthetic packets, `python -m tools.latency_bench`, 2026-11-30), last packet → result:

  | Flow type | Before | After |
  |---|---|---|
  | TCP closed by FIN | 1.0 s | 0.03 s |
  | TCP refused (SYN → RST, port-scan probe) | 120 s | 2.3 s |
  | TCP aborted by RST | 120 s | 2.2 s |
  | UDP DNS query/answer | 120 s | 10.2 s |
  | UDP burst then silence | 118 s | 10.4 s |
  | Trailing ACK after a close (fragment) | 120 s | 2.3 s |
  | TCP SYN with no reply | 120 s | 120 s (unchanged: CICFlowMeter rule) |

  Of the remaining delay, queueing was ≤ 16 ms and gate + S69 ≤ 48 ms; almost all of it is waiting for the flow to end. The dashboard refreshes once a second on top of this. These are pipeline measurements on synthetic packets, **not** a real-capture or detection-accuracy result.
- **Features:** 77 CICFlowMeter-style features in S69's input order (`pcap_flows.Flow.features`). These are approximations: bulk = 0, subflow = totals, header length = transport header.

## Compatibility gate (per flow)
A flow is scored only if all of these hold:
1. 77 features in model order, all numeric.
2. No NaN.
3. No physically impossible negative values.
4. IPv4 TCP/UDP.
5. Every finite feature inside the min–max range of the training partition.

The training ranges load in the background about 5 s after startup. Until then every live flow is `incompatible` ("reference still loading").

**What is not established:** the extractor has not been validated against CICFlowMeter on the same packets (no CICIDS2017 PCAPs are available locally). Live classification is **on by default** (`--no-live-classify` turns it off; flows are then `monitored`, shown as "Not Evaluated (AI off)"). Results are marked experimental. Alerts on live traffic are real S69 outputs on real flows, but their accuracy on this network is unmeasured.

## Live dashboard data (per-flow visibility, 2026-11-22)
- **Flow id:** every flow gets `flow_id` (1, 2, 3 …) when its first packet is seen (`FlowTable.next_uid`). It stays the same from open to classified. Each monitoring session has a `session_id` (`<server_id>-<n>`). Every flow record and alert carries both.
- `GET /api/live/flows?limit=N` returns flows not yet given to the classifier, each with `state` set to `open` or `finishing` (ended, about to be classified). Since Step 3 there is no `unfinished` state: flows open at Stop are finalized (`capture_stopped`) and processed. It also returns the `session_id`.
- `GET /api/status` → `live` now also reports `flows_finalized`, `end_reasons`, `post_close_tails`, `early_end_conflicts`, `flows_dropped_backlog`, `finalization_rules`, and `latency` (median / p95 / max per stage: waiting for flow end, queued, gate + classifier, total).
- `GET /api/events?session=<id>&after=<event id>` and `GET /api/alerts?session=<id>&after=…` return only that session's completed flows and alerts, oldest first, so a client paging with `after` never skips one. Events include `flow_id`, forward/backward packets and bytes, `duration_s`, the TCP flags seen and, for attacks, `alert_id`. Alerts include `flow_id`.
- `GET /api/events/<id>` also returns `range_check`: every feature outside the training min–max, with its value and range. Non-finite feature values are sent as the strings `"inf"`/`"nan"`, so the response is strict JSON.
- `/api/status` → `live` now includes per-session `outcomes`, `classified` (BENIGN + attack only), `flows_processed` and `alerts`. These are counted from the results the gate and S69 actually returned.
- **Explanations:** the existing single-feature substitution (`S69Classifier.explain`). It is shown only for flows S69 scored. Otherwise the panel says it is unavailable and gives the backend reason. SHAP is not installed.

## Verification status
- Automated: `tests/test_live.py` covers the flow table (matches file extraction and idle sweep), the live session, the gate, the non-admin capture error and the full API path with a test-fixture capture.
- `tests/test_live_restart.py`, `tests/test_flow_lifecycle.py`, `tests/test_dashboard_visibility.py` and `tests/test_replay_separation.py` cover restart, end rules, dashboard visibility and live/replay separation.
- Manual live capture (Administrator), following `USER_GUIDE.md` §3: carried out on 2026-12-03 on the owner's own laptop (Wi-Fi, ordinary browsing, no attack traffic): 344 s, 1,985 packets, 188 completed flows, 161 AI Classified (all Benign), 26 Insufficient Data, 1 outside training range, 0 alerts, 0 dropped packets or flows; the dashboard matched the backend counts. A recheck on the renamed dashboard the same day (193 s, 1,578 packets, 123 flows: 107 AI Classified, all Benign; 15 Insufficient Data; 1 outside training range; 0 alerts, 0 drops) also matched. This verifies the pipeline end to end; it does not measure detection accuracy.
