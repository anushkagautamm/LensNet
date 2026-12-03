# LensNet — Feature Schemas and Packet-Truncation Analysis

The full per-feature tables are **generated from the real artefacts** in `docs/FEATURE_SCHEMA_TABLES.md` (`python -m ml.preprocessing.schema_doc`). This page explains how the four schemas relate, and why the planned capture snap length is safe.

## 1. Four schemas, one chain

| Schema | Count | Where it lives | Produced by |
|---|---:|---|---|
| **A. Raw CSV** | 79 columns = 77 unique features + 1 duplicate + `Label` | `data/raw/*.csv` (CICFlowMeter output) | CIC, 2017 |
| **B. Extracted** | **77** named features (the duplicate appears once) | `FlowRecord.features` (Phase 2, S3); `preprocessor.json → input_features` | `build_dataset` (from CSV) / LensNet flow extractor (from packets) |
| **C. Transformed** | **69** | In memory only | `FeaturePreprocessor.transform`: ±inf → NaN, NaN → training median, 8 constant features dropped |
| **D. Model input** | **69**, in the exact order of `preprocessor.json → kept_features` = `model_config.json → feature_order` | `model.joblib` (`n_features_in_ = 69`) | Same matrix as C |

**Reconciling 79 → 77 → 69:**
- −1 duplicate column: `Fwd Header Length` at raw index 55, verified identical to index 34 in all 8 files.
- −1 `Label`.
- −8 features that are constant (always 0) in training: `Bwd PSH Flags`, `Bwd URG Flags`, and the six `Fwd/Bwd Avg Bytes/Bulk`, `Avg Packets/Bulk`, `Avg Bulk Rate` features.

**Why the extractor still produces all 77:**
- The preprocessor validates the full 77-feature input, so the schema must match exactly.
- The 8 dropped features don't affect predictions.
- They are useful for drift monitoring. A real network that produces non-zero `Bwd PSH Flags` is itself evidence of a difference from training, or of CICFlowMeter quirks in the 2017 data.

**Metadata is not part of any schema:** IPs, source port, protocol, timestamps and flow ID travel separately in `FlowRecord`. `Destination Port` *is* a model feature; experiment E0 (S1) tests removing it.

**Units:** the units in the tables follow CICFlowMeter conventions (times in microseconds, rates per second, lengths in bytes) and are marked **provisional**. S3 will write the exact definition of each feature into `docs/FEATURE_SPEC.md`, and E1 (if approved) will check them against real CICFlowMeter output.

## 2. Packet truncation: is a 128-byte snap length safe?

### What each feature needs from a packet

| Feature group | Needs | Location in packet | Affected by truncation? |
|---|---|---|---|
| Durations, inter-arrival times (IAT), Active/Idle, all `/s` rates | Capture timestamp | Capture record header (not packet bytes) | **No** |
| Packet counts, subflow packets, Down/Up ratio | Flow key + direction | IP addresses, protocol, transport ports (first 4 bytes of TCP/UDP) | Only if the headers are cut |
| All payload **length** statistics, `act_data_pkt_fwd`, bulk features | Payload size = IP total length − IP header length − transport header length | IPv4 total length / IPv6 payload length, IHL, TCP data offset or UDP's fixed 8 bytes | **No**: computed from header *fields*, never by counting captured bytes |
| `Fwd/Bwd Header Length`, `min_seg_size_forward` | IP header length, TCP data offset | Header fields | Only if the headers are cut |
| Flag counts, PSH/URG features | TCP flags byte | TCP byte 13 | Only if the headers are cut |
| `Init_Win_bytes_*` | TCP window | TCP bytes 14–15 | Only if the headers are cut |
| `Destination Port` | Destination port | TCP/UDP bytes 2–3 | Only if the headers are cut |

**No feature needs payload bytes or TCP option contents.** Everything needed lies within the fixed first 20 bytes of the TCP header (8 for UDP), plus the full IP header and the link-layer header.

### Bytes required in the worst case

| Encapsulation | Link | IP | Transport (fixed part) | Total | Fits in 128? |
|---|---:|---:|---:|---:|---|
| Ethernet + IPv4 (no options) + TCP | 14 | 20 | 20 | **54** | ✅ |
| Ethernet + 2 VLAN tags + IPv4 with maximum options + TCP | 22 | 60 | 20 | **102** | ✅ |
| Ethernet + VLAN + IPv6 + TCP | 18 | 40 | 20 | **78** | ✅ |
| Ethernet + 2 VLAN tags + IPv6 + ≤ 46 bytes of extension headers + TCP | 22 | 86 | 20 | **128** | ✅ (just) |
| IPv6 with > 46 bytes of extension headers (> 54 without VLAN tags), or tunnels (GRE, VXLAN, IPsec) | — | — | — | > 128 | ❌ Detected and flagged (see below) |

> **Correction (owner review):** an earlier summary implied that IPv6 traffic in general fits within 128 bytes. That is **not** true.
> - IPv6 extension-header chains have no fixed maximum. A single Hop-by-Hop or Destination Options header can be up to 2,048 bytes, and chains can be stacked up to the MTU.
> - 128 bytes covers only chains up to 46 bytes (with 2 VLAN tags) or 54 bytes (without VLAN tags).
> - The fraction of packets this rejects is **not yet known**. It will be measured, not assumed:
>   1. In S3 unit tests, on generated chains of 0–256 bytes (Hop-by-Hop, Routing, Fragment, Destination Options, AH, and combinations), recording which are rejected at each snap length.
>   2. In S4, on real local traffic: the share of IPv6 packets and of `header_truncated` packets, by protocol.

### Guarantees the extractor will implement (S3 acceptance tests)

1. **Wire length is preserved separately.** Each packet keeps `captured_len` (bytes stored), `wire_len` (the original length from the capture record) and `ip_total_len` (from the IP header).
   - Length features use `ip_total_len`.
   - `wire_len` is cross-checked: wire length should equal link header + IP total length, allowing for Ethernet minimum-frame padding.
   - Mismatches are counted, not hidden.
2. **No silent corruption.**
   - Before reading any field, the parser checks that `captured_len` covers the full IP header plus the fixed transport header.
   - If it doesn't, the packet is marked `header_truncated`, contributes to no statistic, and its flow is flagged `validity = "degraded: header_truncated"`. Such flows go to the `invalid` tier, never to the classifier.
3. **Fragments and unusual packets are counted, not guessed.** IP fragments after the first (no transport header), non-IP frames and unsupported encapsulations are counted per capture and reported.
4. **The truncation rate is measured.** S4 reports the share of `header_truncated` packets on real traffic. If it is above 0.1%, the snap length must be raised (for example to 192 bytes) with your approval.
5. **Truncation must provably never distort features silently** (S3 acceptance test). For many generated packet sequences (IPv4/IPv6, VLAN, TCP options, extension-header chains, fragments):
   - extract flows from the *full* packets and from copies truncated to 64, 96, 128, 192 and 256 bytes;
   - **every flow** must either have **identical** feature values to the full version, or be flagged `degraded: header_truncated` and routed to `invalid`;
   - any third outcome (silently different values) fails the test.
6. **pktmon must be verified.** S4 must confirm that `pktmon etl2pcap` writes the true wire length in each packet's "original length" field. If it doesn't, `ip_total_len` remains the authoritative source and the discrepancy is documented.

### Privacy trade-off
- With 128 bytes, a plain IPv4/TCP packet can carry up to 74 payload bytes into the temporary capture file.
- These bytes are **never parsed, stored in the database or logged**, and the temporary files are deleted after extraction.
- Lowering the limit would expose less payload but would truncate more headers. S4 measures the actual header sizes on your network, so the limit can be chosen on evidence.
