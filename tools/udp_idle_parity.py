"""UDP idle-timeout parity study: live idle rule vs CICFlowMeter's 120 s rule. Read-only analysis.

    .venv\\Scripts\\python.exe -m tools.udp_idle_parity [--json data\\metadata\\udp_idle_parity.json]

Part 1 - synthetic UDP packet sequences (no capture). Each sequence is assembled twice with the
project's own FlowTable / Flow.features (nothing is re-implemented):
  * CIC rule: no early rule; the flow ends 120 s after its first packet (or when the sequence ends);
  * live rule: UDP flows end after T s of silence (T = 10, 30, 60), swept every 0.25 s as in live.py.
For every split it reports which of S69's 69 model inputs differ from the CIC flow, and the S69 gate /
classification outcome of the CIC flow and of each segment (the real active model, unchanged).

Part 2 - training-data evidence: in S69's training partition, how many UDP flows contain a gap longer
than T (such a flow would have been split by the live rule). UDP is identified as
``Init_Win_bytes_forward == -1`` (no TCP window on the first packet's side; every TCP flow has one).

Nothing here changes a timeout, a feature calculation or the model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from backend.services.pcap_flows import FLOW_TIMEOUT_US, UDP, FlowTable, Packet, flow_vector

C, S = ("10.0.0.2", 51000), ("93.184.216.34", 443)
SWEEP_US = 250_000
THRESHOLDS_S = (10, 30, 60)


def pkt(t_s: float, fwd: bool = True, payload: int = 100, c=C, s=S) -> Packet:
    a, b = (c, s) if fwd else (s, c)
    return Packet(int(t_s * 1e6), a[0], b[0], a[1], b[1], UDP, payload, 8)


def scenarios() -> dict[str, list[Packet]]:
    def burst(t0, n, gap=0.05, fwd_first=True, size=1200):
        return [pkt(t0 + i * gap, fwd=(i % 2 == 0) == fwd_first, payload=size) for i in range(n)]
    sc = {
        "dns_query_answer": [pkt(0, True, 40), pkt(0.015, False, 90)],
        "ntp_request_reply": [pkt(0, True, 48), pkt(0.03, False, 48)],
        "quic_burst_no_gap": burst(0, 40),
        # the resumed burst uses smaller packets (as when a page load is followed by light activity), so a
        # split can also change the packet-length statistics; equal sizes would hide that
        "quic_gap_9s_client_resumes": burst(0, 20) + burst(9 + 0.95, 20, size=300),
        "quic_gap_15s_client_resumes": burst(0, 20) + burst(15 + 0.95, 20, size=300),
        "quic_gap_15s_server_speaks_first": burst(0, 20) + burst(15 + 0.95, 20, fwd_first=False, size=300),
        "quic_gap_45s_client_resumes": burst(0, 20) + burst(45 + 0.95, 20, size=300),
        "keepalive_every_15s_110s": [p for k in range(8) for p in (pkt(k * 15, True, 30), pkt(k * 15 + 0.02, False, 30))],
        "keepalive_every_25s_110s": [p for k in range(5) for p in (pkt(k * 25, True, 30), pkt(k * 25 + 0.02, False, 30))],
        "one_way_announce_every_20s": [pkt(k * 20, True, 200) for k in range(6)],          # e.g. SSDP / mDNS
        "voice_stream_20ms_60s": [pkt(i * 0.02, i % 2 == 0, 160) for i in range(3000)],
    }
    return sc


def assemble(packets: list[Packet], idle_s: float | None) -> list:
    t = FlowTable(udp_idle_us=None if idle_s is None else int(idle_s * 1e6))
    out, now = [], packets[0].ts_us
    for p in packets:
        while idle_s is not None and now + SWEEP_US < p.ts_us:      # live sweeps between packets
            now += SWEEP_US
            out += t.sweep(now)
        out += t.add(p)
        now = max(now, p.ts_us)
    end = packets[0].ts_us + FLOW_TIMEOUT_US + 1
    while now < end:
        now += SWEEP_US
        out += t.sweep(now)
    return out + t.flush()


def run(json_path: Path | None) -> dict:
    from backend.services.classifier import S69Classifier
    from ml.data_access import load_partition

    clf = S69Classifier()
    clf.load_benign_reference()                       # training ranges for the gate
    names77 = clf.input_features
    model69 = clf.model_features
    j69 = [names77.index(n) for n in model69]

    def outcome(fl):
        r = clf.classify_live(np.asarray([flow_vector(fl, names77)]),
                              [{"packets": len(fl.times), "ip_version": 4, "proto": "UDP"}], True)[0]
        return r["outcome"] + (f":{r['predicted_class']}" if r.get("predicted_class") else "")

    report = {"thresholds_s": THRESHOLDS_S, "scenarios": {}, "features_changed_any": {}}
    changed_any: dict[str, int] = {}
    for name, pk in scenarios().items():
        cic = assemble(pk, None)
        assert len(cic) == 1, name
        ref = np.asarray(flow_vector(cic[0], names77))
        row = {"packets": len(pk), "span_s": round((pk[-1].ts_us - pk[0].ts_us) / 1e6, 2),
               "cic": {"flows": 1, "outcome": outcome(cic[0])}}
        for T in THRESHOLDS_S:
            segs = assemble(pk, T)
            seg_info = []
            for fl in segs:
                v = np.asarray(flow_vector(fl, names77))
                diff = [model69[k] for k, j in enumerate(j69)
                        if not (v[j] == ref[j] or (np.isnan(v[j]) and np.isnan(ref[j])))]
                for d in diff:
                    changed_any[d] = changed_any.get(d, 0) + 1
                seg_info.append({"packets": len(fl.times), "end_reason": fl.end_reason,
                                 "direction_flipped": fl.src != cic[0].src,
                                 "outcome": outcome(fl), "model_inputs_changed": len(diff)})
            row[f"idle_{T}s"] = {"flows": len(segs), "segments": seg_info,
                                 "identical_to_cic": len(segs) == 1 and seg_info[0]["model_inputs_changed"] == 0}
        report["scenarios"][name] = row
    report["features_changed_any"] = dict(sorted(changed_any.items(), key=lambda kv: -kv[1]))
    report["model_inputs_never_changed"] = [n for n in model69 if n not in changed_any]

    # ------------------------------------------------------------ training evidence
    X, y = load_partition("train")
    F = {n: np.asarray(X[:, i], dtype=np.float64) for i, n in enumerate(names77)}
    udp = F["Init_Win_bytes_forward"] == -1
    iat = F["Flow IAT Max"]
    n_udp = int(udp.sum())
    cls, cnt = np.unique(np.asarray(y)[udp], return_counts=True)
    ev = {"train_rows": int(len(X)), "udp_rows_proxy": n_udp,
          "udp_share": round(n_udp / len(X), 4),
          "udp_rows_by_class": {clf.classes[int(c)]: int(n) for c, n in zip(cls, cnt)},
          "udp_with_gap_over": {}}
    for T in THRESHOLDS_S:
        m = udp & (iat > T * 1e6)
        ports, counts = np.unique(F["Destination Port"][m], return_counts=True)
        top = sorted(zip(counts.tolist(), ports.astype(int).tolist()), reverse=True)[:6]
        ev["udp_with_gap_over"][f"{T}s"] = {"rows": int(m.sum()), "share_of_udp": round(float(m.sum()) / max(n_udp, 1), 4),
                                            "top_destination_ports": [{"port": p, "rows": c} for c, p in top]}
    single = udp & ((F["Total Fwd Packets"] + F["Total Backward Packets"]) <= 2)
    ev["udp_with_at_most_2_packets_share"] = round(float(single.sum()) / max(n_udp, 1), 4)
    report["training_evidence"] = ev
    if json_path:
        json_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    r = run(a.json)
    for name, row in r["scenarios"].items():
        parts = [f"CIC 1 flow {row['cic']['outcome']}"]
        for T in THRESHOLDS_S:
            x = row[f"idle_{T}s"]
            parts.append(f"{T}s: {x['flows']} flow(s) " + ("identical" if x["identical_to_cic"] else
                         "[" + ", ".join(f"{s['packets']}p/{s['model_inputs_changed']}chg/{s['outcome']}"
                                         + ("/flip" if s["direction_flipped"] else "") for s in x["segments"]) + "]"))
        print(f"{name:34s} " + " | ".join(parts))
    print("model inputs that changed in at least one split:", len(r["features_changed_any"]))
    print("never changed:", r["model_inputs_never_changed"])
    print("training evidence:", json.dumps(r["training_evidence"]))


if __name__ == "__main__":
    main()
