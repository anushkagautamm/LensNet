"""Packet-to-result latency benchmark for the live pipeline, using SYNTHETIC packets only.

    .venv\\Scripts\\python.exe -m tools.latency_bench [--json out.json] [--deadline 150]

Nothing is captured: a test double stands in for the OS capture and injects hand-built packets with
real wall-clock timestamps. The real LiveSession, flow table, compatibility gate, S69 classifier and
ReplayEngine are used exactly as the server wires them (``App.start_live``).

Latency of a flow = wall-clock time at which its gate/S69 result was returned, minus the timestamp
of the flow's last packet. Dashboard polling (1 s) comes on top and is reported separately.
"""

from __future__ import annotations

import argparse
import json
import queue
import statistics
import threading
import time
from pathlib import Path

from backend.services.pcap_flows import ACK, FIN, PSH, RST, SYN, TCP, UDP, Packet

ME, WEB, DNS, LAN = "10.0.0.2", "93.184.216.34", "10.0.0.1", "10.0.0.9"


class InjectCapture:
    """Capture interface backed by a queue the benchmark fills in real time."""

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.n = 0
        self.last = None
        self.stopped = False

    def start(self):
        pass

    def stop(self):
        self.stopped = True

    def inject(self, p: Packet):
        self.n += 1
        self.last = p.ts_us
        self.q.put(p)

    def snapshot(self):
        return {"method": "bench", "packets": self.n, "error": None, "last_packet_us": self.last}

    def get_packets(self, timeout):
        out = []
        try:
            out.append(self.q.get(timeout=timeout))
            while True:
                out.append(self.q.get_nowait())
        except queue.Empty:
            pass
        return out


def now_us() -> int:
    return time.time_ns() // 1000


def scenarios():
    """(name, client port, [(delay_s, src, sport, dst, dport, proto, payload, flags)])."""
    def tcp_normal(cp):
        c, s = (ME, cp), (WEB, 443)
        return [(0, *c, *s, TCP, 0, SYN), (0.02, *s, *c, TCP, 0, SYN | ACK), (0.02, *c, *s, TCP, 0, ACK),
                (0.01, *c, *s, TCP, 300, PSH | ACK), (0.05, *s, *c, TCP, 1200, PSH | ACK),
                (0.02, *c, *s, TCP, 0, FIN | ACK), (0.02, *s, *c, TCP, 0, FIN | ACK), (0.01, *c, *s, TCP, 0, ACK)]

    def tcp_refused(cp):          # what a port-scan probe looks like from the target's answer
        c, s = (ME, cp), (LAN, 22)
        return [(0, *c, *s, TCP, 0, SYN), (0.001, *s, *c, TCP, 0, RST | ACK)]

    def tcp_reset(cp):
        c, s = (ME, cp), (WEB, 443)
        return [(0, *c, *s, TCP, 0, SYN), (0.02, *s, *c, TCP, 0, SYN | ACK), (0.02, *c, *s, TCP, 0, ACK),
                (0.01, *c, *s, TCP, 200, PSH | ACK), (0.05, *s, *c, TCP, 0, RST)]

    def udp_dns(cp):
        c, s = (ME, cp), (DNS, 53)
        return [(0, *c, *s, UDP, 40, 0), (0.015, *s, *c, UDP, 90, 0)]

    def udp_burst(cp):            # QUIC-like: 20 packets over ~2 s, then silence
        c, s = (ME, cp), (WEB, 443)
        return [(0 if i == 0 else 0.1, *(c + s if i % 2 == 0 else s + c), UDP, 1200, 0) for i in range(20)]

    def syn_only(cp):
        return [(0, ME, cp, WEB, 8443, TCP, 0, SYN)]

    return [("tcp_fin_close", 40001, tcp_normal(40001)), ("tcp_refused_rst", 40002, tcp_refused(40002)),
            ("tcp_rst_abort", 40003, tcp_reset(40003)), ("udp_dns", 40004, udp_dns(40004)),
            ("udp_burst_then_idle", 40005, udp_burst(40005)), ("tcp_syn_no_reply", 40006, syn_only(40006))]


def run(deadline_s: float = 150.0) -> dict:
    from backend.services.classifier import S69Classifier
    from backend.services.live import LiveSession
    from backend.services.replay import EventStore, ReplayEngine

    clf = S69Classifier()
    clf.load_benign_reference()            # training ranges -> the gate can pass flows on to S69
    store = EventStore()
    engine = ReplayEngine(clf.classify, store)
    cap = InjectCapture()
    session = LiveSession(cap, clf.input_features, engine.stop_event, session_id="bench")
    session.open()
    results: dict[int, list] = {}          # client port -> [(flow packets, end_reason, outcome, latency_s)]
    infer_s: list[float] = []
    lock = threading.Lock()

    def classify(X, meta):
        t0 = time.perf_counter()
        out = clf.classify_live(X, meta, True)
        infer_s.append(time.perf_counter() - t0)
        t = now_us()
        with lock:
            for m, r in zip(meta, out):
                port = m["sport"] if m["sport"] >= 40000 else m["dport"]
                results.setdefault(port, []).append(
                    {"packets": m["packets"], "end_reason": m.get("end_reason"), "outcome": r["outcome"],
                     "latency_s": round((t - m["flow_end_us"]) / 1e6, 3)})
        try:
            session.record(out, meta)          # current API: also records per-stage latency
        except TypeError:
            session.record(out)                # pre-Step-3 API (used for the "before" measurement)
        return out

    engine.start("live:bench", session.batches(), None, 0, None, None, classify_with_meta=classify)
    sc = scenarios()
    last_pkt: dict[int, int] = {}
    for name, port, pkts in sc:
        for delay, src, sp, dst, dp, proto, pl, fl in pkts:
            time.sleep(delay)
            p = Packet(now_us(), src, dst, sp, dp, proto, pl, 20 if proto == TCP else 8, fl, 64240 if proto == TCP else -1)
            cap.inject(p)
            last_pkt[port] = p.ts_us
    t_inject_end = time.time()
    while time.time() - t_inject_end < deadline_s:
        with lock:
            # every scenario has a result for the flow that holds its last packet
            done = all(any(r["packets"] and port in results for r in results.get(port, [])) for _, port, _ in sc)
        if done and time.time() - t_inject_end > 3:
            break
        time.sleep(0.25)
    engine.stop()
    engine.join(10)
    out = {"deadline_s": deadline_s, "scenarios": {}}
    for name, port, pkts in sc:
        rs = results.get(port, [])
        out["scenarios"][name] = {
            "packets_sent": len(pkts), "flow_records": len(rs),
            "records": rs,
            "max_latency_s": max((r["latency_s"] for r in rs), default=None),
            "classified_within_deadline": bool(rs)}
    out["inference_batch_ms_median"] = round(1000 * statistics.median(infer_s), 2) if infer_s else None
    out["dashboard_poll_interval_s"] = 1.0
    st = session.stats()
    out["session"] = {k: st.get(k) for k in ("flows_emitted", "flows_processed", "classified", "outcomes",
                                              "latency", "late_packets_after_early_end", "post_close_tails")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    ap.add_argument("--deadline", type=float, default=150.0)
    a = ap.parse_args()
    res = run(a.deadline)
    for name, s in res["scenarios"].items():
        recs = ", ".join(f"{r['packets']}pkt/{r['end_reason'] or '-'}/{r['outcome']}@{r['latency_s']}s" for r in s["records"])
        print(f"{name:22s} records={s['flow_records']}  max_latency={s['max_latency_s']}s  [{recs}]")
    print("inference batch median ms:", res["inference_batch_ms_median"], "| session:", res["session"])
    if a.json:
        a.json.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
