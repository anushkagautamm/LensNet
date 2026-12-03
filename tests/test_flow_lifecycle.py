"""Step 3: flow lifecycle, finalization, duplicates, volume and latency. Hand-built packets only;
nothing is captured. The 77 feature definitions are not under test here (see test_prototype/test_live);
these tests check *when* and *how often* a flow is finalized, and that nothing is silently lost."""

import queue
import threading
import time

import numpy as np
import pytest

from backend.services import live as L
from backend.services.live import LiveSession
from backend.services.pcap_flows import (ACK, FIN, FLOW_TIMEOUT_US, PSH, RST, SYN, TCP, UDP, FlowTable,
                                         Packet, flow_vector)
from backend.services.replay import EventStore, ReplayEngine
from backend.services.sources import Batch

C, S = ("10.0.0.2", 40000), ("93.184.216.34", 443)


def tcp(t, a, b, flags, payload=0):
    return Packet(t, a[0], b[0], a[1], b[1], TCP, payload, 20, flags, 64240)


def udp(t, a, b, payload=40):
    return Packet(t, a[0], b[0], a[1], b[1], UDP, payload, 8)


def feed(table, pkts):
    done = []
    for p in pkts:
        done += table.add(p)
    return done


def live_table():
    return FlowTable(rst_grace_us=L.RST_GRACE_US, udp_idle_us=L.UDP_IDLE_US, tcp_idle_us=L.TCP_IDLE_US)


@pytest.fixture(scope="module")
def names():
    from ml.inference.predictor import load_active_predictor
    return list(load_active_predictor().preprocessor.input_features)


# ------------------------------------------------------------ termination --
def test_tcp_fin_ends_flow_once_and_tail_packets_are_marked():
    t = live_table()
    done = feed(t, [tcp(0, C, S, SYN), tcp(1000, S, C, SYN | ACK), tcp(2000, C, S, ACK),
                    tcp(3000, C, S, PSH | ACK, 300), tcp(9000, S, C, PSH | ACK, 1200),
                    tcp(10000, C, S, FIN | ACK), tcp(11000, S, C, FIN | ACK), tcp(12000, C, S, ACK)])
    assert [len(f.times) for f in done] == [6, 1] and [f.end_reason for f in done] == ["fin", "fin"]
    assert done[1].tail_of == done[0].uid and done[1].lifecycle()["post_close_tail"]
    last = t.active[next(iter(t.active))]
    assert last.tail_of == done[1].uid and t.post_close_tails == 2
    assert t.sweep(12000 + L.RST_GRACE_US) == []            # the trailing ACK lingers only briefly ...
    gone = t.sweep(12000 + L.RST_GRACE_US + 1)               # ... not for CICFlowMeter's 120 s
    assert [f.end_reason for f in gone] == ["post_close_idle"] and not t.active


def test_new_connection_on_reused_ports_is_not_a_tail():
    t = live_table()
    feed(t, [tcp(0, C, S, SYN), tcp(1000, S, C, FIN | ACK)])
    feed(t, [tcp(2000, C, S, SYN)])                      # fresh SYN: a new connection, not a fragment
    assert next(iter(t.active.values())).tail_of is None


def test_rst_ends_flow_after_grace_and_keeps_trailing_packets():
    t = live_table()
    feed(t, [tcp(0, C, S, SYN), tcp(500, S, C, RST | ACK)])
    assert t.sweep(500 + L.RST_GRACE_US) == []           # inside the grace: still open
    feed(t, [tcp(600_000, S, C, RST | ACK)])             # retransmitted RST joins the same flow
    done = t.sweep(600_000 + L.RST_GRACE_US + 1)
    assert len(done) == 1 and done[0].end_reason == "rst" and len(done[0].times) == 3


def test_udp_flow_ends_after_idle_limit_and_tcp_keeps_cic_rule():
    t = live_table()
    feed(t, [udp(0, C, ("10.0.0.1", 53)), udp(15_000, ("10.0.0.1", 53), C, 90),
             tcp(0, ("10.0.0.2", 40001), S, SYN), tcp(1000, S, ("10.0.0.2", 40001), SYN | ACK)])
    assert t.sweep(15_000 + L.UDP_IDLE_US) == []
    done = t.sweep(15_000 + L.UDP_IDLE_US + 1)
    assert [(f.proto, f.end_reason) for f in done] == [(UDP, "idle")] and len(t.active) == 1   # TCP still open


def test_max_duration_splits_long_flow():
    t = live_table()
    pkts = [udp(i * 5_000_000, C, S) for i in range(30)]     # one packet every 5 s for 145 s
    done = feed(t, pkts)
    assert [f.end_reason for f in done] == ["max_duration"]
    assert done[0].times[-1] - done[0].start_us <= FLOW_TIMEOUT_US


def test_early_end_conflicts_are_counted_not_hidden():
    t = live_table()
    feed(t, [udp(0, C, S), udp(1000, S, C)])
    t.sweep(1000 + L.UDP_IDLE_US + 1)                      # ended early (idle)
    feed(t, [udp(30_000_000, C, S)])                       # CICFlowMeter would still have been in this flow
    assert t.early_end_conflicts == 1 and next(iter(t.active.values())).continuation_of == 1
    feed(t, [udp(200_000_000, C, ("8.8.8.8", 53))])        # unrelated 5-tuple: no conflict
    assert t.early_end_conflicts == 1


def test_early_end_keeps_cicflowmeter_features_when_no_more_packets(names):
    """Ending a silent flow early must not change a single feature value (parity guarantee)."""
    pkts = [tcp(0, C, S, SYN), tcp(500, S, C, RST | ACK)]
    early = live_table()
    feed(early, pkts)
    a = early.sweep(500 + L.RST_GRACE_US + 1)
    cic = FlowTable()                                       # offline rules: ends only at 120 s
    feed(cic, pkts)
    b = cic.sweep(FLOW_TIMEOUT_US + 1)
    assert flow_vector(a[0], names) == flow_vector(b[0], names)


def test_default_table_is_unchanged_offline():
    t = FlowTable()
    feed(t, [tcp(0, C, S, SYN), tcp(500, S, C, RST | ACK), udp(0, ("10.0.0.3", 1), S)])
    assert t.sweep(60_000_000) == []                        # no early rule unless configured


# ------------------------------------------------- single packet, duplicates --
def test_single_packet_flows_are_finalized_never_discarded():
    t = live_table()
    feed(t, [tcp(0, C, S, SYN), udp(0, ("10.0.0.2", 5000), ("10.0.0.1", 53))])
    done = t.flush("capture_stopped")
    assert len(done) == 2 and all(f.lifecycle()["insufficient_data"] for f in done)
    assert {f.end_reason for f in done} == {"capture_stopped"}


def test_every_flow_is_finalized_exactly_once():
    rng = np.random.default_rng(0)
    t = live_table()
    seen, now = [], 0
    for i in range(20_000):
        now += int(rng.integers(0, 3000))
        a = ("10.0.0.2", 30000 + int(rng.integers(0, 400)))
        b = ("93.184.216.34", int(rng.choice([443, 80, 53])))
        fl = int(rng.choice([0, SYN, ACK, PSH | ACK, FIN | ACK, RST]))
        p = tcp(now, a, b, fl, int(rng.integers(0, 500))) if b[1] != 53 else udp(now, a, b)
        seen += t.add(p)
        if i % 500 == 0:
            seen += t.sweep(now)
    seen += t.flush("capture_stopped")
    uids = [f.uid for f in seen]
    assert len(uids) == len(set(uids)) == t.next_uid == t.finalized
    assert sum(len(f.times) for f in seen) == 20_000        # every packet in exactly one flow
    assert not t.active and not t.last_seen


def test_closed_flow_memory_is_bounded():
    t = live_table()
    for i in range(5000):
        feed(t, [udp(i * 1000, ("10.0.0.2", 10000 + i), S)])
    t.sweep(5000 * 1000 + L.UDP_IDLE_US + 1)
    assert len(t.closed) == 5000
    t.sweep(5000 * 1000 + FLOW_TIMEOUT_US + 10_000_000)
    assert t.closed == {}


def test_store_never_records_or_alerts_a_flow_twice():
    st = EventStore()
    meta = [{"flow_id": 1, "session_id": "s"}, {"flow_id": 2, "session_id": "s"}]
    res = [{"outcome": "known_attack", "predicted_class": "DoS", "confidence": 0.9},
           {"outcome": "benign", "predicted_class": "Benign", "confidence": 0.9}]
    st.add(Batch(np.zeros((2, 2)), meta), res, "live")
    st.add(Batch(np.zeros((2, 2)), meta), res, "live")      # same flows again
    assert st.flows_count == 2 and st.alerts_count == 1 and st.duplicates_skipped == 2
    st.add(Batch(np.zeros((1, 2)), [{"flow_id": 1, "session_id": "t"}]), res[:1], "live")   # other session
    assert st.flows_count == 3


# ----------------------------------------------- live session: volume, delay --
class QueueCapture:
    def __init__(self):
        self.q, self.n, self.stopped = queue.Queue(), 0, False

    def start(self):
        pass

    def stop(self):
        self.stopped = True

    def put(self, p):
        self.n += 1
        self.q.put(p)

    def snapshot(self):
        return {"method": "test", "packets": self.n, "error": None, "last_packet_us": None}

    def get_packets(self, timeout):
        out = []
        try:
            out.append(self.q.get(timeout=timeout) if timeout else self.q.get_nowait())
            while True:
                out.append(self.q.get_nowait())
        except queue.Empty:
            pass
        return out


def _run_engine(session, classify_delay=0.0):
    store = EventStore()
    engine = ReplayEngine(lambda X: [], store)
    calls = []

    def classify(X, meta):
        time.sleep(classify_delay)
        res = [{"outcome": "monitored", "predicted_class": None, "confidence": None} for _ in meta]
        session.record(res, meta)
        calls.append(time.monotonic())
        return res
    session.stop_event = engine.stop_event
    session.open()
    engine.start("live:test", session.batches(), None, 0, None, None, classify_with_meta=classify)
    return engine, store, calls


def test_high_volume_session_loses_and_duplicates_nothing(names):
    cap = QueueCapture()
    s = LiveSession(cap, names, threading.Event(), session_id="vol")
    engine, store, _ = _run_engine(s)
    now = time.time_ns() // 1000
    n_pkts = 0
    for i in range(3000):                                   # 3000 short TCP connections, 4 packets each
        c = ("10.0.0.2", 20000 + i)
        for p in (tcp(now, c, S, SYN), tcp(now + 1, S, c, SYN | ACK), tcp(now + 2, c, S, PSH | ACK, 100),
                  tcp(now + 3, c, S, FIN | ACK)):
            cap.put(p)
            n_pkts += 1
    for _ in range(100):
        if s.stats()["flows_processed"] >= 3000:
            break
        time.sleep(0.05)
    engine.stop()
    engine.join(10)
    st = s.stats()
    ids = [e["flow_id"] for e in store.recent(session="vol", limit=10**6)]
    assert st["flows_processed"] == st["flows_emitted"] == st["flows_finalized"] == 3000
    assert len(ids) == len(set(ids)) == 3000 and store.duplicates_skipped == 0
    assert st["flows_dropped_backlog"] == 0 and st["dropped_new_flows"] == 0 and st["active_flows"] == 0
    assert sum(e["packets"] for e in store.recent(session="vol", limit=10**6)) == n_pkts


def test_slow_classifier_does_not_stall_packet_handling(names):
    cap = QueueCapture()
    s = LiveSession(cap, names, threading.Event(), session_id="slow")
    engine, store, calls = _run_engine(s, classify_delay=1.0)
    now = time.time_ns() // 1000
    cap.put(tcp(now, C, S, SYN))
    cap.put(tcp(now + 1, C, S, FIN | ACK))                  # finished -> classifier busy for 1 s
    time.sleep(0.3)
    c2 = ("10.0.0.2", 40002)
    cap.put(tcp(time.time_ns() // 1000, c2, S, SYN))        # arrives while the classifier is busy
    time.sleep(0.3)
    act = s.active_flows()
    assert any(a["sport"] == 40002 and a["state"] == "open" for a in act)   # assembled without waiting
    assert cap.q.empty()
    engine.stop()
    engine.join(10)
    assert {e["sport"] for e in store.recent(session="slow")} == {40000, 40002}   # nothing lost at Stop
    assert s.stats()["latency"]["gate_and_classifier"]["max_s"] >= 0.9           # the delay is measured


def test_finished_flows_reach_the_classifier_promptly(names):
    cap = QueueCapture()
    s = LiveSession(cap, names, threading.Event(), session_id="fast")
    engine, store, _ = _run_engine(s)
    now = time.time_ns() // 1000
    for p in (tcp(now, C, S, SYN), tcp(now + 500, S, C, SYN | ACK), tcp(now + 900, C, S, FIN | ACK)):
        cap.put(p)
    for _ in range(40):
        if store.recent(session="fast"):
            break
        time.sleep(0.025)
    ev = store.recent(session="fast")
    engine.stop()
    engine.join(10)
    assert ev and ev[0]["end_reason"] == "fin" and ev[0]["latency_s"] < 0.5
    lat = s.stats()["latency"]
    assert lat["last_packet_to_result"]["samples"] >= 1 and lat["dashboard_refresh_s"] == 1.0


def test_capture_error_is_reported_and_flows_are_still_handed_over(names):
    class Failing(QueueCapture):
        def snapshot(self):
            return {**super().snapshot(), "error": "capture stopped: adapter removed" if self.n >= 1 else None}
    cap = Failing()
    s = LiveSession(cap, names, threading.Event(), session_id="err")
    engine, store, _ = _run_engine(s)
    cap.put(tcp(time.time_ns() // 1000, C, S, SYN))
    engine.join(10)
    assert engine.status()["state"] == "error" and "adapter removed" in engine.status()["error"]
    assert s.stats()["health"] == "error"
    assert [e["end_reason"] for e in store.recent(session="err")] == ["capture_stopped"]
