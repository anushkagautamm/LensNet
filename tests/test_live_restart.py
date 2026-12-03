"""Repeated live sessions through the real local HTTP API (127.0.0.1, ephemeral port).

The OS capture is replaced by a synthetic source that, like the real one, accepts packets only between
its own start() and stop(), and the test injects packets only *after* Start - so a session that is dead
on arrival cannot pass by draining pre-loaded packets. Nothing is captured from the network."""

import json
import queue
import threading
import time

import pytest

from backend.api import server as S
from backend.services import live as L
from backend.services.live import LiveSession
from backend.services.pcap_flows import ACK, FIN, SYN, TCP, Packet
from backend.services.replay import EventStore, ReplayEngine
from monitoring_agent.capture import ADMIN_HINT, CaptureError
from tests.test_live import clf, s69_features  # noqa: F401 (fixtures)
from tests.test_prototype import _req

SERVER = ("93.184.216.34", 443)


class SynthCapture:
    def __init__(self, start_error: Exception | None = None):
        self.q, self.n, self.started, self.stopped = queue.Queue(), 0, False, False
        self.start_error = start_error

    def start(self):
        if self.start_error:
            raise self.start_error
        self.started = True

    def stop(self):
        self.stopped = True

    def put(self, p):
        if self.started and not self.stopped:         # a stopped capture delivers nothing new
            self.n += 1
            self.q.put(p)

    def snapshot(self):
        return {"method": "synthetic", "packets": self.n, "error": None,
                "last_packet_us": time.time_ns() // 1000 if self.n else None}

    def get_packets(self, timeout):
        out = []
        try:
            out.append(self.q.get(timeout=timeout) if timeout else self.q.get_nowait())
            while True:
                out.append(self.q.get_nowait())
        except queue.Empty:
            pass
        return out


def connection(cap, client_port):
    """One short TCP connection (SYN, SYN-ACK, FIN-ACK) -> one flow, ended by FIN, 3 packets."""
    now = time.time_ns() // 1000
    c = ("10.0.0.2", client_port)
    for i, (a, b, f) in enumerate(((c, SERVER, SYN), (SERVER, c, SYN | ACK), (c, SERVER, FIN | ACK))):
        cap.put(Packet(now + i, a[0], b[0], a[1], b[1], TCP, 0, 20, f, 64240))


def wait_for(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        v = pred()
        if v:
            return v
        time.sleep(0.05)
    return pred()


def assemblers():
    return sum(t.name == "lensnet-flow-assembler" and t.is_alive() for t in threading.enumerate())


@pytest.fixture()
def api(clf, monkeypatch):  # noqa: F811
    caps: list[SynthCapture] = []
    start_errors: list = []

    def factory(*_):
        caps.append(SynthCapture(start_errors.pop(0) if start_errors else None))
        return caps[-1]
    monkeypatch.setattr(S, "make_capture", factory)
    app = S.App(clf, recorded=None)
    srv = S.build_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    before = assemblers()
    yield base, app, caps, start_errors
    app.stop()
    srv.shutdown()
    srv.server_close()
    assert wait_for(lambda: assemblers() <= before), "a flow-assembler thread leaked"


def start(base, **kw):
    return _req(base + "/api/live/start", {"method": "pktmon", "classify": False, **kw})


def stop(base):
    return _req(base + "/api/live/stop", {})


def status(base):
    return json.loads(_req(base + "/api/status")[1])


def events(base, sid):
    return json.loads(_req(base + f"/api/events?session={sid}&limit=500")[1])


def run_session(base, caps, port):
    """Start, send one connection after Start, wait until it is recorded; returns (session_id, events)."""
    code, body = start(base)
    assert code == 200, body
    st = status(base)
    sid = st["live"]["session_id"]
    assert st["live"]["state"] == "capturing" and not caps[-1].stopped
    connection(caps[-1], port)
    ev = wait_for(lambda: events(base, sid))
    return sid, ev


# ----------------------------------------------------------------------------------------------- tests --
def test_start_stop_start_second_session_receives_new_packets(api):
    base, app, caps, _ = api
    sid1, ev1 = run_session(base, caps, 46001)
    assert stop(base)[0] == 200 and caps[0].stopped
    sid2, ev2 = run_session(base, caps, 46002)                 # the regression: this session was dead
    live = status(base)["live"]
    assert sid2 != sid1 and live["state"] == "capturing" and live["health"] != "error"
    assert live["packets"] == 3 and caps[1].n == 3 and not caps[1].stopped
    assert [(e["sport"], e["end_reason"]) for e in ev2] == [(46002, "fin")]


def test_start_stop_start_stop_ends_cleanly(api):
    base, app, caps, _ = api
    for port in (46011, 46012):
        run_session(base, caps, port)
        code, body = stop(base)
        assert code == 200 and json.loads(body)["state"] == "stopped"
    st = status(base)
    assert st["live"]["state"] == "stopped" and st["live"]["health"] == "stopped" and st["replay"]["state"] == "stopped"
    assert all(c.stopped for c in caps) and len(caps) == 2
    assert not app.live.thread.is_alive()


def test_multiple_consecutive_sessions_are_independent(api):
    base, app, caps, _ = api
    sids = []
    for i in range(5):
        sid, ev = run_session(base, caps, 46100 + i)
        assert [e["sport"] for e in ev] == [46100 + i]          # only this session's flow
        live = status(base)["live"]
        assert live["flows_emitted"] == 1 and live["packets"] == 3 and live["flows_processed"] == 1
        sids.append(sid)
        assert stop(base)[0] == 200
    assert len(set(sids)) == 5 and len(caps) == 5 and all(c.stopped for c in caps)


def test_start_while_running_is_refused_and_changes_nothing(api):
    base, app, caps, _ = api
    assert start(base, classify=False)[0] == 200
    code, body = start(base, classify=True)
    assert code == 409 and b"already running" in body
    assert len(caps) == 1 and app.live_classify is False        # no second capture, setting untouched
    connection(caps[0], 46201)
    sid = status(base)["live"]["session_id"]
    assert wait_for(lambda: events(base, sid)) and status(base)["live"]["state"] == "capturing"


def test_stop_when_never_started_or_already_stopped(api):
    base, app, caps, _ = api
    code, body = stop(base)
    assert code == 200 and json.loads(body)["state"] == "idle" and status(base)["live"] is None
    run_session(base, caps, 46301)
    for _ in range(3):
        code, body = stop(base)
        assert code == 200 and json.loads(body)["state"] == "stopped"
    assert status(base)["live"]["state"] == "stopped" and len(caps) == 1


def test_rapid_start_stop_and_concurrent_starts(api):
    base, app, caps, _ = api
    for _ in range(10):                                         # no waiting between requests
        assert start(base)[0] == 200
        assert stop(base)[0] == 200
    assert len(caps) == 10 and all(c.stopped for c in caps)
    codes = []
    threads = [threading.Thread(target=lambda: codes.append(start(base)[0])) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert sorted(codes) == [200] + [409] * 5                    # exactly one session wins
    assert len(caps) == 11 and not caps[-1].stopped
    connection(caps[-1], 46401)
    sid = status(base)["live"]["session_id"]
    assert [e["sport"] for e in wait_for(lambda: events(base, sid))] == [46401]
    assert stop(base)[0] == 200


def test_failed_first_session_then_successful_second(api):
    base, app, caps, start_errors = api
    start_errors.append(CaptureError(ADMIN_HINT))
    code, body = start(base)
    assert code == 403 and ADMIN_HINT.encode() in body
    st = status(base)
    assert st["live"] is None and st["replay"]["state"] == "idle"   # failure left no session behind
    sid, ev = run_session(base, caps, 46501)
    assert [e["sport"] for e in ev] == [46501] and status(base)["live"]["state"] == "capturing"


def test_engine_start_failure_closes_the_new_session(api, monkeypatch):
    base, app, caps, _ = api
    before = assemblers()

    def boom(*a, **k):
        raise RuntimeError("engine busy")
    monkeypatch.setattr(app.engine, "start", boom)
    code, body = start(base)
    assert code == 409 and b"engine busy" in body
    assert caps[0].stopped and app.live is None                 # capture released, no phantom session
    assert wait_for(lambda: assemblers() <= before)            # assembler thread did not leak (gap V-2)


def test_previous_session_flows_alerts_and_counters_do_not_leak(api, clf, monkeypatch):  # noqa: F811
    base, app, caps, _ = api
    real = clf.classify_live

    def marking(X, meta, enabled):                               # test double: port 46666 -> attack verdict
        out = real(X, meta, enabled)
        for m, r in zip(meta, out):
            if m["sport"] == 46666:
                r.update(outcome="known_attack", predicted_class="PortScan", confidence=0.99)
        return out
    monkeypatch.setattr(clf, "classify_live", marking)
    sid1, _ = run_session(base, caps, 46666)
    assert len(json.loads(_req(base + f"/api/alerts?session={sid1}")[1])) == 1
    assert stop(base)[0] == 200
    sid2, ev2 = run_session(base, caps, 46667)
    live = status(base)["live"]
    assert [e["sport"] for e in ev2] == [46667] and {e["session_id"] for e in ev2} == {sid2}
    assert json.loads(_req(base + f"/api/alerts?session={sid2}")[1]) == []
    assert live["alerts"] == 0 and live["packets"] == 3 and live["flows_emitted"] == 1
    assert sum(live["outcomes"].values()) == 1 and "known_attack" not in live["outcomes"]
    assert len(json.loads(_req(base + f"/api/alerts?session={sid1}")[1])) == 1   # history of session 1 kept


def test_pending_overflow_is_counted_not_hidden(s69_features, monkeypatch):  # noqa: F811 (gap V-3a)
    monkeypatch.setattr(L, "MAX_PENDING", 50)
    cap = SynthCapture()
    store = EventStore()
    engine = ReplayEngine(lambda X: [], store)
    s = LiveSession(cap, s69_features, threading.Event(), session_id="ov")
    s.open()

    def slow(X, meta):
        time.sleep(0.5)
        r = [{"outcome": "monitored", "predicted_class": None, "confidence": None} for _ in meta]
        s.record(r, meta)
        return r
    engine.start("live:test", s.batches(), None, 0, None, None, classify_with_meta=slow)
    for i in range(400):
        connection(cap, 20000 + i)
    assert wait_for(lambda: s.stats()["flows_finalized"] == 400)
    s.request_stop()
    engine.join(15)
    st = s.stats()
    assert st["flows_dropped_backlog"] > 0
    assert st["flows_finalized"] == st["flows_processed"] + st["flows_dropped_backlog"] == 400
    assert len(store.recent(session="ov", limit=10**6)) == st["flows_processed"]
