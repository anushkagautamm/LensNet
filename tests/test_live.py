"""Live monitoring path: streaming flow table, live session, compatibility gate, capture errors, API.

Packets here are hand-built test fixtures that exercise the code path; they are never shown in the
application. Real capture needs Administrator rights and is checked manually (see docs/USER_GUIDE.md)."""

import json
import threading
import time

import numpy as np
import pytest

from backend.services.pcap_flows import FlowTable, Packet, decode, iter_flows, flow_vector
from backend.services.live import AddressMasker, LiveSession
from monitoring_agent.capture import ADMIN_HINT, CaptureError, RawSocketCapture, is_admin, local_ipv4_addresses
from tests.test_prototype import PKTS, _frame, _pcap_bytes, _req

NOW = time.time_ns() // 1000


def _packets(base_us=0):
    return [decode(base_us + t, 1, _frame(s, d, p, sp, dp, b"x" * n, fl, w)) for t, s, d, p, sp, dp, n, fl, w in PKTS]


def test_flow_table_matches_file_extraction_and_sweeps_idle_flows(tmp_path):
    f = tmp_path / "x.pcap"
    f.write_bytes(_pcap_bytes())
    order = [k for k in next(iter_flows(f)).features()]
    from_file = [flow_vector(fl, order) for fl in iter_flows(f)]
    t = FlowTable()
    done = []
    for p in _packets():
        done += t.add(p)
    assert len(done) == 1 and len(t.active) == 1            # TCP ended by FIN; UDP still open
    assert t.sweep(2_000_500 + 5_000_000, 10_000_000) == []  # not idle long enough
    done += t.sweep(2_000_500 + 10_000_001, 10_000_000)
    assert [flow_vector(fl, order) for fl in done] == from_file and not t.active


def test_flow_table_bounds_memory():
    t = FlowTable(max_flows=1)
    for i in range(3):
        t.add(Packet(i, "10.0.0.1", "10.0.0.2", 1000 + i, 53, 17, 10, 8))
    assert len(t.active) == 1 and t.dropped_new_flows == 2


def test_address_masker_hides_private_addresses_only():
    m = AddressMasker()
    assert m("10.0.0.1").startswith("lan-") and m("10.0.0.1") == m("10.0.0.1") != m("10.0.0.2")
    assert m("192.168.1.5").startswith("lan-") and m("8.8.8.8") == "8.8.8.8"


class FixtureCapture:
    """Test double with the capture interface; feeds hand-built packets once."""

    def __init__(self, packets):
        self.packets = list(packets)
        self.stopped = False
        self.started = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def snapshot(self):
        return {"method": "fixture", "packets": 8, "error": None}

    def get_packets(self, timeout):
        out, self.packets = self.packets, []
        if not out:
            time.sleep(timeout)
        return out


def test_live_session_emits_masked_flows_and_closes_capture(s69_features):
    stop = threading.Event()
    cap = FixtureCapture(_packets(NOW - 200_000_000))      # 200 s old -> UDP flow past the 120 s flow timeout
    s = LiveSession(cap, s69_features, stop)
    s.open()
    got = []
    for b in s.batches():
        got.append(b)
        if sum(len(x.X) for x in got) >= 2:
            stop.set()
    X = np.vstack([b.X for b in got])
    meta = [m for b in got for m in b.meta]
    assert X.shape == (2, 77) and cap.stopped and s.stats()["flows_emitted"] == 2
    assert all(m["src"].startswith("lan-") and m["provenance"] == "live" and m["ip_version"] == 4 for m in meta)
    assert {m["proto"] for m in meta} == {"TCP", "UDP"}


@pytest.fixture(scope="module")
def s69_features():
    from ml.inference.predictor import load_active_predictor
    return list(load_active_predictor().preprocessor.input_features)


@pytest.fixture(scope="module")
def clf():
    from backend.services.classifier import S69Classifier
    return S69Classifier()


def test_compatibility_gate_and_classification_switch(clf):
    from ml.data_access import load_partition
    X, _ = load_partition("val_select")
    rows = np.asarray(X[:3], dtype=np.float64)
    meta = [{"ip_version": 4, "proto": "TCP", "packets": 5}, {"ip_version": 6, "proto": "TCP", "packets": 5},
            {"ip_version": 4, "proto": "UDP", "packets": 3}]
    clf.train_min = clf.train_max = None
    assert all(r["outcome"] == "incompatible" for r in clf.classify_live(rows, meta, True))   # ranges not loaded
    clf.train_min = rows.min(axis=0) - 1
    clf.train_max = rows.max(axis=0) + 1
    off = clf.classify_live(rows, meta, False)
    assert [r["outcome"] for r in off] == ["monitored", "incompatible", "monitored"]
    assert "IPv6" in off[1]["reason"] and off[0]["predicted_class"] is None
    on = clf.classify_live(rows, meta, True)
    assert on[0]["outcome"] in ("benign", "known_attack") and "S69" in on[0]["pipeline"] and on[1]["outcome"] == "incompatible"
    assert on[0]["probabilities"] == clf.classify(rows[:1])[0]["probabilities"]
    far = rows.copy()
    far[0, 1] = clf.train_max[1] + 10
    r = clf.classify_live(far, meta, True)[0]
    assert r["outcome"] == "unknown" and "Flow Duration" in r["reason"] and r["predicted_class"] is None
    single = clf.classify_live(rows[:1], [{"ip_version": 4, "proto": "UDP", "packets": 1}], True)[0]
    assert single["outcome"] == "incomplete" and single["predicted_class"] is None   # never forced into Benign
    clf.train_min = clf.train_max = None


@pytest.mark.skipif(is_admin(), reason="checks the non-administrator error path")
def test_raw_socket_capture_without_admin_reports_clear_error():
    addrs = local_ipv4_addresses()
    if not addrs:
        pytest.skip("no IPv4 interface")
    with pytest.raises(CaptureError, match="Administrator"):
        RawSocketCapture(addrs[0]).start()
    with pytest.raises(CaptureError, match="unknown local interface"):
        RawSocketCapture("203.0.113.9").start()


@pytest.fixture()
def live_server(clf, monkeypatch):
    from backend.api import server as S
    app = S.App(clf, recorded=None)
    srv = S.build_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", app, S, monkeypatch
    app.engine.stop()
    srv.shutdown()


def test_live_api_options_errors_and_flow(live_server):
    base, app, S, monkeypatch = live_server
    opts = json.loads(_req(base + "/api/live/options")[1])
    assert {m["id"] for m in opts["methods"]} == {"rawsocket", "pktmon"} and opts["classify"] is True
    assert all(".x.x" in i["label"] for i in opts["interfaces"])
    assert _req(base + "/api/live/start", {"method": "nope"})[0] == 400
    if not is_admin() and opts["interfaces"]:
        code, body = _req(base + "/api/live/start", {"method": "rawsocket", "interface_id": 0})
        assert code == 403 and ADMIN_HINT.encode() in body
    # full live path with the fixture capture standing in for the OS capture
    monkeypatch.setattr(S, "make_capture", lambda *a: FixtureCapture(_packets(NOW - 200_000_000)))
    code, _ = _req(base + "/api/live/start", {"method": "rawsocket", "interface_id": 0, "classify": False})
    assert code == 200
    for _ in range(50):
        st = json.loads(_req(base + "/api/status")[1])
        if st["flows_total"] >= 2:
            break
        time.sleep(0.1)
    assert st["live"]["state"] == "capturing" and st["flows_total"] == 2
    assert st["live"]["health"] == "receiving" and st["server_id"] == app.server_id
    assert set(st["outcomes"]) <= {"monitored", "incompatible"} and st["alerts_total"] == 0
    assert json.loads(_req(base + "/api/live/flows")[1])["active"] == []   # both fixture flows completed
    ev = json.loads(_req(base + "/api/events")[1])[0]
    assert json.loads(_req(base + f"/api/events/{ev['id']}")[1])["explanation"]["available"] is False
    app.allow_live_classify = False                                              # --no-live-classify
    code, body = _req(base + "/api/live/classify", {"enabled": True})
    assert code == 403 and b"disabled" in body and app.live_classify is False
    st = json.loads(_req(base + "/api/live/stop", {})[1])
    assert st["state"] == "stopped"
    live = json.loads(_req(base + "/api/status")[1])["live"]
    assert live["state"] == "stopped" and live["health"] == "stopped" and live["stopped_at"] is not None
    assert json.loads(_req(base + "/api/status")[1])["flows_total"] == live["flows_emitted"]   # none lost at Stop
    assert _req(base + "/api/live/start", {"method": "rawsocket", "interface_id": 0, "classify": True})[0] == 403
    app.allow_live_classify = True
    assert json.loads(_req(base + "/api/live/classify", {"enabled": True})[1])["classify"] is True


def test_simple_monitor_page_is_served(live_server):
    base = live_server[0]
    code, body = _req(base + "/")
    assert code == 200 and b"Start Monitoring" in body and b"/monitor.js" in body
    assert _req(base + "/monitor.js")[0] == 200 and _req(base + "/monitor.css")[0] == 200
    code, body = _req(base + "/advanced.html")
    assert code == 200 and b"/app.js" in body


class SilentCapture(FixtureCapture):
    def __init__(self, packets=(), snap=None):
        super().__init__(packets)
        self.snap = snap or {"method": "fixture", "packets": 0, "error": None, "last_packet_us": None}

    def snapshot(self):
        return dict(self.snap)


def test_health_distinguishes_started_waiting_no_packets_and_receiving(s69_features):
    s = LiveSession(SilentCapture(), s69_features, threading.Event())
    assert s.stats()["health"] == "starting"
    s.open()
    assert s.stats()["health"] == "waiting"                 # started, but nothing received: not "receiving"
    s.started_at -= 30
    st = s.stats()
    assert st["health"] == "no_packets" and "NO packets" in st["message"]
    s.capture.snap.update(packets=5, last_packet_us=time.time_ns() // 1000)
    assert s.stats()["health"] == "receiving"
    s.capture.snap.update(last_packet_us=time.time_ns() // 1000 - 60_000_000)
    assert s.stats()["health"] == "silent"
    s.close()
    assert s.stats()["health"] == "stopped" and s.capture.stopped


def test_active_flows_lists_open_connections_with_masked_addresses(s69_features):
    s = LiveSession(SilentCapture(), s69_features, threading.Event())
    for p in _packets(NOW)[:3]:                              # SYN, SYN-ACK, ACK: still open
        s.table.add(p)
    act = s.active_flows()
    assert len(act) == 1 and act[0]["packets"] == 3 and act[0]["fwd_packets"] == 2 and act[0]["bwd_packets"] == 1
    assert act[0]["src"].startswith("lan-") and act[0]["proto"] == "TCP" and act[0]["dport"] == 80


def test_masker_labels_capturing_interface_as_this_computer():
    m = AddressMasker(("10.0.0.1",))
    assert m("10.0.0.1") == "this-computer" and m("10.0.0.2").startswith("lan-")
