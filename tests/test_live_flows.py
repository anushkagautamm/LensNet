"""Per-flow visibility for the live dashboard: stable flow ids, session scoping, flow states,
alert-to-flow links, range report and strict-JSON flow details. Packets are hand-built fixtures."""

import json
import threading
import time

import numpy as np

from backend.services.live import LiveSession
from backend.services.pcap_flows import FlowTable, Packet
from backend.services.replay import EventStore
from backend.services.sources import Batch
from tests.test_live import NOW, FixtureCapture, _packets, clf, live_server, s69_features  # noqa: F401 (fixtures)
from tests.test_prototype import _req


def _strict(body: bytes):
    """Parse like a browser: Infinity / NaN are not valid JSON."""
    return json.loads(body, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-JSON constant {c}")))


def test_flow_table_assigns_stable_increasing_ids():
    t = FlowTable()
    t.add(Packet(0, "10.0.0.1", "10.0.0.2", 1000, 53, 17, 10, 8))
    t.add(Packet(1, "10.0.0.2", "10.0.0.1", 53, 1000, 17, 10, 8))        # reply: same flow, same id
    t.add(Packet(2, "10.0.0.1", "10.0.0.3", 1001, 53, 17, 10, 8))
    assert sorted(fl.uid for fl in t.active.values()) == [1, 2]


def test_active_flows_report_open_then_finalized_at_stop_with_ids(s69_features):
    stop = threading.Event()
    fresh = time.time_ns() // 1000
    cap = FixtureCapture([Packet(fresh, "10.0.0.1", "8.8.8.8", 5000, 53, 17, 30, 8)])   # one fresh UDP packet
    s = LiveSession(cap, s69_features, stop, session_id="abc-1")
    s.open()
    got = []
    th = threading.Thread(target=lambda: got.extend(s.batches()), daemon=True)
    th.start()
    for _ in range(30):
        if s.active_flows():
            break
        time.sleep(0.05)
    a = s.active_flows()
    assert len(a) == 1 and a[0]["flow_id"] == 1 and a[0]["session_id"] == "abc-1" and a[0]["state"] == "open"
    assert a[0]["fwd_packets"] == 1 and a[0]["bwd_packets"] == 0 and a[0]["dst"] == "8.8.8.8"
    stop.set()
    th.join(5)
    # Step 3 change: a flow still open at Stop is finalized and handed over (not dropped as "unfinished")
    meta = [m for b in got for m in b.meta]
    assert [m["flow_id"] for m in meta] == [1] and meta[0]["end_reason"] == "capture_stopped"
    assert meta[0]["insufficient_data"] is True and s.active_flows() == [] and s.stats()["state"] == "stopped"


def test_store_links_alert_to_flow_and_filters_by_session():
    st = EventStore()
    meta = [{"flow_id": 7, "session_id": "s1", "src": "a", "dst": "b"}, {"flow_id": 8, "session_id": "s1"},
            {"flow_id": 1, "session_id": "s2"}]
    res = [{"outcome": "known_attack", "predicted_class": "DoS", "confidence": 0.9},
           {"outcome": "benign", "predicted_class": "Benign", "confidence": 0.8},
           {"outcome": "unknown", "predicted_class": None, "confidence": None}]
    st.add(Batch(np.zeros((3, 2)), meta), res, "live:rawsocket")
    alerts = st.recent_alerts()
    assert len(alerts) == 1 and alerts[0]["flow_id"] == 7 and alerts[0]["session_id"] == "s1"
    ev = st.recent(session="s1")
    assert [e["flow_id"] for e in ev] == [7, 8] and ev[0]["alert_id"] == alerts[0]["alert_id"] and "alert_id" not in ev[1]
    assert [e["flow_id"] for e in st.recent(session="s2")] == [1] and st.recent_alerts(session="s2") == []
    assert [e["flow_id"] for e in st.recent(session="s1", limit=1)] == [7]          # paging keeps the oldest first


def test_range_report_lists_out_of_range_features(clf):
    lo, hi = np.zeros(len(clf.input_features)), np.ones(len(clf.input_features))
    old = clf.train_min, clf.train_max
    try:
        clf.train_min = None
        assert clf.range_report(np.zeros(len(lo)))["available"] is False
        clf.train_min, clf.train_max = lo, hi
        x = np.full(len(lo), 0.5)
        x[1], x[2] = 5.0, np.inf                                    # one out of range, one non-finite (ignored)
        r = clf.range_report(x)
        assert r["available"] and [o["feature"] for o in r["outside"]] == [clf.input_features[1]]
        assert r["outside"][0]["value"] == 5.0 and r["features_checked"] == len(lo) - 1
    finally:
        clf.train_min, clf.train_max = old


def test_live_api_flow_records_are_session_scoped(live_server):
    base, app, S, monkeypatch = live_server
    monkeypatch.setattr(S, "make_capture", lambda *a: FixtureCapture(_packets(NOW - 200_000_000)))
    sids = []
    for run in range(2):
        assert _req(base + "/api/live/start", {"method": "rawsocket", "interface_id": 0, "classify": False})[0] == 200
        for _ in range(50):
            st = _strict(_req(base + "/api/status")[1])
            if st["live"]["flows_processed"] >= 2:
                break
            time.sleep(0.1)
        sid = st["live"]["session_id"]
        sids.append(sid)
        assert st["live"]["outcomes"] and sum(st["live"]["outcomes"].values()) == 2 and st["live"]["classified"] == 0
        flows = _strict(_req(base + "/api/live/flows")[1])
        assert flows["session_id"] == sid
        ev = _strict(_req(base + f"/api/events?session={sid}")[1])
        assert len(ev) == 2 and {e["session_id"] for e in ev} == {sid}
        assert sorted(e["flow_id"] for e in ev) == [1, 2]                   # stable ids, restart per session
        assert all({"fwd_packets", "bwd_packets", "duration_s", "flow_start_us", "flow_end_us"} <= set(e) for e in ev)
        d = _strict(_req(base + f"/api/events/{ev[0]['id']}")[1])          # strict JSON (no Infinity)
        assert d["event"]["flow_id"] == ev[0]["flow_id"] and "range_check" in d
        assert d["explanation"]["available"] is False                       # not scored -> no explanation
        assert _req(base + "/api/live/stop", {})[0] == 200
        for _ in range(50):
            if _strict(_req(base + "/api/status")[1])["replay"]["state"] == "stopped":
                break
            time.sleep(0.1)
    assert sids[0] != sids[1]
    assert len(_strict(_req(base + f"/api/events?session={sids[1]}")[1])) == 2   # earlier session never mixed in
