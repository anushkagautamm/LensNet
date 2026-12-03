"""Replay runs and live sessions are stored, paged and counted apart (main-dashboard replay, 2026-12-03).

Uses the synthetic PCAP fixture from test_prototype and the synthetic capture from test_live_restart:
these are test fixtures, never detection results."""

import json
import threading

import numpy as np
import pytest

from backend.api import server as S
from backend.services.replay import EventStore
from backend.services.sources import Batch
from tests.test_live import clf, s69_features  # noqa: F401 (fixtures)
from tests.test_live_restart import SynthCapture, connection, wait_for
from tests.test_prototype import _fake_results, _pcap_bytes, _req


def _batch(n, provenance, sid):
    return Batch(np.zeros((n, 77)), [{"provenance": provenance, "session_id": sid, "flow_id": i + 1} for i in range(n)])


def test_long_replay_never_evicts_live_records():
    st = EventStore(max_events=50, max_alerts=20)
    st.add(_batch(5, "live", "L-1"), _fake_results(["benign"] * 4 + ["known_attack"]), "live:x")
    st.add(_batch(200, "recorded", "L-r1"), _fake_results(["known_attack"] * 200), "recorded:x")
    live = st.recent(session="L-1", limit=500)
    assert len(live) == 5 and len(st.recent_alerts(session="L-1")) == 1
    assert len(st.recent(session="L-r1", limit=500)) == 50                       # replay bucket is bounded
    ids = [e["id"] for e in st.recent(limit=1000)]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)                      # ids unique and ordered
    assert st.event(live[0]["id"])[0]["session_id"] == "L-1"


def test_per_session_counters_do_not_mix():
    st = EventStore()
    st.add(_batch(3, "live", "L-1"), _fake_results(["benign", "benign", "invalid"]), "live:x")
    b = _batch(2, "recorded", "L-r1")
    for m in b.meta:
        m["lab_class"] = "DoS"
    st.add(b, _fake_results(["known_attack", "benign"]), "recorded:x")
    live, rep = st.session_stats("L-1"), st.session_stats("L-r1")
    assert live["flows"] == 3 and live["alerts"] == 0 and live["outcomes"] == {"benign": 2, "invalid": 1}
    assert rep["flows"] == 2 and rep["alerts"] == 1 and rep["classified"] == 2
    assert rep["lab_agreement"] == {"flows_with_lab_label": 2, "agree": 1}
    assert st.snapshot()["flows_total"] == 5                                     # global view unchanged
    assert st.session_stats("nope") is None


def test_scoped_clear_keeps_the_other_source():
    st = EventStore()
    st.add(_batch(2, "live", "L-1"), _fake_results(["benign", "known_attack"]), "live:x")
    st.add(_batch(2, "pcap", "L-r1"), _fake_results(["known_attack", "benign"]), "pcap:x")
    st.clear("replay")
    assert st.recent(session="L-r1") == [] and st.session_stats("L-r1") is None
    assert len(st.recent(session="L-1")) == 2 and len(st.recent_alerts(session="L-1")) == 1
    st.clear("live")
    assert st.recent() == []
    with pytest.raises(ValueError):
        st.clear("other")
    st.add(_batch(1, "live", "L-2"), _fake_results(["benign"]), "live:x")
    assert st.recent()[0]["id"] == 5                                             # ids never reused


@pytest.fixture()
def api(clf, tmp_path, monkeypatch):  # noqa: F811
    (tmp_path / "sample.pcap").write_bytes(_pcap_bytes())
    caps: list[SynthCapture] = []

    def factory(*_):
        caps.append(SynthCapture())
        return caps[-1]
    monkeypatch.setattr(S, "make_capture", factory)
    app = S.App(clf, recorded=None, pcap_dir=tmp_path)
    srv = S.build_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", app, caps
    app.stop()
    srv.shutdown()
    srv.server_close()


def _status(base):
    return json.loads(_req(base + "/api/status")[1])


def test_replay_run_has_its_own_session_and_counters(api):
    base, app, caps = api
    assert _status(base)["replay_session"] is None
    # a live session first
    assert _req(base + "/api/live/start", {"method": "pktmon", "classify": False})[0] == 200
    live_sid = _status(base)["live"]["session_id"]
    connection(caps[-1], 41000)
    assert wait_for(lambda: json.loads(_req(base + f"/api/events?session={live_sid}")[1]))
    assert _req(base + "/api/live/stop", {})[0] == 200
    app.engine.join(10)
    # then a PCAP replay run
    assert _req(base + "/api/replay/start", {"source_id": "pcap:sample.pcap", "rate": 0})[0] == 200
    app.engine.join(10)
    st = _status(base)
    rs = st["replay_session"]
    assert rs["kind"] == "pcap" and rs["name"] == "sample.pcap" and rs["state"] == "finished"
    assert rs["session_id"] != live_sid and rs["session_id"].endswith("-r1")
    assert rs["flows"] == 2 and rs["processed"] == 2
    ev = json.loads(_req(base + f"/api/events?session={rs['session_id']}")[1])
    assert [e["flow_id"] for e in ev] == [1, 2] and all(e["replay_kind"] == "pcap" for e in ev)
    assert all(e["outcome"] in ("benign", "known_attack", "invalid") for e in ev)  # replay keeps its own path
    assert all(e["session_id"] == live_sid for e in json.loads(_req(base + f"/api/events?session={live_sid}")[1]))
    assert st["live"]["flows_processed"] == 1                                     # live counters untouched
    # a later live session keeps the replay run's final status
    assert _req(base + "/api/live/start", {"method": "pktmon", "classify": False})[0] == 200
    rs2 = _status(base)["replay_session"]
    assert rs2["state"] == "finished" and rs2["flows"] == 2 and rs2["session_id"] == rs["session_id"]
    assert _req(base + "/api/live/stop", {})[0] == 200
    app.engine.join(10)
    # scoped clear from the main dashboard removes only replay records
    code, body = _req(base + "/api/reset", {"scope": "replay"})
    assert code == 200 and json.loads(body) == {"cleared": True, "scope": "replay"}
    assert json.loads(_req(base + f"/api/events?session={rs['session_id']}")[1]) == []
    assert json.loads(_req(base + f"/api/events?session={live_sid}")[1])
    assert _req(base + "/api/reset", {"scope": "everything"})[0] == 400


def test_second_replay_run_gets_a_new_session(api):
    base, app, _ = api
    sids = []
    for _ in range(2):
        assert _req(base + "/api/replay/start", {"source_id": "pcap:sample.pcap", "rate": 0})[0] == 200
        app.engine.join(10)
        sids.append(_status(base)["replay_session"]["session_id"])
    assert sids[0] != sids[1]
    assert len(json.loads(_req(base + f"/api/events?session={sids[1]}")[1])) == 2   # flow ids restart per run


def test_main_dashboard_wording_and_replay_wiring():
    from pathlib import Path
    front = Path(__file__).resolve().parents[1] / "frontend"
    html = (front / "index.html").read_text(encoding="utf-8")
    js = (front / "monitor.js").read_text(encoding="utf-8")
    labels = (front / "labels.js").read_text(encoding="utf-8")
    for text in (html, js, labels):
        assert "Checked by AI" not in text and "NOT CLASSIFIABLE" not in text
    assert '"AI Classified"' in labels and '"Insufficient Data"' in labels and "not proof" in labels
    for badge in ("LIVE CAPTURE", "RECORDED DATASET REPLAY", "PCAP REPLAY"):
        assert badge in labels
    assert 'id="viewReplay"' in html and 'id="replayStartBtn"' in html
    assert 'post("/api/reset", { scope: S.view })' in js                 # clearing one view never wipes the other
    assert "syncEvents(sid)" in js and "S.replay.session_id" in js         # replay view reads only its run's records
