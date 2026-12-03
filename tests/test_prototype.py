"""Demo prototype: PCAP flow extraction, S69 classification wrapper, replay engine, local API.

The PCAP files here are built in the test from hand-written packets to check the parser; they are
test fixtures only and are never shown as detection results."""

import json
import struct
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from backend.services.pcap_flows import iter_flows, flow_vector
from backend.services.replay import EventStore, ReplayEngine
from backend.services.sources import Batch

A, B, C = "10.0.0.1", "10.0.0.2", "10.0.0.3"


def _ip(s):
    return bytes(int(x) for x in s.split("."))


def _frame(src, dst, proto, sport, dport, payload=b"", flags=0, window=0):
    if proto == 6:
        l4 = struct.pack("!HHIIBBHHH", sport, dport, 0, 0, 5 << 4, flags, window, 0, 0) + payload
    else:
        l4 = struct.pack("!HHHH", sport, dport, 8 + len(payload), 0) + payload
    ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20 + len(l4), 0, 0, 64, proto, 0, _ip(src), _ip(dst)) + l4
    return b"\x00" * 12 + b"\x08\x00" + ip


PKTS = [  # (time_us, src, dst, proto, sport, dport, payload_len, flags, window)
    (1_000_000, A, B, 6, 40000, 80, 0, 0x02, 8192),       # SYN
    (1_000_100, B, A, 6, 80, 40000, 0, 0x12, 29200),      # SYN-ACK
    (1_000_300, A, B, 6, 40000, 80, 0, 0x10, 8192),       # ACK
    (1_001_000, A, B, 6, 40000, 80, 120, 0x18, 8192),     # PSH-ACK data
    (1_002_000, B, A, 6, 80, 40000, 600, 0x18, 29200),    # response
    (1_003_000, A, B, 6, 40000, 80, 0, 0x11, 8192),       # FIN-ACK -> flow ends
    (2_000_000, C, B, 17, 5353, 53, 40, 0, 0),            # UDP query
    (2_000_500, B, C, 17, 53, 5353, 90, 0, 0),            # UDP reply
]


def _pcap_bytes():
    out = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    for t, s, d, p, sp, dp, n, fl, w in PKTS:
        fr = _frame(s, d, p, sp, dp, b"x" * n, fl, w)
        out += struct.pack("<IIII", t // 1_000_000, t % 1_000_000, len(fr), len(fr)) + fr
    return out


def _pcapng_bytes():
    def block(btype, body):
        body += b"\x00" * ((-len(body)) % 4)
        n = 12 + len(body)
        return struct.pack("<II", btype, n) + body + struct.pack("<I", n)
    out = block(0x0A0D0D0A, struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1))
    out += block(1, struct.pack("<HHI", 1, 0, 65535))           # Ethernet, default microsecond resolution
    for t, s, d, p, sp, dp, n, fl, w in PKTS:
        fr = _frame(s, d, p, sp, dp, b"x" * n, fl, w)
        out += block(6, struct.pack("<IIIII", 0, t >> 32, t & 0xFFFFFFFF, len(fr), len(fr)) + fr)
    return out


@pytest.fixture(scope="module")
def s69_features():
    from ml.inference.predictor import load_active_predictor
    return list(load_active_predictor().preprocessor.input_features)


@pytest.mark.parametrize("maker,suffix", [(_pcap_bytes, ".pcap"), (_pcapng_bytes, ".pcapng")])
def test_pcap_flow_features(tmp_path, maker, suffix, s69_features):
    p = tmp_path / ("t" + suffix)
    p.write_bytes(maker())
    prog = {}
    flows = list(iter_flows(p, prog))
    assert prog["fraction"] == 1.0 and prog["decoded"] == 8 and len(flows) == 2
    tcp, udp = (f.features() for f in flows)
    assert flows[0].meta()["src"] == A and flows[0].meta()["dport"] == 80 and flows[0].meta()["proto"] == "TCP"
    assert tcp["Destination Port"] == 80 and tcp["Flow Duration"] == 3000
    assert (tcp["Total Fwd Packets"], tcp["Total Backward Packets"]) == (4, 2)
    assert (tcp["Total Length of Fwd Packets"], tcp["Total Length of Bwd Packets"]) == (120, 600)
    assert (tcp["Init_Win_bytes_forward"], tcp["Init_Win_bytes_backward"]) == (8192, 29200)
    # CICFlowMeter-V3 conventions as found in CICIDS2017 (docs/LIVE_FEATURE_COMPATIBILITY.md)
    assert (tcp["SYN Flag Count"], tcp["FIN Flag Count"], tcp["PSH Flag Count"], tcp["Fwd PSH Flags"]) == (0, 0, 0, 0)
    assert flows[0].meta()["tcp_flags_seen"] == {"SYN": 2, "FIN": 1, "PSH": 2, "ACK": 5}   # kept as metadata
    assert tcp["Packet Length Mean"] == pytest.approx((720 + 0) / 7)          # first packet (0 bytes) counted twice
    assert tcp["Average Packet Size"] == pytest.approx(720 / 6)
    assert tcp["act_data_pkt_fwd"] == 1 and tcp["min_seg_size_forward"] == 20
    assert udp["min_seg_size_forward"] == 20 and udp["Fwd Header Length"] == 20       # V3 UDP header artefact
    assert tcp["Active Mean"] == 0 and tcp["Idle Mean"] == 0                          # no >5 s gap
    assert tcp["Flow IAT Max"] == 1000 and tcp["Flow IAT Min"] == 100 and tcp["Fwd IAT Total"] == 3000
    assert tcp["Flow Bytes/s"] == pytest.approx(720 / 0.003) and tcp["Down/Up Ratio"] == 0
    assert udp["Destination Port"] == 53 and udp["Init_Win_bytes_forward"] == -1 and udp["Flow Duration"] == 500
    v = flow_vector(flows[0], s69_features)
    assert len(v) == 77 and all(np.isfinite(v))


def test_zero_duration_flow_gives_infinite_rate_like_cicflowmeter(tmp_path):
    p = tmp_path / "one.pcap"
    fr = _frame(A, B, 17, 1, 2, b"abc")
    p.write_bytes(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
                  + struct.pack("<IIII", 5, 0, len(fr), len(fr)) + fr)
    (f,) = list(iter_flows(p))
    assert f.features()["Flow Bytes/s"] == float("inf")      # the S69 preprocessor imputes +inf


def test_non_capture_file_is_rejected(tmp_path):
    from backend.services.pcap_flows import PcapFormatError
    p = tmp_path / "x.pcap"
    p.write_bytes(b"not a capture file at all......")
    with pytest.raises(PcapFormatError):
        list(iter_flows(p))


def test_s69_classifier_marks_invalid_rows_individually_and_matches_predictor(s69_features):
    from backend.services.classifier import S69Classifier
    clf = S69Classifier()
    from ml.data_access import load_partition
    X, _ = load_partition("val_select")
    rows = np.asarray(X[:40], dtype=np.float64)
    bad = rows[0].copy()
    bad[s69_features.index("Flow IAT Min")] = -5
    res = clf.classify(np.vstack([bad, rows]))
    assert res[0]["outcome"] == "invalid" and "Flow IAT Min" in res[0]["reason"] and res[0]["predicted_class"] is None
    official = clf.pred.predict_batch([list(r) for r in rows])
    for r, o in zip(res[1:], official):
        assert r["predicted_class"] == o["predicted_class"]
        assert r["outcome"] == ("benign" if o["predicted_class"] == "Benign" else "known_attack")
        assert r["probabilities"][o["predicted_class"]] == pytest.approx(o["scores"][o["predicted_class"]], abs=1e-6)


def _fake_results(outcomes):
    return [{"outcome": o, "predicted_class": None if o == "invalid" else ("Benign" if o == "benign" else "DoS"),
             "confidence": None if o == "invalid" else 0.9, "probabilities": None, "reason": None} for o in outcomes]


def test_store_raises_alerts_only_for_known_attack():
    st = EventStore()
    b = Batch(np.zeros((3, 77)), [{"lab_class": "DoS"}, {"lab_class": "Benign"}, {}])
    n = st.add(b, _fake_results(["known_attack", "benign", "invalid"]), "s")
    snap = st.snapshot()
    assert n == 1 and len(st.recent_alerts()) == 1 and st.recent_alerts()[0]["predicted_class"] == "DoS"
    assert snap["outcomes"] == {"known_attack": 1, "benign": 1, "invalid": 1}
    assert snap["lab_agreement"]["agree"] == 2 and snap["lab_agreement"]["flows_with_lab_label"] == 2


def test_engine_runs_limits_stops_and_reports_errors():
    st = EventStore()
    eng = ReplayEngine(lambda X: _fake_results(["known_attack"] * len(X)), st)

    def batches(n, size=10):
        for s in range(0, n, size):
            yield Batch(np.zeros((min(size, n - s), 77)), [{}] * min(size, n - s))
    eng.start("s", batches(100), 100, rate=0, limit=35)
    eng.join(5)
    s = eng.status()
    assert s["state"] == "finished" and s["processed"] == 35 and s["alerts"] == 35 and s["total"] == 35
    eng.start("s", batches(10_000), 10_000, rate=200, limit=None)
    time.sleep(0.3)
    eng.stop()
    eng.join(5)
    assert eng.status()["state"] == "stopped" and 0 < eng.status()["processed"] < 10_000

    def broken(X):
        raise ValueError("boom")
    eng2 = ReplayEngine(broken, EventStore())
    eng2.start("s", batches(10), 10, rate=0, limit=None)
    eng2.join(5)
    assert eng2.status()["state"] == "error" and "boom" in eng2.status()["error"]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    from backend.api.server import App, build_server
    from backend.services.classifier import S69Classifier
    d = tmp_path_factory.mktemp("pcap")
    (d / "sample.pcap").write_bytes(_pcap_bytes())
    app = App(S69Classifier(), recorded=None, pcap_dir=d)
    srv = build_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", app
    srv.shutdown()


def _req(url, body=None):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    r = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_api_end_to_end_with_pcap_source(server):
    base, app = server
    code, body = _req(base + "/")
    assert code == 200 and b"LensNet" in body
    info = json.loads(_req(base + "/api/info")[1])
    assert info["outcomes_available"] == ["benign", "known_attack", "invalid"]
    assert set(info["outcomes_not_available"]) == {"unknown", "uncertain"}
    assert [s["id"] for s in info["sources"]] == ["pcap:sample.pcap"]
    code, _ = _req(base + "/api/replay/start", {"source_id": "pcap:sample.pcap", "rate": 0})
    assert code == 200
    app.engine.join(10)
    st = json.loads(_req(base + "/api/status")[1])
    assert st["replay"]["state"] == "finished" and st["replay"]["processed"] == 2 and st["flows_total"] == 2
    events = json.loads(_req(base + "/api/events")[1])
    assert {e["src"] for e in events} == {A, C} and all(e["provenance"] == "pcap" for e in events)
    assert all(e["outcome"] in ("benign", "known_attack", "invalid") for e in events)
    alerts = json.loads(_req(base + "/api/alerts")[1])
    assert len(alerts) == sum(e["outcome"] == "known_attack" for e in events)
    detail = json.loads(_req(base + f"/api/events/{events[0]['id']}")[1])
    assert detail["event"]["id"] == events[0]["id"] and len(detail["features"]) == 77


def test_api_rejects_bad_requests(server):
    base, _ = server
    assert _req(base + "/api/replay/start", {"source_id": "pcap:../../models/active.json"})[0] == 400
    assert _req(base + "/api/replay/start", {"source_id": "recorded:x.csv"})[0] == 400
    assert _req(base + "/api/replay/start", {"source_id": "pcap:sample.pcap", "rate": -1})[0] == 400
    assert _req(base + "/api/replay/start", b"not json")[0] == 400
    assert _req(base + "/../../models/active.json")[0] == 404
    assert _req(base + "/api/events/999999")[0] == 404


def test_server_refuses_remote_bind_without_flag(monkeypatch):
    import sys
    from backend.api import server as S
    monkeypatch.setattr(sys, "argv", ["server", "--host", "0.0.0.0"])
    with pytest.raises(SystemExit, match="non-loopback"):
        S.main()


def test_clear_resets_totals_but_keeps_ids_unique():
    st = EventStore()
    b = Batch(np.zeros((2, 77)), [{}, {}])
    st.add(b, _fake_results(["known_attack", "benign"]), "s")
    st.clear()
    assert st.snapshot()["flows_total"] == 0 and st.snapshot()["alerts_total"] == 0 and st.recent() == []
    st.add(b, _fake_results(["benign", "benign"]), "s")
    assert st.snapshot()["flows_total"] == 2 and [e["id"] for e in st.recent()] == [3, 4]
