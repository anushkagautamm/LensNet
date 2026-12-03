"""CICFlowMeter-V3 conformance: the rules hold on CICIDS2017 training rows and on LensNet's extractor output.

Packets are hand-built test fixtures covering TCP handshakes, data, FIN, idle gaps > 5 s, last-window
changes and UDP. Training rows come from the train partition only (the test partition is locked)."""

import struct

import numpy as np
import pytest

from backend.services.conformance import checks
from backend.services.pcap_flows import FlowTable, decode, flow_vector, iter_flows
from tests.test_prototype import _frame

A, B, C = "10.0.0.1", "10.0.0.2", "10.0.0.3"


@pytest.fixture(scope="module")
def names():
    from ml.inference.predictor import load_active_predictor
    return list(load_active_predictor().preprocessor.input_features)


def _scenario():
    """(t_us, src, dst, proto, sport, dport, payload, flags, window) covering the V3 edge cases."""
    p = []
    t = 1_000_000
    # TCP 1: handshake, data both ways, a 6 s idle gap, more data, window changes, FIN
    for dt, s, d, n, fl, w in [(0, A, B, 0, 0x02, 64240), (150, B, A, 0, 0x12, 65160), (300, A, B, 0, 0x10, 502),
                               (800, A, B, 517, 0x18, 502), (2_000, B, A, 1400, 0x10, 501), (2_100, B, A, 900, 0x18, 501),
                               (6_002_100, A, B, 100, 0x18, 502), (6_003_000, B, A, 50, 0x18, 499),
                               (6_004_000, A, B, 0, 0x11, 502)]:
        sp, dp = (50000, 443) if s == A else (443, 50000)
        p.append((t + dt, s, d, 6, sp, dp, n, fl, w))
    # TCP 2: two-packet flow ending in RST (V3 does not end flows on RST)
    p += [(9_000_000, A, C, 6, 50001, 80, 0, 0x02, 64240), (9_000_400, C, A, 6, 80, 50001, 0, 0x14, 0)]
    # UDP DNS query/response
    p += [(10_000_000, A, C, 17, 53000, 53, 40, 0, 0), (10_000_900, C, A, 17, 53, 53000, 120, 0, 0)]
    # single-packet UDP (never output by CICFlowMeter)
    p += [(11_000_000, A, C, 17, 53001, 53, 40, 0, 0)]
    return p


def _pcap(path, pkts):
    out = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    for t, s, d, pr, sp, dp, n, fl, w in pkts:
        fr = _frame(s, d, pr, sp, dp, b"\0" * n, fl, w)
        out += struct.pack("<IIII", t // 1_000_000, t % 1_000_000, len(fr), len(fr)) + fr
    path.write_bytes(out)


def test_rules_hold_on_training_rows(names):
    from ml.data_access import load_partition
    X, _ = load_partition("train")
    idx = np.random.default_rng(3).choice(len(X), 50_000, replace=False)
    res = checks(np.asarray(X[idx]), names)
    for rule, r in res.items():
        assert r["rate"] is None or r["rate"] >= 0.999, (rule, r)


def test_extractor_output_satisfies_every_rule(tmp_path, names):
    f = tmp_path / "s.pcap"
    _pcap(f, _scenario())
    flows = list(iter_flows(f))
    complete = [fl for fl in flows if fl.complete]
    assert len(flows) == 4 and len(complete) == 3            # the single-packet UDP flow is incomplete
    res = checks(np.array([flow_vector(fl, names) for fl in complete]), names)
    for rule, r in res.items():
        assert r["rate"] is None or r["rate"] == 1.0, (rule, r)


def test_v3_conventions_on_the_scenario(tmp_path, names):
    f = tmp_path / "s.pcap"
    _pcap(f, _scenario())
    tcp1, tcp2, udp, single = (fl.features() for fl in iter_flows(f))
    assert tcp1["Init_Win_bytes_forward"] == 64240 and tcp1["Init_Win_bytes_backward"] == 499   # last bwd window
    assert tcp1["Idle Min"] == pytest.approx(6_002_100 - 2_100) and tcp1["Active Mean"] == pytest.approx(2_100)
    assert tcp1["Total Fwd Packets"] == 5 and tcp1["Total Backward Packets"] == 4
    assert (tcp2["Total Fwd Packets"], tcp2["Total Backward Packets"]) == (1, 1)                # RST kept in flow
    assert udp["Fwd Header Length"] == 20 and udp["Bwd Header Length"] == 20 and udp["Init_Win_bytes_forward"] == -1
    assert single["Total Fwd Packets"] == 1


def test_live_sweep_without_idle_timeout_matches_offline(tmp_path, names):
    f = tmp_path / "s.pcap"
    _pcap(f, _scenario())
    offline = sorted(tuple(flow_vector(fl, names)) for fl in iter_flows(f))
    t = FlowTable()
    got = []
    for ts, s, d, pr, sp, dp, n, fl, w in _scenario():
        got += t.add(decode(ts, 1, _frame(s, d, pr, sp, dp, b"\0" * n, fl, w)))
        got += t.sweep(ts)                       # live sweep at every packet: only the 120 s rule applies
    got += t.sweep(200_000_000)
    assert sorted(tuple(flow_vector(fl, names)) for fl in got) == offline
