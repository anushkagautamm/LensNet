"""Dashboard visibility: eligibility on live records, integrity counters, the 'stopping' state, and the
frontend wording module. Live paths run through the real local API with synthetic packets (no capture)."""

import json
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest

from backend.api.server import SECURITY_HEADERS
from backend.services.classifier import S69Classifier
from tests.test_live import clf  # noqa: F401 (fixture)
from tests.test_live_restart import api, connection, events, start, status, stop, wait_for  # noqa: F401
from tests.test_prototype import _req

ROOT = Path(__file__).resolve().parents[1]
FRONT = ROOT / "frontend"


# ------------------------------------------------------------------------------------------- API --
def test_live_records_carry_eligibility_consistent_with_outcome(api):  # noqa: F811
    base, app, caps, _ = api
    assert start(base)[0] == 200
    connection(caps[-1], 47001)                                  # 3 packets -> gate (AI off: eligible_not_scored)
    now = time.time_ns() // 1000
    from backend.services.pcap_flows import SYN, TCP, Packet
    caps[-1].put(Packet(now, "10.0.0.2", "93.184.216.34", 47002, 443, TCP, 0, 20, SYN, 64240))   # 1 packet
    sid = status(base)["live"]["session_id"]
    assert wait_for(lambda: len(events(base, sid)) >= 1)
    assert stop(base)[0] == 200                                   # the 1-packet flow is finalized at Stop
    ev = {e["sport"]: e for e in events(base, sid)}
    assert set(ev) == {47001, 47002}
    for e in ev.values():
        assert e["eligibility"] == S69Classifier.ELIGIBILITY[e["outcome"]]
    assert ev[47002]["eligibility"] == "insufficient_data" and ev[47002]["end_reason"] == "capture_stopped"


def test_status_exposes_integrity_counters(api):  # noqa: F811
    base, app, caps, _ = api
    assert start(base)[0] == 200
    live = status(base)["live"]
    assert live["flows_dropped_backlog"] == 0 and live["early_end_conflicts"] == 0
    assert "duplicates_skipped" in status(base)
    assert stop(base)[0] == 200


def test_dashboard_reports_stopping_until_every_flow_is_processed(api, clf, monkeypatch):  # noqa: F811
    """Stop while the final flows are still being checked: 'stopping' must be visible, then 'stopped'.
    The check is made slower than the server's 5 s stop wait, so Stop returns before the work is done."""
    base, app, caps, _ = api
    real = clf.classify_live

    def slow(X, meta, enabled):
        if any(m["sport"] == 47100 for m in meta):
            time.sleep(6.5)
        return real(X, meta, enabled)
    monkeypatch.setattr(clf, "classify_live", slow)
    assert start(base)[0] == 200
    from backend.services.pcap_flows import SYN, TCP, Packet
    caps[-1].put(Packet(time.time_ns() // 1000, "10.0.0.2", "93.184.216.34", 47100, 443, TCP, 0, 20, SYN, 64240))
    sid = status(base)["live"]["session_id"]
    time.sleep(0.3)
    seen = []
    t = threading.Thread(target=lambda: seen.append(stop(base)))
    t.start()
    phases = set()
    end = time.time() + 15
    while time.time() < end:
        live = status(base)["live"]
        phases.add((live["state"], live["health"]))
        if live["state"] == "stopped":
            break
        time.sleep(0.1)
    t.join(10)
    assert ("stopping", "stopping") in phases                    # visible while the last flow is checked
    assert status(base)["live"]["state"] == "stopped"
    assert json.loads(seen[0][1])["state"] in ("stopping", "stopped")
    assert [e["sport"] for e in events(base, sid)] == [47100]   # the slow flow was not lost


# --------------------------------------------------------------------------------------- frontend --
def test_labels_module_is_served_before_monitor_with_security_headers(api):  # noqa: F811
    base = api[0]
    html = _req(base + "/")[1].decode()
    assert html.index('src="/labels.js"') < html.index('src="/monitor.js"')
    import http.client
    port = int(base.rsplit(":", 1)[1])
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", "/labels.js", headers={"Host": f"127.0.0.1:{port}"})
    r = c.getresponse()
    body = r.read()
    assert r.status == 200 and r.getheader("Content-Type").startswith("text/javascript") and b"sessionPhase" in body
    for name, value in SECURITY_HEADERS:
        assert r.getheader(name) == value


def test_flow_table_header_matches_row_and_empty_cell_width():
    html = (FRONT / "index.html").read_text(encoding="utf-8")
    js = (FRONT / "monitor.js").read_text(encoding="utf-8")
    thead = html[html.index('<table id="flowTable">'):html.index("</thead>")]
    n_th = thead.count("<th ")
    row = js[js.index("tbody.replaceChildren(...shown.map"):js.index('$("tableNote")')]
    n_td = row.count('el("td"')
    assert n_th == 13 and n_td == 13 and f'colspan: "{n_th}"' in js
    assert 'data-sort="eligibility"' in thead


def test_every_tooltip_key_used_in_the_page_exists():
    html = (FRONT / "index.html").read_text(encoding="utf-8")
    js = (FRONT / "monitor.js").read_text(encoding="utf-8")
    tips = js[js.index("const TIPS = {"):js.index("};", js.index("const TIPS = {"))]
    defined = set(re.findall(r"^\s+(\w+):", tips, re.M))
    used = set(re.findall(r'data-tip-key="(\w+)"', html)) | set(re.findall(r'tipIcon\("(\w+)"', js)) \
        | set(re.findall(r'"(\w+)"\],?\s*$', js, re.M)) & defined
    missing = sorted(k for k in used if k not in defined)
    assert not missing, missing


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_frontend_label_unit_tests_pass_in_node():
    files = [str(p) for p in sorted((ROOT / "tests" / "frontend").glob("*.test.mjs"))]
    assert files
    r = subprocess.run(["node", "--test", "--test-reporter=tap", *files], capture_output=True, text=True,
                       timeout=120, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    assert re.search(r"# fail 0", r.stdout) and re.search(r"# pass [1-9]", r.stdout)
