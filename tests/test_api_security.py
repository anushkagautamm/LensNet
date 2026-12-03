"""Local API hardening: Host allow-list (DNS rebinding), CSRF defences, request-body limits and
browser security headers. A real server runs on 127.0.0.1 with an ephemeral port; nothing is captured."""

import http.client
import json
import socket
import threading

import pytest

from backend.api.server import App, SECURITY_HEADERS, allowed_hosts, build_server

EVIL = "https://evil.example"


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    from backend.services.classifier import S69Classifier
    app = App(S69Classifier(), recorded=None, pcap_dir=tmp_path_factory.mktemp("pcap"))
    server = build_server(app, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def _req(port, method, path, body=None, headers=None):
    h = {"Host": f"127.0.0.1:{port}"}
    h.update(headers or {})
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        c.request(method, path, body=body, headers=h)
        r = c.getresponse()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
    finally:
        c.close()


def _post(port, path="/api/reset", body=b"{}", **headers):
    return _req(port, "POST", path, body, {"Content-Type": "application/json", **headers})


def _raw(port, data: bytes) -> bytes:
    """Send raw bytes; read the whole response (the server closes the connection after answering)."""
    out = b""
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        try:
            s.sendall(data)
        except ConnectionError:            # server answered and closed before the whole body was sent
            pass
        try:
            while chunk := s.recv(4096):
                out += chunk
        except ConnectionError:
            pass
    return out


# ------------------------------------------------------------------ CSRF --
def test_post_requires_json_content_type(srv):
    for ctype in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", None):
        h = {"Content-Type": ctype} if ctype else {}
        assert _req(srv, "POST", "/api/reset", b"{}", h)[0] == 415, ctype


def test_post_from_foreign_origin_is_refused(srv):
    assert _post(srv, Origin=EVIL)[0] == 403
    assert _post(srv, Origin="null")[0] == 403
    assert _post(srv, Origin=f"http://127.0.0.1:{srv + 1}")[0] == 403      # same host, other port


def test_cross_site_fetch_metadata_is_refused(srv):
    assert _post(srv, **{"Sec-Fetch-Site": "cross-site"})[0] == 403


def test_same_origin_and_non_browser_posts_still_work(srv):
    for origin in (f"http://127.0.0.1:{srv}", f"http://localhost:{srv}", None):
        h = {"Origin": origin, "Sec-Fetch-Site": "same-origin"} if origin else {}
        st, _, body = _post(srv, **h)
        assert st == 200 and json.loads(body) == {"cleared": True}, origin
    assert _post(srv, "/api/replay/start", b"{}")[0] == 400        # still reaches normal validation


def test_csrf_check_runs_before_the_action(srv):
    # a refused request must not have changed state: start a replay would need a source; reset is
    # observable only via its response, so check the refusal carries no "cleared" result
    st, _, body = _req(srv, "POST", "/api/reset", b"{}", {"Content-Type": "text/plain", "Origin": EVIL})
    assert st == 415 and b"cleared" not in body


# ------------------------------------------------------- DNS rebinding --
@pytest.mark.parametrize("method,path", [("GET", "/"), ("GET", "/api/status"), ("GET", "/api/events"),
                                         ("POST", "/api/reset"), ("HEAD", "/")])
def test_foreign_host_header_is_refused(srv, method, path):
    h = {"Host": f"attacker.example:{srv}", "Content-Type": "application/json"}
    st, _, body = _req(srv, method, path, b"{}" if method == "POST" else None, h)
    assert st == 421
    if method != "HEAD":
        assert b"cleared" not in body and b"replay" not in body


def test_missing_host_header_is_refused(srv):
    assert _raw(srv, b"GET /api/status HTTP/1.0\r\n\r\n").startswith(b"HTTP/1.0 421")


def test_loopback_host_names_are_accepted(srv):
    for host in (f"127.0.0.1:{srv}", f"localhost:{srv}", f"LOCALHOST:{srv}"):
        assert _req(srv, "GET", "/api/health", headers={"Host": host})[0] == 200, host


def test_allowed_hosts_rules():
    assert allowed_hosts("127.0.0.1", 8765) == {"127.0.0.1:8765", "localhost:8765", "[::1]:8765"}
    assert "192.168.1.5:9000" in allowed_hosts("192.168.1.5", 9000)            # explicit --allow-remote bind
    assert "[fe80::1]:9000" in allowed_hosts("fe80::1", 9000)
    assert allowed_hosts("0.0.0.0", 80) == {"127.0.0.1:80", "localhost:80", "[::1]:80"}


# ------------------------------------------------------------ body size --
def _hdr(port):
    return f"POST /api/reset HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n".encode()


def test_negative_content_length_is_rejected_promptly(srv):
    resp = _raw(srv, _hdr(srv) + b"Content-Length: -1\r\n\r\n" + b"A" * 50_000)
    assert resp.startswith(b"HTTP/1.0 400") and b"invalid Content-Length" in resp


@pytest.mark.parametrize("value", [b"abc", b"+5", b"1e3", b" "])
def test_malformed_content_length_gets_json_400(srv, value):
    resp = _raw(srv, _hdr(srv) + b"Content-Length: " + value + b"\r\n\r\n")
    assert resp.startswith(b"HTTP/1.0 400") and b'"error"' in resp


def test_oversized_body_is_rejected_without_reading_it(srv):
    # only the header is sent: the server must refuse on the declared length alone (it never reads
    # an oversized body, so streaming one could end in a connection reset instead of a response)
    resp = _raw(srv, _hdr(srv) + b"Content-Length: 10001\r\n\r\n")
    assert resp.startswith(b"HTTP/1.0 413") and b"body too large" in resp


def test_chunked_body_is_rejected(srv):
    resp = _raw(srv, _hdr(srv) + b"Transfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n")
    assert resp.startswith(b"HTTP/1.0 411")


# ------------------------------------------------------ security headers --
@pytest.mark.parametrize("method,path,body", [
    ("GET", "/", None), ("GET", "/monitor.js", None), ("GET", "/api/status", None),
    ("GET", "/nope", None), ("GET", "/api/events?limit=x", None), ("HEAD", "/", None),
    ("POST", "/api/reset", b"{}")])
def test_security_headers_on_every_response(srv, method, path, body):
    st, h, _ = _req(srv, method, path, body, {"Content-Type": "application/json"} if body else None)
    for name, value in SECURITY_HEADERS:
        assert h.get(name.lower()) == value, (path, name)
    csp = h["content-security-policy"]
    assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp and "unsafe-eval" not in csp
    assert "access-control-allow-origin" not in h


def test_security_headers_also_on_refused_requests(srv):
    st, h, _ = _req(srv, "GET", "/", headers={"Host": "attacker.example"})
    assert st == 421 and h.get("x-frame-options") == "DENY"
