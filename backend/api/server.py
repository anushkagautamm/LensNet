"""LensNet demo server: S69 inference + replay + SOC dashboard API (standard library only).

    .venv\\Scripts\\python.exe -m backend.api.server            # http://127.0.0.1:8765

Binds to 127.0.0.1 by default. Serving on another interface needs ``--host`` **and**
``--allow-remote``. Nothing here captures packets, trains a model, or changes ``models/``.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from backend.services.classifier import OUTCOMES_AVAILABLE, OUTCOMES_NOT_AVAILABLE, S69Classifier
from backend.services.live import LiveSession
from monitoring_agent.capture import (CaptureError, is_admin, local_ipv4_addresses, make_capture,
                                      pktmon_available)
from backend.services.replay import EventStore, ReplayEngine
from backend.services.sources import PCAP_DIR, RecordedFlows, pcap_batches, pcap_catalogue

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/index.html": ("index.html", "text/html; charset=utf-8"),
          "/monitor.js": ("monitor.js", "text/javascript; charset=utf-8"),
          "/labels.js": ("labels.js", "text/javascript; charset=utf-8"),
          "/monitor.css": ("monitor.css", "text/css; charset=utf-8"),
          "/advanced.html": ("advanced.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"), "/style.css": ("style.css", "text/css; charset=utf-8")}
LIVE_CLASSIFY_LOCKED = ("Live AI classification was disabled when this server started (--no-live-classify).")
MAX_BODY = 10_000
MAX_RATE = 5000.0
LIVE_WORK_DIR = Path(__file__).resolve().parents[2] / "data" / "live_tmp"
SCORED = ("benign", "known_attack")

# Sent on every response (pages, API, errors). Scripts may come only from this server. Inline *styles*
# stay allowed because the dashboards size their probability bars with style attributes; this does not
# allow inline or third-party scripts.
SECURITY_HEADERS = (
    ("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                                "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
                                "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"),
    ("X-Frame-Options", "DENY"),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("Cross-Origin-Opener-Policy", "same-origin"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
)


def allowed_hosts(bound_host: str, port: int) -> set[str]:
    """``Host`` header values this server answers to (DNS-rebinding defence): the loopback names on the
    bound port, plus the bound address itself when it is a specific non-loopback address."""
    names = {"127.0.0.1", "localhost", "[::1]"}
    if bound_host not in ("", "0.0.0.0", "::"):
        names.add(f"[{bound_host}]" if ":" in bound_host else bound_host)
    return {f"{n}:{port}".lower() for n in names}


class App:
    """Shared state: classifier, recorded data, store, engine."""

    def __init__(self, classifier: S69Classifier, recorded: RecordedFlows | None, pcap_dir: Path = PCAP_DIR,
                 allow_live_classify: bool = True):
        self.clf = classifier
        self.recorded = recorded
        self.pcap_dir = pcap_dir
        self.store = EventStore()
        self.engine = ReplayEngine(self.clf.classify, self.store)
        self.started = time.time()
        self.live: LiveSession | None = None
        self.allow_live_classify = allow_live_classify
        self.live_classify = allow_live_classify
        self.server_id = f"{int(self.started * 1000):x}"   # changes on restart; the dashboard resets on change
        self.live_seq = 0                                    # live monitoring sessions started on this server
        self.replay_seq = 0                                  # replay runs started on this server
        self.replay_info: dict | None = None                 # the latest replay run (kept apart from live sessions)
        self.engine_owner: str | None = None                 # "live" or "replay": who started the engine last
        self.control = threading.Lock()                      # one Start/Stop at a time (concurrent requests)

    def set_live_classify(self, enabled: bool) -> bool:
        if enabled and not self.allow_live_classify:
            raise PermissionError(LIVE_CLASSIFY_LOCKED)
        self.live_classify = enabled
        return self.live_classify

    def stop(self) -> dict:
        """Stop the running replay or live session. Safe to call repeatedly or when nothing runs."""
        with self.control:
            live = self.live
            if live:
                live.request_stop()          # the session's own stop signal (never shared with a later session)
            self.engine.stop()
            if live:
                self.engine.join(timeout=5)
                live.close()
            return self.engine.status()

    # ------------------------------------------------------------------ live --
    def live_options(self) -> dict:
        ifaces = []
        for i, ip in enumerate(local_ipv4_addresses()):
            parts = ip.split(".")
            ifaces.append({"id": i, "label": f"Interface {i + 1} ({parts[0]}.{parts[1]}.x.x)"})
        return {"admin": is_admin(), "interfaces": ifaces,
                "methods": [{"id": "rawsocket", "label": "Raw socket (IPv4, built into Windows)", "available": True},
                            {"id": "pktmon", "label": "Windows Packet Monitor (pktmon, 4 s chunks)",
                             "available": pktmon_available()}],
                "classify": self.live_classify, "classify_allowed": self.allow_live_classify,
                "compatibility": ("Live flows are built by LensNet's extractor aligned to the CICFlowMeter-V3 "
                                  "conventions measured in S69's CICIDS2017 training data (docs/LIVE_FEATURE_COMPATIBILITY.md). "
                                  "Each finished flow passes a gate: fewer than 2 packets -> incomplete; outside S69's "
                                  "schema/scope -> incompatible; any feature outside the training range -> unknown. "
                                  "Only flows that pass are classified by S69.")}

    def start_live(self, body: dict) -> dict:
        with self.control:
            return self._start_live(body)

    def _start_live(self, body: dict) -> dict:
        method = str(body.get("method", "rawsocket"))
        ip = None
        if method == "rawsocket":
            addrs = local_ipv4_addresses()
            try:
                ip = addrs[int(body.get("interface_id", 0))]
            except (ValueError, IndexError):
                raise ValueError("unknown interface") from None
        if self.engine.status()["state"] in ("running", "stopping"):     # checked first: a refused Start
            raise RuntimeError("a replay or live session is already running; stop it first")   # changes nothing
        self.set_live_classify(bool(body.get("classify", self.allow_live_classify)))
        pcap_path = None
        if body.get("record_pcap") and method == "rawsocket":
            pcap_path = PCAP_DIR / time.strftime("live-%Y%m%d-%H%M%S.pcap")
        self.live_seq += 1
        # Every session gets fresh runtime state: its own capture, flow table, threads and stop signal.
        session = LiveSession(make_capture(method, ip, LIVE_WORK_DIR, pcap_path), self.clf.input_features,
                              threading.Event(), session_id=f"{self.server_id}-{self.live_seq}")
        session.open()                       # CaptureError (e.g. not Administrator) is reported to the caller
        previous, self.live = self.live, session

        def classify(X, meta):               # the real gate / S69 call; the session only counts what it returned
            results = self.clf.classify_live(X, meta, self.live_classify)
            session.record(results, meta)       # also measures last-packet -> result latency per flow
            return results
        frozen = self.engine.status() if self.engine_owner == "replay" else None
        try:
            self.engine.start(f"live:{method}", session.batches(), None, 0, None, None, classify_with_meta=classify)
        except Exception:
            session.close()                  # stops the capture AND the assembler thread (no leaked thread)
            self.live = previous
            raise
        if frozen is not None and self.replay_info is not None:
            self.replay_info["final"] = frozen   # the engine now serves live; keep the replay run's last status
        self.engine_owner = "live"
        return self.engine.status()

    def replay_status(self) -> dict | None:
        """The latest replay run: what it replays, its engine state and its own counters (never live data)."""
        info = self.replay_info
        if info is None:
            return None
        eng = self.engine.status() if self.engine_owner == "replay" else info.get("final") or {}
        stats = self.store.session_stats(info["session_id"]) or {
            "session_id": info["session_id"], "flows": 0, "alerts": 0, "outcomes": {}, "classes": {}, "classified": 0,
            "lab_agreement": {"flows_with_lab_label": 0, "agree": 0}}
        return {**{k: v for k, v in info.items() if k != "final"}, **stats,
                "state": eng.get("state"), "processed": eng.get("processed"), "total": eng.get("total"),
                "progress_fraction": eng.get("progress_fraction"), "rate_actual": eng.get("rate_actual"),
                "started_at": eng.get("started_at"), "finished_at": eng.get("finished_at"), "error": eng.get("error")}

    def sources(self) -> list[dict]:
        return (self.recorded.catalogue() if self.recorded else []) + pcap_catalogue(self.pcap_dir)

    def info(self) -> dict:
        return {"model_version": self.clf.model_version, "model_classes": self.clf.classes,
                "outcomes_available": list(OUTCOMES_AVAILABLE), "outcomes_not_available": OUTCOMES_NOT_AVAILABLE,
                "alert_rule": "an alert is raised only when S69's most probable class is an attack class (known_attack)",
                "explanation": self.clf.reference_info, "sources": self.sources(), "pcap_dir": str(self.pcap_dir),
                "data_notes": [
                    "Recorded replay uses real CICIDS2017 flow records from the validation partition (never used to "
                    "train S69), plus real rows set aside before the split (invalid values, out-of-scope classes). "
                    "The locked test partition is never read.",
                    "Lab labels are shown for comparison only; they are not used by the model.",
                    "PCAP replay extracts flows from a saved capture file; its features approximate CICFlowMeter and "
                    "S69 has not been validated on them.",
                    "Results come from a lab dataset and do not show performance on other networks."]}

    def start(self, body: dict) -> dict:
        with self.control:
            return self._start_replay(body)

    def _start_replay(self, body: dict) -> dict:
        sid = str(body.get("source_id", ""))
        rate = float(body.get("rate", 200))
        if not 0 <= rate <= MAX_RATE:
            raise ValueError(f"rate must be between 0 and {MAX_RATE:.0f} flows/s")
        limit = body.get("limit")
        limit = int(limit) if limit not in (None, "", 0, "0") else None
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        batch = max(1, min(500, int(rate / 10) if rate else 500))
        if sid.startswith("recorded:") and self.recorded:
            f = sid.split(":", 1)[1]
            if f not in self.recorded.files:
                raise ValueError("unknown recorded source")
            start_row = int(body.get("start_row") or 0)
            if start_row < 0:
                raise ValueError("start_row must be non-negative")
            total = self.recorded.count(f, start_row)
            if total == 0:
                raise ValueError("no recorded flows at or after that row")
            run = self._new_replay_run(sid, "recorded", f.replace(".pcap_ISCX.csv", ""))
            self.engine.start(sid, _tag_replay(self.recorded.batches(f, batch, start_row), run), total, rate, limit)
        elif sid.startswith("pcap:"):
            name = sid.split(":", 1)[1]
            known = {p["name"] for p in pcap_catalogue(self.pcap_dir)}
            if name not in known:                       # only files listed in data/pcap (no path traversal)
                raise ValueError("unknown PCAP file")
            progress: dict = {}
            run = self._new_replay_run(sid, "pcap", name)
            self.engine.start(sid, _tag_replay(pcap_batches(self.pcap_dir / name, self.clf.input_features, batch, progress),
                                               run), None, rate, limit, progress)
        else:
            raise ValueError("unknown source")
        self.replay_info, self.engine_owner = self._pending_run, "replay"
        return self.engine.status()

    def _new_replay_run(self, source_id: str, kind: str, name: str) -> dict:
        """Identity of one replay run. Only adopted once the engine has accepted the start."""
        if self.engine.status()["state"] in ("running", "stopping"):
            raise RuntimeError("a replay or live session is already running; stop it first")
        self.replay_seq += 1
        self._pending_run = {"session_id": f"{self.server_id}-r{self.replay_seq}", "kind": kind,
                             "source_id": source_id, "name": name}
        return self._pending_run


def _tag_replay(batches, run: dict):
    """Stamp every replayed flow with its run's ``session_id`` and a run-local ``flow_id`` (1, 2, 3 ...), so
    replay records are stored, paged and counted apart from live sessions. Features are not touched."""
    n = 0
    for b in batches:
        for m in b.meta:
            n += 1
            m["session_id"] = run["session_id"]
            m["flow_id"] = n
            m["replay_kind"] = run["kind"]
        yield b


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "LensNetDemo/0.1"

        def log_message(self, fmt, *args):  # quiet console: one line per non-polling request
            if not self.path.startswith(("/api/status", "/api/events", "/api/alerts")):
                super().log_message(fmt, *args)

        def _json(self, obj, status=HTTPStatus.OK):
            data = json.dumps(obj, default=float).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status, msg):
            self._json({"error": msg}, status)

        def end_headers(self):
            for name, value in SECURITY_HEADERS:
                self.send_header(name, value)
            super().end_headers()

        def _discard_small_body(self) -> None:
            """Before refusing a request, read (and drop) a body that is well-formed and within MAX_BODY.
            Closing a socket with unread data makes Windows reset the connection, and the client would then
            see a network error instead of the refusal. Malformed or oversized bodies are never read."""
            raw = (self.headers.get("Content-Length") or "").strip()
            if not self.headers.get("Transfer-Encoding") and raw.isascii() and raw.isdigit() and int(raw) <= MAX_BODY:
                self.rfile.read(int(raw))

        def _reject_host(self) -> bool:
            """Answer 421 and return True unless the Host header names this server (DNS rebinding)."""
            host = (self.headers.get("Host") or "").strip().lower()
            if host in allowed_hosts(*self.server.server_address[:2]):
                return False
            self._discard_small_body()
            self.close_connection = True
            self._error(HTTPStatus.MISDIRECTED_REQUEST, "unexpected Host header")
            return True

        def _post_problem(self) -> tuple[HTTPStatus, str] | None:
            """Checks made before any body byte is read: size limits, then cross-site (CSRF) defences."""
            if self.headers.get("Transfer-Encoding"):
                return HTTPStatus.LENGTH_REQUIRED, "chunked bodies are not accepted; send Content-Length"
            raw = self.headers.get("Content-Length")
            raw = "0" if raw is None else raw.strip()  # absent = no body; present but empty = malformed
            if not (raw.isascii() and raw.isdigit()):  # also rejects negative values and signs
                return HTTPStatus.BAD_REQUEST, "invalid Content-Length"
            if int(raw) > MAX_BODY:
                return HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "body too large"
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":           # cross-site forms/fetches cannot send this without CORS
                return HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json"
            origin = self.headers.get("Origin")
            if origin is not None and origin.strip().lower() not in {
                    "http://" + h for h in allowed_hosts(*self.server.server_address[:2])}:
                return HTTPStatus.FORBIDDEN, "cross-origin request refused"
            if (self.headers.get("Sec-Fetch-Site") or "").strip().lower() == "cross-site":
                return HTTPStatus.FORBIDDEN, "cross-site request refused"
            return None

        def do_GET(self):  # noqa: N802
            if self._reject_host():
                return
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in STATIC:
                    name, ctype = STATIC[u.path]
                    data = (FRONTEND / name).read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                elif u.path == "/api/health":
                    self._json({"ok": True, "model_version": app.clf.model_version})
                elif u.path == "/api/info":
                    self._json(app.info())
                elif u.path == "/api/status":
                    self._json({"replay": app.engine.status(), **app.store.snapshot(),
                                "explanation": app.clf.reference_info,
                                "live": app.live.stats() if app.live else None,
                                "replay_session": app.replay_status(),
                                "live_classify": app.live_classify, "server_id": app.server_id,
                                "duplicates_skipped": app.store.duplicates_skipped})
                elif u.path == "/api/live/flows":
                    # flows not yet handed to the classifier (open / finishing);
                    # completed flows and their results come from /api/events?session=<session_id>
                    self._json({"active": app.live.active_flows(min(2000, int(q.get("limit", 100))))
                                if app.live else [], "session_id": app.live.session_id if app.live else None,
                                "server_id": app.server_id})
                elif u.path == "/api/live/options":
                    self._json(app.live_options())
                elif u.path == "/api/events":
                    self._json(app.store.recent(int(q.get("after", 0)), min(500, int(q.get("limit", 200))),
                                                q.get("session") or None))
                elif u.path == "/api/alerts":
                    self._json(app.store.recent_alerts(int(q.get("after", 0)), min(500, int(q.get("limit", 200))),
                                                       q.get("session") or None))
                elif u.path.startswith("/api/events/"):
                    ev, x = app.store.event(int(u.path.rsplit("/", 1)[1]))
                    if ev is None:
                        return self._error(HTTPStatus.NOT_FOUND, "event not in the recent buffer")
                    # non-finite values (e.g. a rate over a zero-length flow, as CICFlowMeter produces) are sent
                    # as strings: JSON has no Infinity/NaN and browsers reject them
                    feats = {n: (float(v) if np.isfinite(v) else str(float(v)))
                             for n, v in zip(app.clf.input_features, x)}
                    expl = (app.clf.explain(x) if ev.get("outcome") in SCORED else
                            {"available": False, "reason": f"flow not scored by S69 ({ev.get('outcome')})"})
                    self._json({"event": ev, "features": feats, "explanation": expl,
                                "range_check": app.clf.range_report(x)})
                else:
                    self._error(HTTPStatus.NOT_FOUND, "not found")
            except ValueError as exc:
                self._error(HTTPStatus.BAD_REQUEST, str(exc))

        def do_HEAD(self):  # noqa: N802 - health probes
            host = (self.headers.get("Host") or "").strip().lower()
            if host not in allowed_hosts(*self.server.server_address[:2]):
                self.send_response(HTTPStatus.MISDIRECTED_REQUEST)
            else:
                self.send_response(HTTPStatus.OK if urlparse(self.path).path in STATIC else HTTPStatus.NOT_FOUND)
            self.end_headers()

        def do_POST(self):  # noqa: N802
            if self._reject_host():
                return
            u = urlparse(self.path)
            problem = self._post_problem()
            if problem:
                self._discard_small_body()
                self.close_connection = True          # an unread body must not be parsed as a next request
                return self._error(*problem)
            n = int((self.headers.get("Content-Length") or "0").strip())
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("JSON object expected")
                if u.path == "/api/replay/start":
                    self._json(app.start(body))
                elif u.path == "/api/live/start":
                    self._json(app.start_live(body))
                elif u.path == "/api/live/classify":
                    self._json({"classify": app.set_live_classify(bool(body.get("enabled", False)))})
                elif u.path in ("/api/replay/stop", "/api/live/stop"):
                    self._json(app.stop())
                elif u.path == "/api/reset":
                    if app.engine.status()["state"] in ("running", "stopping"):
                        return self._error(HTTPStatus.CONFLICT, "stop the replay before clearing")
                    scope = body.get("scope")
                    if scope not in (None, "live", "replay"):
                        raise ValueError("scope must be 'live' or 'replay'")
                    app.store.clear(scope)
                    self._json({"cleared": True} if scope is None else {"cleared": True, "scope": scope})
                else:
                    self._error(HTTPStatus.NOT_FOUND, "not found")
            except PermissionError as exc:
                self._error(HTTPStatus.FORBIDDEN, str(exc))
            except CaptureError as exc:
                self._error(HTTPStatus.FORBIDDEN if "Administrator" in str(exc) else HTTPStatus.BAD_REQUEST, str(exc))
            except RuntimeError as exc:
                self._error(HTTPStatus.CONFLICT, str(exc))
            except (ValueError, json.JSONDecodeError) as exc:
                self._error(HTTPStatus.BAD_REQUEST, str(exc))

    return Handler


def build_server(app: App, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), make_handler(app))
    srv.daemon_threads = True
    return srv


def main() -> None:
    ap = argparse.ArgumentParser(description="LensNet demo server (S69 + replay + dashboard)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--allow-remote", action="store_true", help="required to bind to a non-loopback address")
    ap.add_argument("--no-live-classify", action="store_true",
                    help="capture and extract live flows without S69 classification")
    a = ap.parse_args()
    if not ipaddress.ip_address(a.host).is_loopback and not a.allow_remote:
        raise SystemExit("refusing to bind to a non-loopback address without --allow-remote")
    print(f"Administrator (needed for live capture): {'yes' if is_admin() else 'NO - live capture will be refused'}",
          flush=True)
    print("Loading S69 (active model) ...", flush=True)
    clf = S69Classifier()
    print(f"  {clf.model_version}", flush=True)
    print("Loading recorded flows (validation partition + set-aside rows; test partition is never read) ...", flush=True)
    rec = RecordedFlows()
    print(f"  {len(rec.rows):,} flows in {len(rec.files)} capture files", flush=True)
    app = App(clf, rec, allow_live_classify=not a.no_live_classify)
    threading.Thread(target=clf.load_benign_reference, daemon=True, name="benign-reference").start()
    srv = build_server(app, a.host, a.port)
    print(f"LensNet demo ready: http://{a.host}:{a.port}   (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.engine.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
