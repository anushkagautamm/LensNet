"""Live monitoring source: captured packets -> bidirectional flows -> 77-feature batches.

Two threads, so that classification can never hold up packet handling:

* the **assembler** thread (owned by this session) drains the capture queue into the flow table,
  finalizes flows (FIN, RST grace, idle limit, 120 s maximum) and puts each finished flow on a
  ``pending`` list the moment it ends;
* the **consumer** (the ``ReplayEngine`` thread iterating ``batches``) takes whatever is pending -
  usually within ~0.1 s - and runs the gate / S69 on it.

At Stop the assembler stops the capture, drains packets already received, and finalizes every
still-open flow with ``end_reason = "capture_stopped"``, so no observed flow is silently dropped.

Private addresses (this machine and the LAN) are pseudonymised before they reach the dashboard; the
real addresses stay inside this process.

Status reported to the dashboard keeps four stages apart: capture started -> packets received ->
flows extracted -> flows classified. "Receiving" is reported only when packets actually arrive.
"""

from __future__ import annotations

import hashlib
import ipaddress
import os
import statistics
import threading
import time
from collections import Counter, deque
from typing import Iterator

import numpy as np

from backend.services.pcap_flows import FLOW_TIMEOUT_US, FlowTable, flow_vector
from backend.services.sources import Batch

# Live finalization rules (CICFlowMeter's own rules - first FIN, 120 s - always apply as well).
RST_GRACE_US = 2_000_000         # a TCP flow that saw an RST ends after 2 s of silence (absorbs trailing RSTs)
UDP_IDLE_US = 10_000_000         # a UDP flow ends after 10 s of silence (DNS answers, finished QUIC bursts)
TCP_IDLE_US = None               # TCP without FIN/RST keeps CICFlowMeter's 120 s rule (keep-alive connections)
IDLE_TIMEOUT_US = None           # legacy override: one idle limit for every protocol (None = per-protocol above)
SWEEP_INTERVAL_S = 0.25          # how often time-based rules are checked
PACKET_WAIT_S = 0.1              # assembler wait for packets
EMIT_WAIT_S = 0.1                # consumer wait for finished flows
MAX_BATCH = 500
MAX_PENDING = 100_000            # finished flows waiting for the classifier; beyond this they are counted as dropped
LATENCY_SAMPLES = 2000
NO_PACKET_WARNING_S = 10.0       # capture running but silent this long -> visible warning


def _now_us() -> int:
    return time.time_ns() // 1000


class AddressMasker:
    """Stable per-run pseudonyms for private/link-local/loopback addresses; public addresses unchanged.
    Addresses in ``self_ips`` (the capturing interface) are shown as ``this-computer``."""

    def __init__(self, self_ips: tuple[str, ...] = ()):
        self.salt = os.urandom(16)
        self.self_ips = set(self_ips)

    def __call__(self, ip: str) -> str:
        if ip in self.self_ips:
            return "this-computer"
        try:
            a = ipaddress.ip_address(ip)
        except ValueError:
            return "?"
        if a.is_private or a.is_link_local or a.is_loopback or a.is_multicast:
            tag = hashlib.blake2s(ip.encode(), key=self.salt, digest_size=3).hexdigest()
            kind = "multicast" if a.is_multicast else "lan"
            return f"{kind}-{tag}"
        return ip


def _summary(v) -> dict | None:
    if not v:
        return None
    s = sorted(v)
    return {"samples": len(s), "median_s": round(statistics.median(s), 3),
            "p95_s": round(s[min(len(s) - 1, int(0.95 * len(s)))], 3), "max_s": round(s[-1], 3)}


class LiveSession:
    """One monitoring session. ``stop_event`` must belong to this session alone (the server creates a new
    ``threading.Event`` per Start): the assembler thread starts in ``open`` and exits as soon as the event
    is set, so a shared, still-set event from an earlier session would end a new session at once."""

    def __init__(self, capture, feature_order: list[str], stop_event: threading.Event,
                 idle_timeout_us: int | None = IDLE_TIMEOUT_US, session_id: str = "live"):
        self.capture = capture
        self.session_id = session_id      # every flow record and alert carries it, so earlier sessions never mix in
        self.feature_order = feature_order
        self.stop_event = stop_event
        self.idle_timeout_us = idle_timeout_us
        self.table = FlowTable(rst_grace_us=RST_GRACE_US, udp_idle_us=UDP_IDLE_US, tcp_idle_us=TCP_IDLE_US)
        local_ip = getattr(capture, "local_ip", None)
        self.mask = AddressMasker((local_ip,) if local_ip else ())
        self.lock = threading.Lock()          # guards counters, state, the flow table and `pending`
        self.has_pending = threading.Condition(self.lock)
        self.flows_emitted = 0
        self.flows_tcp = 0
        self.flows_udp = 0
        self.flows_dropped_backlog = 0
        self.state = "starting"
        self.started_at: float | None = None
        self.stopped_at: float | None = None
        self.pending: list = []               # finished flows not yet handed to the classifier
        self.assembler_done = False           # set once the assembler has flushed everything at Stop
        self.consumer_active = False          # True while a caller is iterating batches()
        self.assembler_error: str | None = None
        self.thread: threading.Thread | None = None
        self.outcomes: Counter = Counter()    # per-session outcome counts, recorded after the real gate/S69 call
        self.end_reasons: Counter = Counter()
        self.alerts = 0
        # latency (seconds) per stage, last LATENCY_SAMPLES flows
        self.lat_total: deque = deque(maxlen=LATENCY_SAMPLES)     # last packet -> result recorded
        self.lat_finalize: deque = deque(maxlen=LATENCY_SAMPLES)  # last packet -> flow finalized
        self.lat_queue: deque = deque(maxlen=LATENCY_SAMPLES)     # finalized -> handed to classifier
        self.lat_process: deque = deque(maxlen=LATENCY_SAMPLES)   # handed over -> result (gate + S69)

    def record(self, results: list[dict], meta: list[dict] | None = None) -> None:
        """Count the outcomes actually returned by the gate / S69 for this session's flows and, when the
        flows' metadata is given, their measured latency (also written into each flow record)."""
        now = _now_us()
        with self.lock:
            for i, r in enumerate(results):
                self.outcomes[r["outcome"]] += 1
                self.alerts += r["outcome"] == "known_attack"
                m = meta[i] if meta is not None and i < len(meta) else None
                if not m or m.get("flow_end_us") is None or m.get("t_emitted_us") is None:
                    continue
                total = (now - m["flow_end_us"]) / 1e6
                m["latency_s"] = round(total, 3)
                self.lat_total.append(total)
                self.lat_finalize.append((m["t_finalized_us"] - m["flow_end_us"]) / 1e6)
                self.lat_queue.append((m["t_emitted_us"] - m["t_finalized_us"]) / 1e6)
                self.lat_process.append((now - m["t_emitted_us"]) / 1e6)

    # ------------------------------------------------------------ reporting --
    def stats(self) -> dict:
        cap = self.capture.snapshot()
        now = time.time()
        with self.lock:
            t = self.table
            st = {**cap, "state": self.state, "active_flows": len(t.active),
                  "flows_emitted": self.flows_emitted, "flows_tcp": self.flows_tcp, "flows_udp": self.flows_udp,
                  "flows_finalized": t.finalized, "dropped_new_flows": t.dropped_new_flows,
                  "flows_dropped_backlog": self.flows_dropped_backlog,
                  "end_reasons": dict(self.end_reasons), "post_close_tails": t.post_close_tails,
                  "early_end_conflicts": t.early_end_conflicts,
                  "idle_timeout_s": None if self.idle_timeout_us is None else self.idle_timeout_us / 1e6,
                  "flow_timeout_s": FLOW_TIMEOUT_US / 1e6,
                  "finalization_rules": {"tcp_first_fin": True, "max_duration_s": FLOW_TIMEOUT_US / 1e6,
                                         "rst_grace_s": RST_GRACE_US / 1e6,
                                         "udp_idle_s": UDP_IDLE_US / 1e6,
                                         "tcp_idle_s": None if TCP_IDLE_US is None else TCP_IDLE_US / 1e6},
                  "started_at": self.started_at, "stopped_at": self.stopped_at, "session_id": self.session_id,
                  "outcomes": dict(self.outcomes), "alerts": self.alerts,
                  "classified": self.outcomes["benign"] + self.outcomes["known_attack"],
                  "flows_processed": sum(self.outcomes.values()), "finishing": len(self.pending),
                  "latency": {"last_packet_to_result": _summary(self.lat_total),
                              "waiting_for_flow_end": _summary(self.lat_finalize),
                              "queued_for_classifier": _summary(self.lat_queue),
                              "gate_and_classifier": _summary(self.lat_process),
                              "dashboard_refresh_s": 1.0}}
            if self.assembler_error and not st.get("error"):
                st["error"] = self.assembler_error
        end = self.stopped_at or now
        st["duration_s"] = round(end - self.started_at, 1) if self.started_at else 0.0
        last = st.get("last_packet_us")
        st["seconds_since_last_packet"] = round(now - last / 1e6, 1) if last else None
        st["health"], st["message"] = self._health(st)
        return st

    @staticmethod
    def _health(st: dict) -> tuple[str, str]:
        if st.get("error"):
            return "error", "Capture failed: " + st["error"]
        if st["state"] == "stopped":
            return "stopped", f"Monitoring stopped after {st['duration_s']:.0f} s. {st.get('packets', 0):,} packets were captured."
        if st["state"] == "stopping":
            return "stopping", ("Stopping: capture is closed; the connections that were still open are being finished "
                                f"and checked ({st.get('finishing', 0):,} waiting).")
        if st["state"] != "capturing":
            return "starting", "Starting capture…"
        if not st.get("packets"):
            if st["duration_s"] < NO_PACKET_WARNING_S:
                return "waiting", "Capture started. Waiting for the first packet…"
            return "no_packets", (f"Capture is running but NO packets have been received in {st['duration_s']:.0f} s. "
                                  "Check that this computer is online and that the right network adapter is selected, "
                                  "then open a website to create traffic.")
        gap = st.get("seconds_since_last_packet") or 0
        if gap > NO_PACKET_WARNING_S:
            return "silent", (f"Capture is running, but no new packets for {gap:.0f} s. The network may be idle; "
                              "open a website to create traffic.")
        return "receiving", f"Receiving packets. Last packet {gap:.1f} s ago."

    def active_flows(self, limit: int = 100) -> list[dict]:
        """Flows not yet handed to the classifier, most recently active first. Metadata only.

        ``state``: ``open`` (still in the flow table) or ``finishing`` (ended, about to be classified).
        Flows still open at Stop are finalized (``capture_stopped``) and classified like any other, so
        after Stop this list empties once they have been processed."""
        now_us = _now_us()
        with self.lock:
            end_us = int(self.stopped_at * 1e6) if self.state == "stopped" and self.stopped_at else now_us
            items = [(fl, fl.times[-1] if fl.times else fl.start_us, "finishing") for fl in self.pending]
            items += [(fl, self.table.last_seen.get(k, fl.start_us), "open") for k, fl in self.table.active.items()]
            items.sort(key=lambda x: -x[1])
            return [self._flow_meta(fl, state=st, open_for_s=round(max(0, end_us - fl.start_us) / 1e6, 1),
                                    idle_for_s=round(max(0, end_us - last) / 1e6, 1), last_packet_us=last)
                    for fl, last, st in items[:limit]]

    def _flow_meta(self, fl, **extra) -> dict:
        return {"flow_id": fl.uid, "session_id": self.session_id,
                "src": self.mask(fl.src), "dst": self.mask(fl.dst), "sport": fl.sport, "dport": fl.dport,
                "proto": {6: "TCP", 17: "UDP"}.get(fl.proto, str(fl.proto)),
                "ip_version": 6 if ":" in fl.src else 4,
                "packets": len(fl.times), "fwd_packets": len(fl.fwd_times), "bwd_packets": len(fl.bwd_times),
                "data_bytes": sum(fl.lens), "fwd_bytes": sum(fl.fwd_lens), "bwd_bytes": sum(fl.bwd_lens),
                "flow_start_us": fl.start_us, **fl.lifecycle(), **extra}

    # ------------------------------------------------------------- pipeline --
    def _batch(self, flows) -> Batch | None:
        if not flows:
            return None
        rows, meta = [], []
        t_emit = _now_us()
        for fl in flows:
            rows.append(flow_vector(fl, self.feature_order))
            m = fl.meta()
            meta.append({"provenance": "live", **self._flow_meta(fl), "flow_end_us": fl.times[-1],
                         "duration_s": round((fl.times[-1] - fl.start_us) / 1e6, 6),
                         "tcp_flags_seen": m["tcp_flags_seen"], "lab_label": None, "lab_class": None,
                         "origin": "live capture", "t_finalized_us": fl.finalized_us, "t_emitted_us": t_emit})
        with self.lock:
            self.flows_emitted += len(flows)
            self.flows_tcp += sum(1 for m in meta if m["proto"] == "TCP")
            self.flows_udp += sum(1 for m in meta if m["proto"] == "UDP")
        return Batch(np.asarray(rows, dtype=np.float64), meta)

    def _hand_over(self, flows: list) -> None:
        """Queue finished flows for the classifier (caller holds ``self.lock``)."""
        if not flows:
            return
        t = _now_us()
        for fl in flows:
            fl.finalized_us = t
            self.end_reasons[fl.end_reason] += 1
        room = MAX_PENDING - len(self.pending)
        if room < len(flows):                      # classifier far behind: count, never block packet handling
            self.flows_dropped_backlog += len(flows) - max(room, 0)
            flows = flows[:max(room, 0)]
        self.pending.extend(flows)
        self.has_pending.notify_all()

    def open(self) -> None:
        """Start capture synchronously so permission errors reach the caller (raises CaptureError),
        then start the assembler thread."""
        self.capture.start()
        with self.lock:
            self.state = "capturing"
            self.started_at = time.time()
        self.thread = threading.Thread(target=self._assemble, daemon=True, name="lensnet-flow-assembler")
        self.thread.start()

    def _assemble(self) -> None:
        """Packets -> flows. Runs until Stop; then drains, finalizes open flows and signals the end."""
        last_sweep = 0.0
        try:
            while not self.stop_event.is_set():
                pkts = self.capture.get_packets(timeout=PACKET_WAIT_S)
                now = time.monotonic()
                with self.lock:
                    done = []
                    for p in pkts:
                        done.extend(self.table.add(p))
                    if now - last_sweep >= SWEEP_INTERVAL_S:
                        last_sweep = now
                        done.extend(self.table.sweep(_now_us(), self.idle_timeout_us))
                    self._hand_over(done)
                err = self.capture.snapshot().get("error")
                if err:
                    raise RuntimeError(err)
            self.capture.stop()                     # no new packets after Stop; then drain what was received
            while True:
                pkts = self.capture.get_packets(timeout=0.0)
                if not pkts:
                    break
                with self.lock:
                    done = []
                    for p in pkts:
                        done.extend(self.table.add(p))
                    self._hand_over(done)
        except Exception as exc:  # noqa: BLE001 - surfaced through stats() and the consumer
            with self.lock:
                self.assembler_error = str(exc)
        finally:
            with self.lock:
                self._hand_over(self.table.sweep(_now_us(), self.idle_timeout_us))
                self._hand_over(self.table.flush("capture_stopped"))
                self.assembler_done = True
                self.has_pending.notify_all()

    def batches(self) -> Iterator[Batch]:
        """Yield finished flows as soon as they are available, until Stop and every flow has been handed
        over. Call ``open`` first."""
        with self.lock:
            self.consumer_active = True
        try:
            while True:
                with self.lock:
                    if not self.pending and not self.assembler_done:
                        self.has_pending.wait(EMIT_WAIT_S)
                    take, self.pending = self.pending[:MAX_BATCH], self.pending[MAX_BATCH:]
                    finished = self.assembler_done and not self.pending
                    err = self.assembler_error
                b = self._batch(take)
                if b is not None:
                    yield b
                if finished:
                    break
            if err:
                raise RuntimeError(err)
        finally:
            with self.lock:
                self.consumer_active = False      # every yielded batch has been processed by the caller
            self.close()

    def request_stop(self) -> None:
        """Ask the assembler to stop; it then finalizes open flows and ends ``batches``. Non-blocking.
        The session reports ``state = "stopping"`` until every finalized flow has been processed."""
        with self.lock:
            if self.state in ("starting", "capturing"):
                self.state = "stopping"
        self.stop_event.set()

    def close(self) -> None:
        """Stop and release this session's resources. Idempotent; safe to call from any thread.

        The state becomes ``stopped`` only once the consumer of ``batches`` has processed every flow;
        if it is still working (e.g. classifying the flows finalized at Stop), the session stays
        ``stopping`` and the consumer's own final ``close`` completes the transition."""
        self.stop_event.set()
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=15)
        self.capture.stop()
        with self.lock:
            if self.state == "stopped":
                return
            if self.consumer_active:
                self.state = "stopping"
            else:
                self.state = "stopped"
                self.stopped_at = time.time()
