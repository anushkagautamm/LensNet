"""Replay engine and in-memory event store for the demo.

The engine pulls batches from a source, scores them with S69 and records the results. Alerts are
raised **only** for ``known_attack`` outcomes. Everything is in memory (bounded) and resets when
the server restarts.
"""

from __future__ import annotations

import heapq
import threading
import time
from collections import Counter, deque
from datetime import datetime, timezone
from typing import Callable, Iterator

import numpy as np

from backend.services.sources import Batch


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class EventStore:
    """Bounded in-memory store of flow records and alerts.

    Live and replay records are kept in **separate** bounded buckets (``live`` = live capture,
    ``replay`` = recorded-dataset or PCAP replay), so a long replay can never push live records out
    and vice versa. Event and alert ids come from one counter, so they stay unique across buckets.
    Every record carries a ``session_id`` (live session or replay run); per-session counters are kept
    so a dashboard can show one session's statistics without mixing sources. The global counters
    (``snapshot``) still cover everything, as before."""

    MAX_SESSIONS = 50          # per-session counters kept for the most recent sessions / runs

    def __init__(self, max_events: int = 5000, max_alerts: int = 2000):
        self.lock = threading.Lock()
        self.buckets: dict[str, deque] = {"live": deque(maxlen=max_events), "replay": deque(maxlen=max_events)}
        self.alert_buckets: dict[str, deque] = {"live": deque(maxlen=max_alerts), "replay": deque(maxlen=max_alerts)}
        self.features: dict[int, np.ndarray] = {}
        self.next_id = 1
        self.next_alert = 1
        # (session_id, flow_id) of flows already stored: a flow is recorded (and alerted) at most once
        self.seen_flows: set[tuple] = set()
        self.seen_order: deque = deque()
        self.max_seen = 200_000
        self.duplicates_skipped = 0
        self.sessions: dict[str, dict] = {}   # session_id -> per-session counters (insertion ordered)
        self.reset_counts()

    @staticmethod
    def bucket_of(meta: dict) -> str:
        return "live" if meta.get("provenance") == "live" else "replay"

    @property
    def events(self) -> list[dict]:
        """All stored records, oldest first (ids increase in both buckets, so a merge keeps id order)."""
        return list(heapq.merge(*self.buckets.values(), key=lambda e: e["id"]))

    @property
    def alerts(self) -> list[dict]:
        return list(heapq.merge(*self.alert_buckets.values(), key=lambda a: a["alert_id"]))

    def reset_counts(self) -> None:
        self.outcomes: Counter = Counter()
        self.classes: Counter = Counter()
        self.agreement: Counter = Counter()      # (lab_class, predicted_class) for recorded flows
        self.timeline: deque = deque(maxlen=120)  # [second, Counter]
        self.flows_count = 0
        self.alerts_count = 0

    def _session(self, sid: str, bucket: str) -> dict:
        s = self.sessions.get(sid)
        if s is None:
            s = self.sessions[sid] = {"bucket": bucket, "flows": 0, "alerts": 0, "outcomes": Counter(),
                                      "classes": Counter(), "agreement": Counter()}
            while len(self.sessions) > self.MAX_SESSIONS:
                self.sessions.pop(next(iter(self.sessions)))
        return s

    def clear(self, scope: str | None = None) -> None:
        """Remove stored records. ``scope`` None = everything (as before, incl. global counters);
        ``"live"`` or ``"replay"`` = only that bucket's records and its sessions' counters."""
        with self.lock:
            if scope is None:
                for b in (*self.buckets.values(), *self.alert_buckets.values()):
                    b.clear()
                self.features.clear()
                self.sessions.clear()
                self.reset_counts()
                return
            if scope not in self.buckets:
                raise ValueError("scope must be 'live' or 'replay'")
            for e in self.buckets[scope]:
                self.features.pop(e["id"], None)
            self.buckets[scope].clear()
            self.alert_buckets[scope].clear()
            for sid in [k for k, v in self.sessions.items() if v["bucket"] == scope]:
                del self.sessions[sid]

    def session_stats(self, sid: str | None) -> dict | None:
        """Counters of one session (live session or replay run), counted from the stored results."""
        with self.lock:
            s = self.sessions.get(sid) if sid else None
            if s is None:
                return None
            agree = sum(v for (lab, pred), v in s["agreement"].items() if lab == pred)
            return {"session_id": sid, "flows": s["flows"], "alerts": s["alerts"], "outcomes": dict(s["outcomes"]),
                    "classes": dict(s["classes"]),
                    "classified": s["outcomes"]["benign"] + s["outcomes"]["known_attack"],
                    "lab_agreement": {"flows_with_lab_label": sum(s["agreement"].values()), "agree": agree}}

    def add(self, batch: Batch, results: list[dict], source_id: str) -> int:
        alerts = 0
        sec = int(time.time())
        with self.lock:
            if not self.timeline or self.timeline[-1][0] != sec:
                self.timeline.append([sec, Counter()])
            bucket = self.timeline[-1][1]
            for x, meta, r in zip(batch.X, batch.meta, results):
                fkey = (meta.get("session_id"), meta.get("flow_id"))
                if fkey[0] is not None and fkey[1] is not None:
                    if fkey in self.seen_flows:            # defensive: a flow is never stored or alerted twice
                        self.duplicates_skipped += 1
                        continue
                    self.seen_flows.add(fkey)
                    self.seen_order.append(fkey)
                    if len(self.seen_order) > self.max_seen:
                        self.seen_flows.discard(self.seen_order.popleft())
                where = self.bucket_of(meta)
                sess = self._session(meta["session_id"], where) if meta.get("session_id") else None
                eid = self.next_id
                self.next_id += 1
                ev = {"id": eid, "time": _now(), "source": source_id, **meta, **r}
                self.buckets[where].append(ev)
                self.features[eid] = np.asarray(x, dtype=np.float64)
                self.flows_count += 1
                self.outcomes[r["outcome"]] += 1
                bucket[r["outcome"]] += 1
                if r["predicted_class"]:
                    self.classes[r["predicted_class"]] += 1
                if meta.get("lab_class") and r["predicted_class"]:
                    self.agreement[(meta["lab_class"], r["predicted_class"])] += 1
                if sess is not None:
                    sess["flows"] += 1
                    sess["outcomes"][r["outcome"]] += 1
                    if r["predicted_class"]:
                        sess["classes"][r["predicted_class"]] += 1
                    if meta.get("lab_class") and r["predicted_class"]:
                        sess["agreement"][(meta["lab_class"], r["predicted_class"])] += 1
                if r["outcome"] == "known_attack":
                    ev["alert_id"] = self.next_alert          # links the flow record to its alert
                    self.alert_buckets[where].append({
                        "alert_id": self.next_alert, "event_id": eid, "time": ev["time"],
                        "predicted_class": r["predicted_class"], "confidence": r["confidence"],
                        "source": source_id, **{k: meta.get(k) for k in (
                            "source_file", "source_row", "src", "dst", "sport", "dport", "proto",
                            "lab_label", "lab_class", "flow_id", "session_id", "provenance")}})
                    self.next_alert += 1
                    self.alerts_count += 1
                    if sess is not None:
                        sess["alerts"] += 1
                    alerts += 1
            kept = {e["id"] for b in self.buckets.values() for e in b}
            if len(self.features) > len(kept) + 500:
                self.features = {k: v for k, v in self.features.items() if k in kept}
        return alerts

    def snapshot(self) -> dict:
        with self.lock:
            now = int(time.time())
            tl = [{"t": s, **dict(c)} for s, c in self.timeline if now - s <= 90]
            agree = sum(v for (lab, pred), v in self.agreement.items() if lab == pred)
            total_lab = sum(self.agreement.values())
            return {"outcomes": dict(self.outcomes), "classes": dict(self.classes), "alerts_total": self.alerts_count,
                    "flows_total": self.flows_count, "timeline": tl,
                    "lab_agreement": {"flows_with_lab_label": total_lab, "agree": agree,
                                      "confusion": [{"lab": a, "predicted": b, "n": v}
                                                    for (a, b), v in sorted(self.agreement.items())]}}

    def recent(self, after: int = 0, limit: int = 200, session: str | None = None) -> list[dict]:
        """Events with id > ``after``, oldest first, at most ``limit`` (the oldest ones, so a client paging
        with ``after`` never skips any). ``session`` keeps only one session's (or replay run's) flows."""
        with self.lock:
            out = [e for e in self.events if e["id"] > after and (session is None or e.get("session_id") == session)]
        return out[:limit] if session is not None else out[-limit:]

    def recent_alerts(self, after: int = 0, limit: int = 200, session: str | None = None) -> list[dict]:
        with self.lock:
            out = [a for a in self.alerts if a["alert_id"] > after and (session is None or a.get("session_id") == session)]
        return out[:limit] if session is not None else out[-limit:]

    def event(self, eid: int) -> tuple[dict | None, np.ndarray | None]:
        with self.lock:
            ev = next((e for b in self.buckets.values() for e in b if e["id"] == eid), None)
            return ev, self.features.get(eid)


class ReplayEngine:
    """One replay at a time, in a background thread. ``rate`` is flows per second (0 = as fast as possible)."""

    def __init__(self, classify: Callable[[np.ndarray], list[dict]], store: EventStore):
        self.classify = classify
        self.store = store
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.state = {"state": "idle", "source": None, "processed": 0, "total": None, "alerts": 0,
                      "started_at": None, "finished_at": None, "rate_target": None, "rate_actual": 0.0,
                      "error": None, "progress_fraction": 0.0}

    def status(self) -> dict:
        with self.lock:
            return dict(self.state)

    def start(self, source_id: str, batches: Iterator[Batch], total: int | None, rate: float,
              limit: int | None, progress: dict | None = None,
              classify_with_meta: Callable[[np.ndarray, list[dict]], list[dict]] | None = None) -> None:
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError("a replay is already running; stop it first")
            self.stop_event.clear()
            self.state.update({"state": "running", "source": source_id, "processed": 0, "alerts": 0,
                               "total": min(total, limit) if (total and limit) else (limit or total),
                               "started_at": _now(), "finished_at": None, "rate_target": rate,
                               "rate_actual": 0.0, "error": None, "progress_fraction": 0.0})
        self._classify_with_meta = classify_with_meta
        self.thread = threading.Thread(target=self._run, args=(source_id, batches, rate, limit, progress),
                                       daemon=True, name="lensnet-replay")
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        with self.lock:
            if self.state["state"] == "running":
                self.state["state"] = "stopping"

    def join(self, timeout: float | None = None) -> None:
        if self.thread:
            self.thread.join(timeout)

    def _run(self, source_id, batches, rate, limit, progress) -> None:
        t0 = time.perf_counter()
        done = 0
        try:
            for b in batches:
                # a batch already handed over is still recorded, so flows completed at Stop are not lost
                if self.stop_event.is_set() and not getattr(self, "_classify_with_meta", None):
                    break
                if limit is not None and done + len(b.X) > limit:
                    b = Batch(b.X[:limit - done], b.meta[:limit - done])
                if len(b.X) == 0:
                    break
                cm = getattr(self, "_classify_with_meta", None)
                results = cm(b.X, b.meta) if cm else self.classify(b.X)
                n_alerts = self.store.add(b, results, source_id)
                done += len(b.X)
                elapsed = time.perf_counter() - t0
                with self.lock:
                    self.state["processed"] = done
                    self.state["alerts"] += n_alerts
                    self.state["rate_actual"] = done / elapsed if elapsed > 0 else 0.0
                    tot = self.state["total"]
                    if progress is not None and "fraction" in progress:
                        self.state["progress_fraction"] = float(progress["fraction"])
                    elif tot:
                        self.state["progress_fraction"] = min(1.0, done / tot)
                if limit is not None and done >= limit:
                    break
                if self.stop_event.is_set() and not cm:   # live: keep going until the source has handed
                    break                                 # over every flow finalized at Stop
                if rate and rate > 0:
                    wait = done / rate - (time.perf_counter() - t0)
                    if wait > 0 and self.stop_event.wait(wait):
                        break
            final = "stopped" if self.stop_event.is_set() else "finished"
        except Exception as exc:  # noqa: BLE001 - reported to the dashboard, not hidden
            final = "error"
            with self.lock:
                self.state["error"] = f"{type(exc).__name__}: {exc}"
        with self.lock:
            self.state["state"] = final
            self.state["finished_at"] = _now()
            if final == "finished":
                self.state["progress_fraction"] = 1.0
