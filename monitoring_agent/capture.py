"""Live packet capture on Windows without third-party drivers.

Two backends, both using only what ships with Windows and Python:

* ``rawsocket`` (default): a raw IPv4 socket bound to one local address with ``SIO_RCVALL``. It sees
  IPv4 packets sent and received on that interface (not loopback, not IPv6). Needs Administrator.
* ``pktmon``: Windows Packet Monitor in short rotating chunks (capture -> ``etl2pcap`` -> parse), so
  results arrive every few seconds. Captures only the first 128 bytes of each packet (headers), at
  NIC level. Needs Administrator.

Only packet headers are decoded (addresses, ports, sizes, TCP flags/window); payload bytes are never
stored. Capture runs only while a session is explicitly started and stops when it is stopped.
"""

from __future__ import annotations

import ctypes
import queue
import shutil
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

from backend.services.pcap_flows import Packet, decode, iter_raw_frames

LINKTYPE_RAW_IP = 101
ADMIN_HINT = ("Administrator rights are required for live capture. Start the server from an elevated "
              "terminal (right-click PowerShell -> Run as administrator).")


class CaptureError(RuntimeError):
    pass


class PayloadZeroingPcapWriter:
    """Writes captured IPv4 packets to a classic pcap (link type raw IP) for offline validation.

    Privacy: every byte after the IP + TCP/UDP headers is replaced by zero, but the original packet
    length is kept, so flow features are reproducible from the file while no payload content is stored."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "wb")
        self.f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, LINKTYPE_RAW_IP))
        self.packets = 0
        self.lock = threading.Lock()

    @staticmethod
    def zero_payload(data: bytes) -> bytes:
        if len(data) < 20 or data[0] >> 4 != 4:
            return bytes(len(data))
        ihl = (data[0] & 0x0F) * 4
        proto = data[9]
        end = ihl
        if proto == 6 and len(data) >= ihl + 13:
            end = ihl + (data[ihl + 12] >> 4) * 4
        elif proto == 17:
            end = ihl + 8
        end = min(end, len(data))
        return data[:end] + bytes(len(data) - end)

    def write(self, ts_us: int, data: bytes) -> None:
        rec = self.zero_payload(data)
        with self.lock:
            if self.f.closed:
                return
            self.f.write(struct.pack("<IIII", ts_us // 1_000_000, ts_us % 1_000_000, len(rec), len(rec)) + rec)
            self.packets += 1

    def close(self) -> None:
        with self.lock:
            if not self.f.closed:
                self.f.close()


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:  # noqa: BLE001 - non-Windows or no shell32
        return False


def local_ipv4_addresses() -> list[str]:
    """Non-loopback IPv4 addresses of this machine (no admin needed)."""
    addrs: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and ip not in addrs:
                addrs.append(ip)
    except OSError:
        pass
    try:  # the address used for the default route, if not already listed
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))   # TEST-NET-1; connect() on UDP sends nothing
            ip = s.getsockname()[0]
            if not ip.startswith("127.") and ip not in addrs:
                addrs.insert(0, ip)
    except OSError:
        pass
    return addrs


def pktmon_available() -> bool:
    return shutil.which("pktmon") is not None


class _BaseCapture:
    """Common counters and a bounded packet queue filled by a background thread."""

    method = "base"

    def __init__(self, max_queue: int = 200_000):
        self.q: queue.Queue[Packet] = queue.Queue(maxsize=max_queue)
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.lock = threading.Lock()
        self.stats = {"method": self.method, "packets": 0, "bytes": 0, "decoded": 0, "not_tcp_udp": 0,
                      "queue_drops": 0, "first_packet_us": None, "last_packet_us": None, "error": None,
                      "started": None}

    def _count(self, ts_us: int, nbytes: int, p: Packet | None) -> None:
        with self.lock:
            s = self.stats
            s["packets"] += 1
            s["bytes"] += nbytes
            if s["first_packet_us"] is None:
                s["first_packet_us"] = ts_us
            s["last_packet_us"] = ts_us
            if p is None:
                s["not_tcp_udp"] += 1
                return
            s["decoded"] += 1
        try:
            self.q.put_nowait(p)
        except queue.Full:
            with self.lock:
                self.stats["queue_drops"] += 1

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.stats)

    def get_packets(self, timeout: float) -> list[Packet]:
        out: list[Packet] = []
        try:
            out.append(self.q.get(timeout=timeout))
            while True:
                out.append(self.q.get_nowait())
        except queue.Empty:
            pass
        return out

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=10)


class RawSocketCapture(_BaseCapture):
    method = "rawsocket"

    def __init__(self, local_ip: str, pcap_path: Path | None = None, **kw):
        super().__init__(**kw)
        self.local_ip = local_ip
        self.sock: socket.socket | None = None
        self.pcap_path = Path(pcap_path) if pcap_path else None
        self.writer: PayloadZeroingPcapWriter | None = None

    def start(self) -> None:
        if self.local_ip not in local_ipv4_addresses():
            raise CaptureError("unknown local interface address")
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_IP)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 10013 or exc.errno == 13:
                raise CaptureError(ADMIN_HINT) from None
            raise CaptureError(f"cannot open raw socket: {exc}") from None
        try:
            s.bind((self.local_ip, 0))
            s.setsockopt(socket.IPPROTO_IP, socket.IP_HDRINCL, 1)
            s.ioctl(socket.SIO_RCVALL, socket.RCVALL_ON)
            s.settimeout(0.5)
        except OSError as exc:
            s.close()
            if getattr(exc, "winerror", None) == 10013:
                raise CaptureError(ADMIN_HINT) from None
            raise CaptureError(f"cannot start capture on this interface: {exc}") from None
        self.sock = s
        if self.pcap_path:
            self.writer = PayloadZeroingPcapWriter(self.pcap_path)
            self.stats["pcap_file"] = self.pcap_path.name
        self.stats["started"] = time.time()
        self.thread = threading.Thread(target=self._run, daemon=True, name="lensnet-rawsocket")
        self.thread.start()

    def _run(self) -> None:
        s = self.sock
        assert s is not None
        try:
            while not self.stop_event.is_set():
                try:
                    data = s.recv(65535)
                except socket.timeout:
                    continue
                ts = time.time_ns() // 1000
                if self.writer:
                    self.writer.write(ts, data)
                self._count(ts, len(data), decode(ts, LINKTYPE_RAW_IP, data))
        except OSError as exc:
            if not self.stop_event.is_set():
                with self.lock:
                    self.stats["error"] = f"capture stopped: {exc}"
        finally:
            try:
                s.ioctl(socket.SIO_RCVALL, socket.RCVALL_OFF)
            except OSError:
                pass
            s.close()
            if self.writer:
                self.writer.close()


class PktmonCapture(_BaseCapture):
    """Rotating Windows Packet Monitor capture. Each chunk is converted to pcapng, parsed, then deleted."""

    method = "pktmon"

    def __init__(self, work_dir: Path, chunk_seconds: float = 4.0, **kw):
        super().__init__(**kw)
        self.work_dir = Path(work_dir)
        self.chunk_seconds = chunk_seconds
        self._recent: dict[int, int] = {}   # frame hash -> ts (pktmon may log a packet at >1 NIC component)
        self.stats["duplicates_removed"] = 0

    @staticmethod
    def _pktmon(*args: str, timeout: float = 60) -> subprocess.CompletedProcess:
        return subprocess.run(["pktmon", *args], capture_output=True, text=True, timeout=timeout,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def _start_chunk(self, etl: Path) -> None:
        r = self._pktmon("start", "--capture", "--comp", "nics", "--pkt-size", "128", "--file-name", str(etl))
        if r.returncode != 0:
            msg = (r.stdout + r.stderr).strip()
            if "denied" in msg.lower():
                raise CaptureError(ADMIN_HINT)
            raise CaptureError(f"pktmon start failed: {msg[:300]}")

    def start(self) -> None:
        if not pktmon_available():
            raise CaptureError("pktmon is not available on this system")
        if not is_admin():
            raise CaptureError(ADMIN_HINT)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._start_chunk(self.work_dir / "chunk-0.etl")
        self.stats["started"] = time.time()
        self.thread = threading.Thread(target=self._run, daemon=True, name="lensnet-pktmon")
        self.thread.start()

    def _run(self) -> None:
        i = 0
        try:
            while True:
                stopping = self.stop_event.wait(self.chunk_seconds)
                etl = self.work_dir / f"chunk-{i}.etl"
                self._pktmon("stop")
                if not stopping:
                    i += 1
                    self._start_chunk(self.work_dir / f"chunk-{i}.etl")
                self._parse_chunk(etl)
                if stopping:
                    break
        except Exception as exc:  # noqa: BLE001 - surfaced on the dashboard
            with self.lock:
                self.stats["error"] = f"{type(exc).__name__}: {exc}"
            self._pktmon("stop")

    def _parse_chunk(self, etl: Path) -> None:
        pcap = etl.with_suffix(".pcapng")
        try:
            if not etl.exists():
                return
            r = self._pktmon("etl2pcap", str(etl), "--out", str(pcap))
            if r.returncode != 0 or not pcap.exists():
                with self.lock:
                    self.stats["error"] = f"pktmon etl2pcap failed: {(r.stdout + r.stderr).strip()[:300]}"
                return
            for ts, link, frame, _ in iter_raw_frames(pcap):
                h = hash(frame)
                prev = self._recent.get(h)
                if prev is not None and abs(ts - prev) < 5_000:
                    with self.lock:
                        self.stats["duplicates_removed"] += 1
                    continue
                self._recent[h] = ts
                self._count(ts, len(frame), decode(ts, link, frame))
            if len(self._recent) > 200_000:
                self._recent.clear()
        finally:
            for f in (etl, pcap):
                try:
                    f.unlink()
                except OSError:
                    pass


def make_capture(method: str, local_ip: str | None, work_dir: Path, pcap_path: Path | None = None) -> _BaseCapture:
    if method == "rawsocket":
        if not local_ip:
            raise CaptureError("choose an interface address")
        return RawSocketCapture(local_ip, pcap_path=pcap_path)
    if method == "pktmon":
        return PktmonCapture(work_dir)
    raise CaptureError("unknown capture method")
