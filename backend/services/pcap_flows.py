"""PCAP / PCAPNG -> bidirectional flows -> the 77 CICFlowMeter-style features S69 expects.

Pure standard library (no packet-capture dependency). This **reads saved capture files only**;
it never opens a network interface.

Fidelity: the features follow CICFlowMeter-V3 conventions as used for CICIDS2017 (microsecond
times, payload-byte packet lengths, bidirectional 5-tuple flows with the first packet defining
"forward", 120 s flow timeout, the first FIN ends a TCP flow, 5 s activity timeout for active/idle).
Live capture may additionally end a flow early (RST grace, idle limits; see ``FlowTable``) - this changes
only *when* a flow is finalized, never how its features are computed.
Features follow the CICFlowMeter-V3 conventions *as they appear in the CICIDS2017 rows S69 was trained
on*. Each convention below was measured on the training partition (``docs/LIVE_FEATURE_COMPATIBILITY.md``):

* flow-level packet-length stats (Packet Length Mean/Std/Variance, Average Packet Size) count the first
  packet's payload twice (100% of training rows); Min/Max are unaffected;
* ``Init_Win_bytes_backward`` is the window of the *last* backward TCP packet (V3 overwrites it);
* UDP packets carry a 20-byte "header" (V3/jnetpcap artefact; 8 never occurs in training);
* active periods are recorded only when a >5 s idle gap closes them (no final segment);
* a flow ends on the first TCP FIN (not RST) or when a packet arrives >120 s after the flow start;
  only flows with at least 2 packets are ever output by CICFlowMeter;
* the ten TCP-flag features are 0/1 and internally duplicated in CICIDS2017 (Fwd PSH == SYN,
  Fwd URG == CWE, RST == ECE on every row), so their semantics cannot be recovered; they are set to 0,
  which leaves S69's validation predictions 99.99% unchanged (measured), whereas real flag counts are
  out of the training range.
Bulk features are 0 and subflow features equal the flow totals (as in all CICIDS2017 rows checked).
"""

from __future__ import annotations

import math
import socket
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

FLOW_TIMEOUT_US = 120_000_000
ACTIVITY_TIMEOUT_US = 5_000_000
TCP, UDP = 6, 17
FIN, SYN, RST, PSH, ACK, URG, ECE, CWR = 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80
CIC_UDP_HEADER_BYTES = 20      # what CICIDS2017 rows show for UDP (see module docstring)
CIC_MIN_PACKETS = 2            # CICFlowMeter only outputs flows with more than one packet
FLAG_FEATURES = ("FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
                 "URG Flag Count", "CWE Flag Count", "ECE Flag Count", "Fwd PSH Flags", "Bwd PSH Flags",
                 "Fwd URG Flags", "Bwd URG Flags")


class PcapFormatError(ValueError):
    pass


@dataclass
class Packet:
    ts_us: int
    src: str
    dst: str
    sport: int
    dport: int
    proto: int
    payload_len: int
    header_len: int
    flags: int = 0
    window: int = -1


# ------------------------------------------------------------ file readers --
def iter_raw_frames(path: Path) -> Iterator[tuple[int, int, bytes, int]]:
    """Yield (timestamp_us, linktype, frame_bytes, file_offset) from a pcap or pcapng file."""
    with open(path, "rb") as f:
        head = f.read(4)
        f.seek(0)
        if head == b"\x0a\x0d\x0d\x0a":
            yield from _iter_pcapng(f)
        else:
            yield from _iter_pcap(f)


def _iter_pcap(f) -> Iterator[tuple[int, int, bytes, int]]:
    gh = f.read(24)
    if len(gh) < 24:
        raise PcapFormatError("file too short for a pcap header")
    magic = gh[:4]
    table = {b"\xd4\xc3\xb2\xa1": ("<", 1), b"\xa1\xb2\xc3\xd4": (">", 1),
             b"\x4d\x3c\xb2\xa1": ("<", 1000), b"\xa1\xb2\x3c\x4d": (">", 1000)}
    if magic not in table:
        raise PcapFormatError("not a pcap/pcapng file (unknown magic number)")
    e, ns_div = table[magic]
    linktype = struct.unpack(e + "I", gh[20:24])[0] & 0x0FFFFFFF
    while True:
        rh = f.read(16)
        if len(rh) < 16:
            return
        sec, frac, incl, _orig = struct.unpack(e + "IIII", rh)
        data = f.read(incl)
        if len(data) < incl:
            return
        yield sec * 1_000_000 + frac // ns_div, linktype, data, f.tell()


def _iter_pcapng(f) -> Iterator[tuple[int, int, bytes, int]]:
    e = "<"
    ifaces: list[tuple[int, int]] = []   # (linktype, ticks per second)
    while True:
        bh = f.read(8)
        if len(bh) < 8:
            return
        btype, blen = struct.unpack(e + "II", bh)
        if btype == 0x0A0D0D0A:          # section header: detect byte order
            bom = f.read(4)
            e = "<" if bom == b"\x4d\x3c\x2b\x1a" else ">"
            blen = struct.unpack(e + "I", bh[4:])[0]
            f.seek(blen - 12, 1)
            ifaces = []
            continue
        if blen < 12:
            raise PcapFormatError("corrupt pcapng block")
        body = f.read(blen - 12)
        f.read(4)
        if btype == 1:                   # interface description
            link = struct.unpack(e + "H", body[:2])[0]
            tsres = 1_000_000
            opts = body[8:]
            while len(opts) >= 4:
                code, olen = struct.unpack(e + "HH", opts[:4])
                if code == 0:
                    break
                if code == 9 and olen >= 1:
                    v = opts[4]
                    tsres = 2 ** (v & 0x7F) if v & 0x80 else 10 ** v
                opts = opts[4 + olen + ((-olen) % 4):]
            ifaces.append((link, tsres))
        elif btype == 6:                 # enhanced packet
            iid, th, tl, cap, _orig = struct.unpack(e + "IIIII", body[:20])
            if iid >= len(ifaces):
                continue
            link, tsres = ifaces[iid]
            ticks = (th << 32) | tl
            yield ticks * 1_000_000 // tsres, link, body[20:20 + cap], f.tell()
        elif btype == 3 and ifaces:      # simple packet (no timestamp)
            yield 0, ifaces[0][0], body[4:], f.tell()


def decode(ts_us: int, linktype: int, frame: bytes) -> Packet | None:
    """Ethernet (+VLAN), raw IP, Linux cooked (SLL/SLL2) -> IPv4/IPv6 TCP/UDP packet, else None."""
    if linktype == 1:
        if len(frame) < 14:
            return None
        etype, off = struct.unpack("!H", frame[12:14])[0], 14
        while etype in (0x8100, 0x88A8) and len(frame) >= off + 4:
            etype, off = struct.unpack("!H", frame[off + 2:off + 4])[0], off + 4
    elif linktype in (101, 228, 229, 12, 14):
        if not frame:
            return None
        etype, off = (0x0800 if frame[0] >> 4 == 4 else 0x86DD), 0
    elif linktype == 113:
        if len(frame) < 16:
            return None
        etype, off = struct.unpack("!H", frame[14:16])[0], 16
    elif linktype == 276:
        if len(frame) < 20:
            return None
        etype, off = struct.unpack("!H", frame[0:2])[0], 20
    else:
        return None
    ip = frame[off:]
    if etype == 0x0800 and len(ip) >= 20 and ip[0] >> 4 == 4:
        ihl = (ip[0] & 0x0F) * 4
        total = struct.unpack("!H", ip[2:4])[0]
        if (struct.unpack("!H", ip[6:8])[0] & 0x1FFF) != 0:   # non-first fragment: no transport header
            return None
        proto, src, dst = ip[9], socket.inet_ntoa(ip[12:16]), socket.inet_ntoa(ip[16:20])
        l4, l4_len = ip[ihl:], total - ihl
    elif etype == 0x86DD and len(ip) >= 40:
        proto = ip[6]
        src, dst = socket.inet_ntop(socket.AF_INET6, ip[8:24]), socket.inet_ntop(socket.AF_INET6, ip[24:40])
        l4, l4_len = ip[40:], struct.unpack("!H", ip[4:6])[0]
    else:
        return None
    if proto == TCP and len(l4) >= 20:
        sport, dport = struct.unpack("!HH", l4[:4])
        hl = (l4[12] >> 4) * 4
        flags = l4[13]
        window = struct.unpack("!H", l4[14:16])[0]
        return Packet(ts_us, src, dst, sport, dport, TCP, max(0, l4_len - hl), hl, flags, window)
    if proto == UDP and len(l4) >= 8:
        sport, dport, ulen = struct.unpack("!HHH", l4[:6])
        return Packet(ts_us, src, dst, sport, dport, UDP, max(0, ulen - 8), 8)
    return None


# ------------------------------------------------------------------ flows --
def _stats(v: list[float]) -> tuple[float, float, float, float]:
    """(mean, sample std, max, min); zeros when empty, std 0 for a single value."""
    if not v:
        return 0.0, 0.0, 0.0, 0.0
    n = len(v)
    m = sum(v) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1)) if n > 1 else 0.0
    return m, sd, max(v), min(v)


@dataclass
class Flow:
    src: str
    dst: str
    sport: int
    dport: int
    proto: int
    start_us: int
    times: list[int] = field(default_factory=list)
    fwd_times: list[int] = field(default_factory=list)
    bwd_times: list[int] = field(default_factory=list)
    lens: list[int] = field(default_factory=list)
    fwd_lens: list[int] = field(default_factory=list)
    bwd_lens: list[int] = field(default_factory=list)
    fwd_hdr: int = 0
    bwd_hdr: int = 0
    fwd_hdr_min: int | None = None
    flag_counts: dict = field(default_factory=lambda: {k: 0 for k in ("FIN", "SYN", "RST", "PSH", "ACK", "URG", "CWE", "ECE")})
    fwd_psh: int = 0
    bwd_psh: int = 0
    fwd_urg: int = 0
    bwd_urg: int = 0
    init_win_fwd: int = -1
    init_win_bwd: int = -1
    act_data_fwd: int = 0
    active: list[int] = field(default_factory=list)
    idle: list[int] = field(default_factory=list)
    act_start: int = 0
    act_end: int = 0
    uid: int = 0              # stable per-table flow identifier (1, 2, 3 ...), assigned by FlowTable
    # lifecycle bookkeeping (never enters the 77 features)
    end_reason: str | None = None       # fin | rst | idle | post_close_idle | max_duration | capture_stopped | end_of_file
    rst_seen_us: int | None = None      # last TCP RST seen in this flow
    tail_of: int | None = None          # uid of the FIN-closed flow on the same 5-tuple this one follows
    continuation_of: int | None = None  # uid of an early-ended flow CICFlowMeter would have continued
    finalized_us: int | None = None     # wall-clock time the flow was finalized (live latency)

    def add(self, p: Packet, forward: bool) -> None:
        t = p.ts_us
        if not self.times:
            self.act_start = self.act_end = t
        elif t - self.act_end > ACTIVITY_TIMEOUT_US:
            if self.act_end - self.act_start > 0:
                self.active.append(self.act_end - self.act_start)
            self.idle.append(t - self.act_end)
            self.act_start = self.act_end = t
        else:
            self.act_end = t
        self.times.append(t)
        self.lens.append(p.payload_len)
        hdr = p.header_len if p.proto == TCP else CIC_UDP_HEADER_BYTES
        for name, bit in (("FIN", FIN), ("SYN", SYN), ("RST", RST), ("PSH", PSH), ("ACK", ACK), ("URG", URG),
                          ("CWE", CWR), ("ECE", ECE)):
            if p.flags & bit:
                self.flag_counts[name] += 1
        if forward:
            self.fwd_times.append(t)
            self.fwd_lens.append(p.payload_len)
            self.fwd_hdr += hdr
            self.fwd_hdr_min = hdr if self.fwd_hdr_min is None else min(self.fwd_hdr_min, hdr)
            self.fwd_psh += bool(p.flags & PSH)
            self.fwd_urg += bool(p.flags & URG)
            self.act_data_fwd += p.payload_len >= 1
            if self.init_win_fwd == -1 and p.proto == TCP:
                self.init_win_fwd = p.window
        else:
            self.bwd_times.append(t)
            self.bwd_lens.append(p.payload_len)
            self.bwd_hdr += hdr
            self.bwd_psh += bool(p.flags & PSH)
            self.bwd_urg += bool(p.flags & URG)
            if p.proto == TCP:                  # CICFlowMeter-V3: last backward packet's window
                self.init_win_bwd = p.window

    @property
    def complete(self) -> bool:
        return len(self.times) >= CIC_MIN_PACKETS

    def features(self) -> dict[str, float]:
        active = list(self.active)         # V3: only segments closed by an idle gap
        dur = self.times[-1] - self.times[0]
        secs = dur / 1e6
        nf, nb = len(self.fwd_lens), len(self.bwd_lens)
        bf, bb = sum(self.fwd_lens), sum(self.bwd_lens)
        n = nf + nb

        def rate(x):  # CICFlowMeter yields Infinity for zero duration; the preprocessor imputes it
            return x / secs if secs > 0 else math.inf

        def gaps(ts):
            return [b - a for a, b in zip(ts, ts[1:])]
        fm, fs, fx, fn = _stats(self.fwd_lens)
        bm, bs, bx, bn = _stats(self.bwd_lens)
        im, is_, ix, in_ = _stats(gaps(self.times))
        fg, bg = gaps(self.fwd_times), gaps(self.bwd_times)
        fim, fis, fix, fin = _stats(fg)
        bim, bis, bix, bin_ = _stats(bg)
        _, _, px, pn = _stats(self.lens)
        pm, ps, _, _ = _stats(self.lens + self.lens[:1])     # V3: first packet counted twice
        am, as_, ax, an = _stats(active)
        dm, ds, dx, dn = _stats(self.idle)
        c = self.flag_counts
        return {
            "Destination Port": self.dport, "Flow Duration": dur,
            "Total Fwd Packets": nf, "Total Backward Packets": nb,
            "Total Length of Fwd Packets": bf, "Total Length of Bwd Packets": bb,
            "Fwd Packet Length Max": fx, "Fwd Packet Length Min": fn, "Fwd Packet Length Mean": fm,
            "Fwd Packet Length Std": fs, "Bwd Packet Length Max": bx, "Bwd Packet Length Min": bn,
            "Bwd Packet Length Mean": bm, "Bwd Packet Length Std": bs,
            "Flow Bytes/s": rate(bf + bb), "Flow Packets/s": rate(n),
            "Flow IAT Mean": im, "Flow IAT Std": is_, "Flow IAT Max": ix, "Flow IAT Min": in_,
            "Fwd IAT Total": float(sum(fg)), "Fwd IAT Mean": fim, "Fwd IAT Std": fis, "Fwd IAT Max": fix,
            "Fwd IAT Min": fin, "Bwd IAT Total": float(sum(bg)), "Bwd IAT Mean": bim, "Bwd IAT Std": bis,
            "Bwd IAT Max": bix, "Bwd IAT Min": bin_,
            "Fwd PSH Flags": self.fwd_psh, "Bwd PSH Flags": self.bwd_psh,
            "Fwd URG Flags": self.fwd_urg, "Bwd URG Flags": self.bwd_urg,
            "Fwd Header Length": self.fwd_hdr, "Bwd Header Length": self.bwd_hdr,
            "Fwd Packets/s": rate(nf), "Bwd Packets/s": rate(nb),
            "Min Packet Length": pn, "Max Packet Length": px, "Packet Length Mean": pm,
            "Packet Length Std": ps, "Packet Length Variance": ps ** 2,
            "FIN Flag Count": c["FIN"], "SYN Flag Count": c["SYN"], "RST Flag Count": c["RST"],
            "PSH Flag Count": c["PSH"], "ACK Flag Count": c["ACK"], "URG Flag Count": c["URG"],
            "CWE Flag Count": c["CWE"], "ECE Flag Count": c["ECE"],
            "Down/Up Ratio": (nb // nf) if nf else 0,
            "Average Packet Size": (bf + bb + (self.lens[0] if self.lens else 0)) / n if n else 0.0,
            "Avg Fwd Segment Size": fm, "Avg Bwd Segment Size": bm,
            "Fwd Avg Bytes/Bulk": 0, "Fwd Avg Packets/Bulk": 0, "Fwd Avg Bulk Rate": 0,
            "Bwd Avg Bytes/Bulk": 0, "Bwd Avg Packets/Bulk": 0, "Bwd Avg Bulk Rate": 0,
            "Subflow Fwd Packets": nf, "Subflow Fwd Bytes": bf, "Subflow Bwd Packets": nb, "Subflow Bwd Bytes": bb,
            "Init_Win_bytes_forward": self.init_win_fwd, "Init_Win_bytes_backward": self.init_win_bwd,
            "act_data_pkt_fwd": self.act_data_fwd, "min_seg_size_forward": self.fwd_hdr_min or 0,
            "Active Mean": am, "Active Std": as_, "Active Max": ax, "Active Min": an,
            "Idle Mean": dm, "Idle Std": ds, "Idle Max": dx, "Idle Min": dn,
            **{f: 0 for f in FLAG_FEATURES},       # V3 flag columns are not recoverable (see docstring)
        }

    def meta(self) -> dict:
        c = self.flag_counts
        return {"src": self.src, "dst": self.dst, "sport": self.sport, "dport": self.dport,
                "proto": {TCP: "TCP", UDP: "UDP"}.get(self.proto, str(self.proto)),
                "start_us": self.start_us, "packets": len(self.times),
                "tcp_flags_seen": {k: v for k, v in c.items() if v}, **self.lifecycle()}

    def lifecycle(self) -> dict:
        """How the flow ended and whether it carries enough data. Metadata only: never a model input."""
        n = len(self.times)
        return {"end_reason": self.end_reason, "insufficient_data": n < CIC_MIN_PACKETS,
                "post_close_tail": self.tail_of is not None and n < CIC_MIN_PACKETS,
                "tail_of": self.tail_of, "continuation_of": self.continuation_of}


# Early-end reasons: the flow was finalized before CICFlowMeter's own rules would end it. Its features
# are still exactly CICFlowMeter's *if no further packet arrives* within the 120 s flow window; when
# one does, the table counts it (``early_end_conflicts``) instead of hiding the difference.
EARLY_END_REASONS = ("rst", "idle", "post_close_idle")
TAIL_WINDOW_US = 5_000_000      # packets on a FIN-closed 5-tuple within this time are marked as its tail


class FlowTable:
    """Incremental bidirectional flow assembly, shared by file replay and live capture.

    CICFlowMeter-V3 rules (always on, as in S69's training data): a flow ends on its first TCP FIN, or
    when it is more than ``FLOW_TIMEOUT_US`` old. Every flow is finalized exactly once (it is removed
    from ``active`` when it ends) and records ``end_reason``.

    Live-only early finalization (all off by default, so file extraction is unchanged):

    * ``rst_grace_us``: a TCP flow that has seen an RST ends once it has been silent this long
      (CICFlowMeter-V3 does not end flows on RST; trailing packets inside the grace still join the flow);
    * ``udp_idle_us`` / ``tcp_idle_us``: a UDP / TCP flow ends after this much silence;
    * with ``rst_grace_us`` set, a post-close fragment (packets trailing a FIN-closed flow) also ends after
      that much silence (``post_close_idle``) instead of lingering for 120 s.
    """

    def __init__(self, max_flows: int = 200_000, rst_grace_us: int | None = None,
                 udp_idle_us: int | None = None, tcp_idle_us: int | None = None):
        self.active: dict[tuple, Flow] = {}
        self.max_flows = max_flows
        self.last_seen: dict[tuple, int] = {}
        self.dropped_new_flows = 0
        self.next_uid = 0
        self.rst_grace_us = rst_grace_us
        self.udp_idle_us = udp_idle_us
        self.tcp_idle_us = tcp_idle_us
        # recently ended flows per 5-tuple: key -> (uid, end_reason, last_packet_us, start_us)
        self.closed: dict[tuple, tuple[int, str, int, int]] = {}
        self.early_end_conflicts = 0     # flows CICFlowMeter would have merged into an early-ended flow
        self.post_close_tails = 0        # flows that started as packets trailing a FIN-closed flow
        self.finalized = 0

    def _finalize(self, key: tuple, reason: str) -> Flow:
        fl = self.active.pop(key)
        self.last_seen.pop(key, None)
        fl.end_reason = reason
        self.finalized += 1
        last_us = fl.times[-1] if fl.times else fl.start_us
        self.closed[key] = (fl.uid, reason, last_us, fl.start_us)
        if self.finalized % 10_000 == 0:                   # file replay never sweeps: keep `closed` bounded
            self._prune_closed(last_us)
        return fl

    def add(self, p: Packet) -> list[Flow]:
        done: list[Flow] = []
        a, b = (p.src, p.sport), (p.dst, p.dport)
        key = (min(a, b), max(a, b), p.proto)
        fl = self.active.get(key)
        if fl is not None and p.ts_us - fl.start_us > FLOW_TIMEOUT_US:
            done.append(self._finalize(key, "max_duration"))
            fl = None
        if fl is None:
            if len(self.active) >= self.max_flows:      # memory bound for live use
                self.dropped_new_flows += 1
                return done
            fl = Flow(p.src, p.dst, p.sport, p.dport, p.proto, p.ts_us)
            self.next_uid += 1
            fl.uid = self.next_uid
            prev = self.closed.get(key)
            if prev is not None:
                uid, reason, last_us, start_us = prev
                if reason == "fin" and p.ts_us - last_us <= TAIL_WINDOW_US and not (p.flags & SYN):
                    fl.tail_of = uid
                    self.post_close_tails += 1
                elif reason in EARLY_END_REASONS and p.ts_us - start_us <= FLOW_TIMEOUT_US:
                    fl.continuation_of = uid
                    self.early_end_conflicts += 1
            self.active[key] = fl
        fl.add(p, forward=(p.src, p.sport) == (fl.src, fl.sport))
        self.last_seen[key] = p.ts_us
        if p.proto == TCP and p.flags & FIN:                 # V3: first FIN ends the flow
            done.append(self._finalize(key, "fin"))
        elif p.proto == TCP and p.flags & RST:
            fl.rst_seen_us = p.ts_us
        return done

    def sweep(self, now_us: int, idle_timeout_us: int | None = None) -> list[Flow]:
        """Remove and return flows that have ended by time: older than the CICFlowMeter flow timeout
        (120 s since the first packet), or - when configured - silent past the RST grace or the UDP/TCP
        idle limit. ``idle_timeout_us`` (legacy argument) is an idle limit for every protocol. With no
        early rule configured the result is identical to offline CICFlowMeter-style extraction."""
        out = []
        for k, fl in list(self.active.items()):
            silent = now_us - self.last_seen[k]
            idle = self.udp_idle_us if fl.proto == UDP else self.tcp_idle_us
            if idle_timeout_us is not None:
                idle = idle_timeout_us if idle is None else min(idle, idle_timeout_us)
            if now_us - fl.start_us > FLOW_TIMEOUT_US:
                out.append(self._finalize(k, "max_duration"))
            elif self.rst_grace_us is not None and fl.rst_seen_us is not None and silent > self.rst_grace_us:
                out.append(self._finalize(k, "rst"))
            elif self.rst_grace_us is not None and fl.tail_of is not None and silent > self.rst_grace_us:
                out.append(self._finalize(k, "post_close_idle"))     # leftover of a closed connection
            elif idle is not None and silent > idle:
                out.append(self._finalize(k, "idle"))
        self._prune_closed(now_us)
        return sorted(out, key=lambda x: x.start_us)

    def _prune_closed(self, now_us: int) -> None:
        """Forget ended flows once no rule can refer to them (bounded memory)."""
        horizon = now_us - FLOW_TIMEOUT_US - TAIL_WINDOW_US
        stale = [k for k, (_, _, last_us, start_us) in self.closed.items() if max(last_us, start_us) < horizon]
        for k in stale:
            del self.closed[k]
        if len(self.closed) > 2 * self.max_flows:          # hard bound under extreme flow churn
            for k in list(self.closed)[: len(self.closed) - self.max_flows]:
                del self.closed[k]

    def flush(self, reason: str = "end_of_file") -> list[Flow]:
        out = [self._finalize(k, reason) for k in list(self.active)]
        self.closed.clear()
        return sorted(out, key=lambda x: x.start_us)


def iter_flows(path: Path, progress: dict | None = None) -> Iterator[Flow]:
    """Assemble flows from a capture file; yields each flow when it ends (FIN/RST, timeout, or EOF)."""
    size = max(1, Path(path).stat().st_size)
    table = FlowTable(max_flows=10**9)
    stats = progress if progress is not None else {}
    stats.update({"frames": 0, "decoded": 0, "skipped": 0, "fraction": 0.0})
    for ts, link, frame, off in iter_raw_frames(Path(path)):
        stats["frames"] += 1
        stats["fraction"] = off / size
        p = decode(ts, link, frame)
        if p is None:
            stats["skipped"] += 1
            continue
        stats["decoded"] += 1
        yield from table.add(p)
    stats["fraction"] = 1.0
    yield from table.flush()


def flow_vector(fl: Flow, feature_order: list[str]) -> list[float]:
    f = fl.features()
    return [float(f[name]) for name in feature_order]
