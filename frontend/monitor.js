"use strict";
// LensNet monitor (live capture and replay). Every value shown comes from the local server's API; nothing
// is invented. A flow row is keyed by the backend's flow_id within one session (session_id): a live
// monitoring session or one replay run. The page shows one view at a time:
//  * live:   open flows from /api/live/flows; completed flows and their gate / S69 results from
//            /api/events?session=<live session id>;
//  * replay: the latest replay run's records from /api/events?session=<replay run id>.
// Rows, alerts and counters from other sessions (or the other view) are never shown or mixed.

const $ = (id) => document.getElementById(id);
const LBL = window.LensNetLabels;          // frontend/labels.js (pure wording logic, unit-tested in Node)
const MAX_ROWS_RENDERED = 600;
const MAX_ROWS_KEPT = 10000;
const S = {
  serverId: null, sessionId: null, lastEvent: 0, lastAlert: 0, flows: new Map(), alerts: [],
  online: null, startError: null, filter: "all", search: "", sort: { key: "flow_start_us", dir: -1 },
  selected: null, detailCache: new Map(), detailFor: null, live: null, classifyOn: true,
  view: "live", replay: null, sources: [], autoView: true,
};

// ----------------------------------------------------------- vocabulary --
const SERVICES = { 20: "FTP data", 21: "FTP", 22: "SSH", 23: "Telnet", 25: "Email (SMTP)", 53: "DNS (name lookup)",
  67: "DHCP", 68: "DHCP", 80: "Web (HTTP)", 110: "Email (POP3)", 123: "Time (NTP)", 137: "Windows names",
  138: "Windows browsing", 139: "Windows file sharing", 143: "Email (IMAP)", 443: "Secure web (HTTPS)",
  445: "Windows file sharing", 993: "Email (IMAPS)", 1900: "Device discovery (SSDP)", 3389: "Remote desktop",
  5353: "Local discovery (mDNS)", 5355: "Local names (LLMNR)", 8080: "Web (alt. port)", 8443: "Secure web (alt.)" };

// Tooltips: what it is, where it comes from, why it matters.
const TIPS = {
  server: "Connection to the LensNet server on this computer (127.0.0.1). All numbers on this page are read from it every second.",
  s69: "S69 is LensNet's active AI model: a gradient-boosted tree classifier trained on the CICIDS2017 lab dataset. It assigns each completed flow to BENIGN or one of six attack classes (DoS, DDoS, PortScan, BruteForce, WebAttack, Bot).",
  live_capture: "Whether LensNet is currently reading this computer's network traffic. It runs only between Start and Stop, and needs Administrator rights on Windows.",
  packet_capture: "Packets read from the selected network adapter by Windows' built-in raw socket. Only headers (addresses, ports, sizes, flags) are decoded; no payload is stored.",
  flow_extraction: "Packets are grouped into flows (connections). A flow ends at its first TCP FIN or 120 s after it started (CICFlowMeter's rules, used for S69's training data). Live monitoring also ends a TCP flow 2 s after a reset (RST) and a UDP flow after 10 s of silence, so results appear sooner; flows still open at Stop are ended then. These rules change only when a flow ends, never how its measurements are calculated.",
  classification: "Each completed flow is first checked for compatibility with S69's inputs. Only flows that pass are given to S69, which returns a prediction: its most likely class and a confidence. A prediction is not proof.",
  alert_generation: "An attack alert is raised only when S69's predicted class for a flow is an attack class. An alert is a model prediction to investigate, not a confirmed attack. BENIGN, rejected, insufficient-data and not-evaluated flows never raise alerts.",
  m_packets: "Total packets captured in this monitoring session. Many packets make up one flow, so this number is always much larger than the flow counts.",
  m_active: "Flows currently open: still exchanging packets and not yet complete. They are not classified until they finish.",
  m_done: "Flows that have ended (TCP FIN, TCP reset + 2 s, UDP silent 10 s, 120 s maximum, or monitoring stopped) and have been passed to the compatibility check.",
  m_classified: "AI Classified: completed flows that S69 actually produced a prediction for (BENIGN or an attack class). Insufficient-data, rejected and not-evaluated flows are not included.",
  m_alerts: "Number of flows in this session for which S69 predicted a known attack class. These are model predictions, not confirmed attacks. Click an alert to investigate its flow.",
  m_time: "How long the current (or last) monitoring session has been running.",
  m_last: "Time the most recent packet arrived. If this stops changing while monitoring, the network is idle or the wrong adapter is selected.",
  flow: "A flow (connection) is every packet between the same two programs: same addresses, ports and protocol, in both directions. S69 judges flows, not individual packets.",
  flow_id: "LensNet's identifier for this flow within the current monitoring session (F1, F2, …). It stays the same from the moment the flow opens until it is classified.",
  src_ip: "Address of the side that sent the flow's first packet. Addresses inside your own network are replaced by short codes for privacy (\"This computer\", \"Local device …\").",
  dst_ip: "Address of the side that received the flow's first packet. Internet addresses are shown as they are.",
  src_port: "Port number used by the sending program. Usually a random high number chosen by your computer.",
  dst_port: "Port number of the receiving service; it often identifies the service, e.g. 443 = secure web (HTTPS), 53 = DNS.",
  protocol: "Transport protocol. TCP is used for websites and most connections; UDP for quick messages such as DNS lookups. S69 only handles IPv4 TCP and UDP.",
  duration: "Time from the flow's first packet to its last packet. For open flows: how long it has been open so far.",
  fwd_packets: "Packets sent in the forward direction: from the side that started the flow to the other side.",
  bwd_packets: "Packets sent in the backward direction: replies from the destination back to the side that started the flow.",
  status: "Active: still open. Finishing: ended and about to be processed (normally well under a second). Completed: processed by the compatibility check and, if it passed, by S69. The small text shows why the flow ended.",
  prediction: "S69's prediction for this flow, or why no prediction was made. Colours: green BENIGN, red predicted attack class, amber rejected (outside training range), grey insufficient data / rejected / not evaluated. A prediction is not proof of malicious activity.",
  confidence: "S69's probability for the class it predicted (0–100 %). Shown only for AI Classified flows. High confidence is not proof: S69 has not been validated on this network.",
  benign: "BENIGN: S69's most likely class for this flow is normal traffic.",
  attack: "Predicted attack class: S69's most likely class is one of its six known attack classes (DoS, DDoS, PortScan, BruteForce, WebAttack, Bot). This raises an alert. It is a model prediction, not proof of malicious activity and not a confirmed incident.",
  unknown: "REJECTED — OUTSIDE TRAINING RANGE: at least one measurement of this flow is outside the range S69 saw in training, so S69 is not asked. This is a range check, not detection of a new kind of attack. It is not counted as BENIGN or as an attack.",
  incomplete: "INSUFFICIENT DATA: the flow has only one packet. It is kept and shown, but every flow in S69's training data has at least two packets, so S69 is not asked: a prediction would not be reliable. FRAGMENT marks a lone packet that arrived just after a connection closed (part of that closed connection, not a new one).",
  incompatible: "REJECTED — NOT SUPPORTED / INVALID VALUES: the flow is outside S69's input scope (for example IPv6, not TCP/UDP, missing or impossible values), so S69 is not asked.",
  pending: "PENDING (Not Evaluated yet): the flow is still open, or has just ended and is about to be processed. It has not been classified yet. Open TCP connections without FIN or reset are classified 120 s after they started (CICFlowMeter's rule).",
  unfinished: "NOT COMPLETED: shown only for sessions recorded by an older LensNet version. Flows still open at Stop are now ended and processed.",
  latency: "Processing delay: time from a flow's last packet to its result (median, with the slowest 5 % in brackets). It includes waiting for the flow to end, which is why open connections take longer. The page refreshes once a second on top of this.",
  eligibility: "Whether S69 produced a prediction: AI Classified (a prediction was made; not proof), Insufficient Data (one packet), Rejected (outside training range, not supported, or invalid values), or Not Evaluated (still open, or AI off). Hover a value for details.",
  backlog: "Finished connections that were NOT checked because the AI step fell too far behind (more than 100,000 waiting). Normally 0. If it is not 0, results are incomplete; the number is shown so the gap is never hidden.",
  splits: "Connections LensNet ended early (2 s after a TCP reset, or a UDP connection silent for 10 s) that then carried on. The original lab tool (CICFlowMeter) would have kept each as one connection, so these measurements differ from the training data. Normally small.",
  source: "Where the flows on this page come from: LIVE CAPTURE (this computer's network adapter), RECORDED DATASET REPLAY (CICIDS2017 flow records, no packets) or PCAP REPLAY (flows extracted from a saved capture file). Live and replay results are stored and counted separately.",
  monitored: "NOT EVALUATED (AI off): live AI classification is switched off on this server (--no-live-classify). The flow passed the compatibility check but was not given to S69.",
  replay_source: "Recorded dataset: CICIDS2017 flow records (validation partition, never used for training), with the dataset's own lab label shown for comparison. PCAP: flows LensNet extracts from a capture file in data/pcap/. Replay uses the existing replay path: S69 scores every flow except those with impossible values; the live compatibility gate is not applied.",
  lab_label: "Label given by the CICIDS2017 dataset to this recorded flow. Shown only for comparison: S69 never sees it.",
  compat: "Feature compatibility: before S69 sees a flow, LensNet checks it has 77 numeric features in S69's order, no missing or impossible values, is IPv4 TCP/UDP, and that every value lies within the range seen in training.",
  alerts: "Alerts raised in this session or replay run from S69 attack predictions. Each is a model prediction to investigate, not proof of malicious activity. Click one to open its flow.",
  explanation: "How S69 responds when each feature, one at a time, is replaced by the typical value of benign training flows. A large drop means that feature pushed S69 towards its prediction. It ignores interactions between features and is not causal.",
};

// Plain-language descriptions of S69's input features (what the measurement is, not why S69 decided).
const FEATURE_TEXT = {
  "Destination Port": "Port of the receiving service (e.g. 443 = HTTPS).",
  "Flow Duration": "Time from the first to the last packet of the flow (microseconds).",
  "Total Fwd Packets": "Packets sent by the side that started the flow.",
  "Total Backward Packets": "Packets sent back by the destination.",
  "Total Length of Fwd Packets": "Bytes of data sent by the side that started the flow.",
  "Total Length of Bwd Packets": "Bytes of data sent back by the destination.",
  "Flow Bytes/s": "Data rate of the whole flow: bytes per second.",
  "Flow Packets/s": "Packet rate of the whole flow: packets per second.",
  "Down/Up Ratio": "Packets received back divided by packets sent.",
  "Init_Win_bytes_forward": "TCP receive window announced in the first packet from the initiator (how much data it is ready to accept).",
  "Init_Win_bytes_backward": "TCP receive window announced in the first reply from the destination.",
  "act_data_pkt_fwd": "Forward packets that carried at least one byte of data.",
  "min_seg_size_forward": "Smallest TCP/UDP header size seen in the forward direction.",
  "Average Packet Size": "Average size of a packet in this flow.",
  "Avg Fwd Segment Size": "Average data per forward packet.",
  "Avg Bwd Segment Size": "Average data per backward packet.",
  "Fwd Header Length": "Total bytes of transport headers in forward packets.",
  "Bwd Header Length": "Total bytes of transport headers in backward packets.",
};
function featureText(name) {
  if (FEATURE_TEXT[name]) return FEATURE_TEXT[name];
  const dir = /^Fwd|Fwd /.test(name) ? " sent by the initiator" : /^Bwd|Bwd /.test(name) ? " sent back by the destination" : "";
  const stat = / Mean$/.test(name) ? "Average" : / Std$/.test(name) ? "Spread (standard deviation) of" : / Max$/.test(name) ? "Largest" :
    / Min$/.test(name) ? "Smallest" : / Total$/.test(name) ? "Total of" : / Variance$/.test(name) ? "Variance of" : "";
  if (/IAT/.test(name)) return `${stat || "Measure of"} inter-arrival time: the gap between consecutive packets${dir} (microseconds).`.replace(/^\w/, (c) => c.toUpperCase());
  if (/Packet Length/.test(name)) return `${stat || "Measure of"} packet size${dir} (bytes).`;
  if (/Flag Count/.test(name)) return `Number of packets with the TCP ${name.split(" ")[0]} flag set (TCP control signals such as start, finish, reset).`;
  if (/PSH Flags|URG Flags/.test(name)) return `Packets${dir} with the TCP ${name.includes("PSH") ? "PSH (push data now)" : "URG (urgent)"} flag.`;
  if (/Packets\/s/.test(name)) return `Packets per second${dir}.`;
  if (/^Active/.test(name)) return `${stat || "Measure of"} time the flow was active (sending) before going idle (microseconds).`;
  if (/^Idle/.test(name)) return `${stat || "Measure of"} time the flow was idle between bursts of activity (microseconds).`;
  if (/^Subflow/.test(name)) return `${name.includes("Bytes") ? "Bytes" : "Packets"}${dir} (LensNet's extractor uses the flow totals here).`;
  if (/Bulk/.test(name)) return "Bulk-transfer measure (always 0 in LensNet's live extractor).";
  return "Flow measurement computed by LensNet's CICFlowMeter-style extractor.";
}
const KEY_FEATURES = ["Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
  "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Mean", "Flow IAT Mean",
  "Flow Bytes/s", "Init_Win_bytes_forward"];

// ------------------------------------------------------------------ utils --
async function api(path, opts) {
  const r = await fetch(path, Object.assign({ cache: "no-store" }, opts));
  const body = await r.json().catch(() => ({}));
  if (!r.ok) { const e = new Error(body.error || r.statusText); e.status = r.status; throw e; }
  return body;
}
const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v; else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c != null) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}
const tipIcon = (key, text) => el("span", { class: "i", "data-tip": text || TIPS[key] || "" });
const fmt = (n) => (n ?? 0).toLocaleString();
const pct = (p) => (p == null ? "—" : (100 * p).toFixed(1) + "%");
const clock = (s) => { s = Math.floor(s || 0); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = s % 60;
  return (h ? h + ":" + String(m).padStart(2, "0") : m) + ":" + String(x).padStart(2, "0"); };
const secs = (s) => (s == null ? "—" : s < 1 ? (s * 1000).toFixed(0) + " ms" : s < 60 ? s.toFixed(1) + " s" : clock(s));
const usTime = (us) => (us ? new Date(us / 1000).toLocaleTimeString([], { hour12: false }) : "—");
function fmtNum(v) {
  if (v == null) return "—";
  if (typeof v === "string") return v === "inf" ? "∞" : v === "-inf" ? "−∞" : v;
  if (Number.isNaN(v)) return "—";
  return Math.abs(v) >= 1000 ? Math.round(v).toLocaleString() : (+v.toFixed(3)).toString();
}
function who(a) {
  if (!a) return "—";
  if (a === "this-computer") return "This computer";
  if (a.startsWith("lan-")) return "Local device " + a.slice(4);
  if (a.startsWith("multicast-")) return "Local group " + a.slice(10);
  return a;
}
const service = (sport, dport) => SERVICES[dport] || SERVICES[sport] || null;

const isReplay = (f) => !!(f && f.event && f.event.provenance && f.event.provenance !== "live");
const isRecorded = (f) => !!(f && f.event && f.event.provenance === "recorded");
// Short description of a flow's endpoints, for alerts and search; recorded dataset rows have no addresses.
function flowText(a) {
  if (a.provenance === "recorded") return `F${a.flow_id} · dataset row ${a.source_row} · port ${a.dport ?? "?"}${a.lab_label ? " · lab label: " + a.lab_label : ""}`;
  return `F${a.flow_id} · ${who(a.src)}:${a.sport ?? "—"} → ${who(a.dst)}:${a.dport ?? "—"} ${a.proto || ""}`;
}

// ------------------------------------------------- outcome -> label/colour --
// Visual convention only; the underlying value is always the backend's outcome / predicted_class.
function verdict(f) {
  const e = f.event;
  if (!e) {
    if (f.state === "unfinished") return { label: "NOT COMPLETED", cls: "muted", group: "noclass", tip: "unfinished" };
    return { label: "PENDING", cls: "pending", group: "pending", tip: "pending" };
  }
  switch (e.outcome) {
    case "benign": return { label: "BENIGN", cls: "benign", group: "benign", tip: "benign" };
    case "known_attack": return { label: e.predicted_class, cls: "attack", group: "attack", tip: "attack" };
    case "unknown": return { label: "OUTSIDE TRAINING RANGE", cls: "unknown", group: "unknown", tip: "unknown" };
    case "incomplete": return { label: e.post_close_tail ? "FRAGMENT (after close)" : "INSUFFICIENT DATA", cls: "muted", group: "noclass", tip: "incomplete" };
    case "incompatible": return { label: "REJECTED: NOT SUPPORTED", cls: "muted", group: "noclass", tip: "incompatible" };
    case "invalid": return { label: "REJECTED: INVALID VALUES", cls: "muted", group: "noclass", tip: "incompatible" };
    case "monitored": return { label: "NOT EVALUATED (AI off)", cls: "muted", group: "noclass", tip: "monitored" };
    default: return { label: String(e.outcome).toUpperCase(), cls: "muted", group: "noclass", tip: null };
  }
}
function statusOf(f) {
  if (f.event) return "Completed";
  return { open: "Active", finishing: "Finishing", unfinished: "Not completed" }[f.state] || "Active";
}
const END_REASONS = { fin: "TCP FIN", rst: "TCP reset", idle: "idle 10 s", post_close_idle: "after close", max_duration: "120 s limit",
  capture_stopped: "monitoring stopped", end_of_file: "end of file" };
const endReason = (f) => (f.event && f.event.end_reason ? END_REASONS[f.event.end_reason] || f.event.end_reason : null);
const durationOf = (f) => (f.event ? f.event.duration_s ?? (f.event.flow_end_us && f.event.flow_start_us
  ? (f.event.flow_end_us - f.event.flow_start_us) / 1e6 : null) : f.open_for_s);

// ------------------------------------------------------------------ setup --
async function loadOptions() {
  const o = await api("/api/live/options");
  $("iface").replaceChildren(...(o.interfaces.length
    ? o.interfaces.map((i) => el("option", { value: String(i.id) }, i.label + (i.id === 0 ? " — main connection" : "")))
    : [el("option", { value: "", disabled: "" }, "No network adapter found")]));
  $("rights").textContent = o.admin ? "" : "This server is NOT running as Administrator, so Windows will refuse live capture. " +
    "Close it and start it again from PowerShell opened with 'Run as administrator'.";
  $("rights").className = o.admin ? "note" : "note bad";
  S.classifyOn = o.classify;
  api("/api/health").then((h) => { $("modelName").textContent = h.model_version; }).catch(() => {});
  loadSources().catch(() => {});
}
async function loadSources() {
  const info = await api("/api/info");
  S.sources = info.sources || [];
  const keep = $("replaySource").value;
  const opt = (s) => el("option", { value: s.id }, s.kind === "recorded"
    ? `Recorded dataset — ${s.name} (${fmt(s.flows)} flows)` : `PCAP file — ${s.name}`);
  const rec = S.sources.filter((s) => s.kind === "recorded"), pc = S.sources.filter((s) => s.kind === "pcap");
  $("replaySource").replaceChildren(
    ...(rec.length ? [el("optgroup", { label: "RECORDED DATASET REPLAY (CICIDS2017 flow records)" }, ...rec.map(opt))] : []),
    ...(pc.length ? [el("optgroup", { label: "PCAP REPLAY (files in data/pcap)" }, ...pc.map(opt))]
      : [el("optgroup", { label: "PCAP REPLAY: no files in data/pcap" })]));
  if (keep && S.sources.some((s) => s.id === keep)) $("replaySource").value = keep;
  else { const w = rec.find((s) => s.name.startsWith("Wednesday")); if (w) $("replaySource").value = w.id; }
  fillStartAt();
}
function fillStartAt() {
  const s = S.sources.find((x) => x.id === $("replaySource").value);
  const opts = [el("option", { value: s && s.kind === "recorded" ? String(s.first_row) : "0" }, "the beginning")];
  if (s && s.jump_points) for (const [cls, row] of Object.entries(s.jump_points))
    opts.push(el("option", { value: String(row) }, `first ${cls} flow (dataset row ${fmt(row)})`));
  $("replayStart").replaceChildren(...opts);
  $("replayStart").disabled = !s || s.kind !== "recorded";
  $("replayInfo").textContent = !s ? "" : s.kind === "recorded"
    ? "Recorded dataset replay: CICIDS2017 flow records with the dataset's own measurements. No packets are replayed; lab labels are shown for comparison only."
    : "PCAP replay: flows are extracted from the saved file; their measurements approximate CICFlowMeter.";
}

// ----------------------------------------------------------------- polling --
async function poll() {
  try {
    const st = await api("/api/status");
    if (S.serverId && st.server_id !== S.serverId) resetLocal();          // server restarted: ids start again
    S.serverId = st.server_id;
    setOnline(true);
    S.live = st.live;
    S.replay = st.replay_session;
    S.classifyOn = st.live_classify;
    if (S.autoView) {                                                    // first load: open the view that is busy
      S.autoView = false;
      const r = st.replay || {};
      if ((r.state === "running" || r.state === "stopping") && !(r.source || "").startsWith("live:")) setView("replay");
    }
    const sid = S.view === "live" ? (st.live ? st.live.session_id : null) : (S.replay ? S.replay.session_id : null);
    if (sid !== S.sessionId) { resetLocal(); S.sessionId = sid; }        // new session/run: never show earlier results
    if (sid) await (S.view === "live" ? syncFlows(sid) : syncEvents(sid));
    render(st);
  } catch (e) {
    setOnline(false);
    banner("offline", "Cannot reach the LensNet server", "The server is not running or was closed. Start it again (see docs/USER_GUIDE.md); this page reconnects by itself.");
  }
  setTimeout(poll, 1000);
}

async function syncFlows(sid) {
  const snap = await api("/api/live/flows?limit=2000");
  if (snap.session_id !== sid) return;
  const seen = new Set();
  for (const a of (sid === S.clearedSid ? [] : snap.active)) {      // after Clear, the stopped session's leftovers stay hidden
    seen.add(a.flow_id);
    const f = S.flows.get(a.flow_id);
    if (f && f.event) continue;                                     // already completed: keep the real result
    S.flows.set(a.flow_id, Object.assign(f || {}, a));
  }
  for (const f of S.flows.values())                                 // left the open list, result not here yet
    if (!f.event && !seen.has(f.flow_id) && f.state === "open") f.state = "finishing";
  await syncEvents(sid);
}

// Completed flows with their real gate / S69 results for one session or replay run, paged so none is skipped.
async function syncEvents(sid) {
  for (let i = 0; i < 20; i++) {
    const ev = await api(`/api/events?session=${encodeURIComponent(sid)}&limit=500&after=${S.lastEvent}`);
    for (const e of ev) {
      const f = S.flows.get(e.flow_id) || {};
      S.flows.set(e.flow_id, Object.assign(f, {
        flow_id: e.flow_id, session_id: e.session_id, src: e.src, dst: e.dst, sport: e.sport, dport: e.dport,
        proto: e.proto, ip_version: e.ip_version, packets: e.packets, fwd_packets: e.fwd_packets, bwd_packets: e.bwd_packets,
        data_bytes: e.data_bytes, fwd_bytes: e.fwd_bytes, bwd_bytes: e.bwd_bytes, flow_start_us: e.flow_start_us ?? e.start_us,
        state: "completed", event: e }));
    }
    if (ev.length) S.lastEvent = ev[ev.length - 1].id;
    if (ev.length < 500) break;
  }
  const al = await api(`/api/alerts?session=${encodeURIComponent(sid)}&limit=500&after=${S.lastAlert}`);
  if (al.length) { S.lastAlert = al[al.length - 1].alert_id; S.alerts = S.alerts.concat(al).slice(-500); }
  if (S.flows.size > MAX_ROWS_KEPT) {                              // memory bound: drop the oldest completed rows
    const old = [...S.flows.values()].filter((f) => f.event).sort((a, b) => a.flow_id - b.flow_id);
    for (const f of old.slice(0, S.flows.size - MAX_ROWS_KEPT)) if (f.flow_id !== S.selected) S.flows.delete(f.flow_id);
  }
}

function resetLocal() {
  S.lastEvent = 0; S.lastAlert = 0; S.flows = new Map(); S.alerts = []; S.detailCache = new Map();
  S.selected = null; S.detailFor = null; $("drawer").hidden = true;
}
function setOnline(ok) {
  if (ok === S.online) return;
  S.online = ok;
  $("conn").textContent = ok ? "connected" : "offline";
  $("conn").className = "tag " + (ok ? "ok" : "bad");
  if (ok) loadOptions().catch(() => {});
}
function banner(kind, title, text) {
  $("banner").className = "banner " + kind;
  $("bannerTitle").textContent = title;
  $("bannerText").textContent = text;
}
const TITLES = { waiting: "Capture started — no packets yet", receiving: "Monitoring: receiving packets",
  silent: "Monitoring: no new packets", no_packets: "Problem: no packets received", error: "Capture error",
  stopped: "Monitoring stopped", stopping: "Stopping — finishing open connections…", starting: "Starting…" };

// ------------------------------------------------------------------ render --
function render(st) {
  const ph = LBL.sessionPhase(st).phase;
  const busy = (st.replay || {}).state === "running" || (st.replay || {}).state === "stopping";
  $("replayStartBtn").disabled = busy || ph === "capturing" || ph === "starting" || ph === "stopping";
  $("replayStopBtn").disabled = !(ph === "replay" && st.replay.state === "running");
  $("clearBtn").disabled = busy;
  if (S.view === "replay") renderReplay(st, ph); else renderLive(st);
  renderFlows();
  renderAlerts();
  refreshDrawer();
}

function stageTitles(titles) {
  ["p1", "p2", "p3", "p4", "p5"].forEach((id, i) => { $(id).querySelector(".st-title").textContent = titles[i]; });
}

function renderReplay(st, ph) {
  const rs = S.replay;
  const src = rs ? LBL.sourceLabel(rs.kind, rs.name) : null;
  $("viewSource").textContent = src ? src.text : "REPLAY — no run yet";
  $("viewSource").className = "srcbadge " + (rs ? rs.kind : "");
  $("viewSource").title = src ? src.tip : "";
  $("srcTag").textContent = src ? src.text : "none";
  $("srcTag").className = "tag";
  const liveBusy = ph === "capturing" || ph === "starting" || ph === "stopping";
  if (S.startError) banner("error", "Could not start the replay", S.startError);
  else if (liveBusy) banner("starting", "Live monitoring is running", "Switch to Live capture to follow it. A replay can start once monitoring is stopped. Results of the last replay run stay below.");
  else if (!rs) banner("idle", "No replay run yet", "Choose a recorded dataset day or a PCAP file and press Start replay. Replay results are kept separate from live capture.");
  else {
    // a PCAP's flow count is unknown until it is read (its "total" is only the flow limit), so it is not shown
    const done = `${fmt(rs.processed || 0)}${rs.total && rs.kind === "recorded" ? " of " + fmt(rs.total) : ""} flows replayed`;
    const t = { running: "Replay running", stopping: "Replay stopping…", finished: "Replay finished", stopped: "Replay stopped", error: "Replay error" }[rs.state] || "Replay";
    banner(rs.state === "running" ? "receiving" : rs.state === "error" ? "error" : rs.state === "stopping" ? "stopping" : "stopped",
      `${t} — ${src.badge}`, rs.state === "error" ? rs.error : `${done} from ${rs.name}. These results belong to this replay run only; live capture is counted separately.`);
  }
  const o = (rs && rs.outcomes) || {};
  stageTitles(["Replay source", rs && rs.kind === "pcap" ? "Packets from file" : "Packets", "Flows replayed", "AI classified", "Alerts (predicted)"]);
  stage("p1", rs && rs.state === "running", rs ? rs.state : "none");
  stage("p2", rs && rs.kind === "pcap", rs ? (rs.kind === "pcap" ? "read from file" : "none (flow records)") : "—");
  stage("p3", rs && rs.flows > 0, fmt(rs ? rs.flows : 0) + " flows");
  stage("p4", rs && rs.classified > 0, fmt(rs ? rs.classified : 0) + " classified");
  stage("p5", rs && rs.alerts > 0, fmt(rs ? rs.alerts : 0) + " alerts", rs && rs.alerts > 0 ? "alarm" : "");
  const la = rs && rs.lab_agreement;
  $("aiNote").textContent = !rs ? "" :
    `Of ${fmt(rs.flows)} replayed flows: ${fmt(o.benign || 0)} predicted BENIGN, ${fmt(o.known_attack || 0)} predicted attack, ` +
    `${fmt(o.invalid || 0)} rejected (invalid values). Replay applies S69 to every flow except those with impossible values; the live compatibility gate is not used. ` +
    (la && la.flows_with_lab_label ? `Prediction matches the dataset's lab class for ${fmt(la.agree)} of ${fmt(la.flows_with_lab_label)} AI Classified flows (lab data, not this network). ` : "") +
    "Predictions are not proof of malicious activity.";
  const na = "n/a";
  $("c_packets").textContent = na;
  $("c_active").textContent = na;
  $("c_done").textContent = fmt(rs ? rs.flows : 0);
  $("c_classified").textContent = fmt(rs ? rs.classified : 0);
  $("c_alerts").textContent = fmt(rs ? rs.alerts : 0);
  const t0 = rs && rs.started_at ? Date.parse(rs.started_at) : null, t1 = rs && rs.finished_at ? Date.parse(rs.finished_at) : Date.now();
  $("c_time").textContent = t0 ? clock((t1 - t0) / 1000) : "0:00";
  $("c_latency").textContent = na;
  for (const id of ["c_backlog", "c_splits"]) { $(id).textContent = na; $(id).parentElement.className = "metric"; $(id).title = "Live capture only"; }
  $("c_last").textContent = na;
}

function renderLive(st) {
  const r = st.replay, l = st.live;
  const ph = LBL.sessionPhase(st).phase;
  const liveRunning = ph === "capturing" || ph === "starting" || ph === "stopping";
  const otherRunning = ph === "replay";
  S.liveRunning = liveRunning;
  $("startBtn").disabled = liveRunning || otherRunning;
  $("stopBtn").disabled = !(ph === "capturing" || ph === "starting");      // not while already stopping
  $("stopBtn").textContent = ph === "stopping" ? "■ Stopping…" : "■ Stop Monitoring";
  $("clearBtn").disabled = liveRunning || otherRunning;
  $("viewSource").textContent = "LIVE CAPTURE";
  $("viewSource").className = "srcbadge live";
  $("viewSource").title = LBL.sourceLabel("live").tip;
  stageTitles(["Live capture", "Packet capture", "Flow extraction", "Classification", "Alert generation"]);

  if (S.startError) banner("error", "Could not start monitoring", S.startError);
  else if (otherRunning) banner("starting", "A replay is running", "Switch to Replay to follow it, or stop it there before starting live monitoring.");
  else if (!l) banner("idle", "Monitoring is off", "Press Start Monitoring to watch this computer's network traffic.");
  else if (r.state === "error" && r.error) banner("error", "Capture error", r.error);
  else if (ph === "stopping" && l.health !== "error") banner("stopping", TITLES.stopping, l.health === "stopping" ? l.message
    : "Capture is closed; the connections that were still open are being finished and checked.");
  else banner(l.health, TITLES[l.health] || l.health, l.message);

  $("aiState").textContent = st.live_classify ? "ON — S69 scores compatible completed flows" : "OFF (--no-live-classify)";
  $("aiState").className = "small " + (st.live_classify ? "ok" : "warn");

  // per-session counts, from the outcomes the backend actually recorded for this session
  const o = (l && l.outcomes) || {};
  const classified = l ? l.classified || 0 : 0;
  const processed = l ? l.flows_processed || 0 : 0;
  const alerts = l ? l.alerts || 0 : 0;
  stage("p1", l && l.state === "capturing", l ? ({ capturing: "running", stopping: "stopping…", stopped: "stopped" }[l.state] || l.state) : "off");
  stage("p2", l && l.packets > 0, fmt(l ? l.packets : 0) + " packets");
  stage("p3", l && l.flows_emitted > 0, fmt(l ? l.flows_emitted : 0) + " completed flows");
  stage("p4", classified > 0, st.live_classify ? fmt(classified) + " AI classified" : "AI off");
  stage("p5", alerts > 0, fmt(alerts) + " alerts", alerts > 0 ? "alarm" : "");
  $("aiNote").textContent = !l ? "" : st.live_classify
    ? `Of ${fmt(processed)} completed flows in this session: ${fmt(o.benign || 0)} predicted BENIGN, ${fmt(o.known_attack || 0)} predicted attack, ` +
      `${fmt(o.incomplete || 0)} insufficient data (1 packet), ${fmt(o.unknown || 0)} rejected (outside training range), ` +
      `${fmt((o.incompatible || 0) + (o.invalid || 0))} rejected (not supported / invalid)` +
      (o.monitored ? `, ${fmt(o.monitored)} not evaluated` : "") + ". Flows without a prediction are never counted as BENIGN. Predictions are not proof of malicious activity."
    : "AI classification was switched off when the server started (--no-live-classify): flows are recorded but not classified.";

  $("c_packets").textContent = fmt(l ? l.packets : 0);
  $("c_active").textContent = fmt(l && l.state === "capturing" ? l.active_flows : 0);
  $("c_done").textContent = fmt(l ? l.flows_emitted : 0);
  $("c_classified").textContent = fmt(classified);
  $("c_alerts").textContent = fmt(alerts);
  $("c_time").textContent = clock(l ? l.duration_s : 0);
  const lat = l && l.latency && l.latency.last_packet_to_result;
  $("c_latency").textContent = lat ? `${secs(lat.median_s)} (${secs(lat.p95_s)})` : "—";
  $("srcTag").textContent = l ? ({ capturing: "LIVE CAPTURE — this computer", stopping: "LIVE CAPTURE (stopping)" }[l.state] || "LIVE CAPTURE (stopped)")
    : otherRunning ? "Replay running (see Replay view)" : "none";
  $("srcTag").className = "tag " + (l && l.state === "capturing" ? "ok" : "");
  const integ = LBL.integrityNotes(l);
  $("c_backlog").textContent = fmt(integ.dropped);
  $("c_backlog").parentElement.className = "metric" + (integ.dropped ? " warnm" : "");
  $("c_backlog").title = integ.droppedText;
  $("c_splits").textContent = fmt(integ.splits);
  $("c_splits").parentElement.className = "metric" + (integ.splits ? " notem" : "");
  $("c_splits").title = integ.splitsText;
  $("c_last").textContent = l && l.last_packet_us ? usTime(l.last_packet_us) + (liveRunning ? ` (${secs(l.seconds_since_last_packet)} ago)` : "") : "none yet";
}
function stage(id, done, value, extra = "") { $(id).className = "stage " + (done ? "done " : "off ") + extra; $(id + "v").textContent = value; }

function matches(f) {
  const v = verdict(f), st = statusOf(f);
  switch (S.filter) {
    case "benign": if (v.group !== "benign") return false; break;
    case "attack": if (v.group !== "attack") return false; break;
    case "unknown": if (v.group !== "unknown") return false; break;
    case "noclass": if (v.group !== "noclass") return false; break;
    case "active": if (st === "Completed" || st === "Not completed") return false; break;
    case "completed": if (st !== "Completed") return false; break;
  }
  if (!S.search) return true;
  const q = S.search;
  const ev = f.event || {};
  const hay = [`f${f.flow_id}`, String(f.flow_id), f.src, f.dst, who(f.src), who(f.dst), String(f.sport), String(f.dport), f.proto,
    service(f.sport, f.dport) || "", v.label, ev.lab_label || "", ev.source_row != null ? "row " + ev.source_row : ""].join(" ").toLowerCase();
  return q.split(/\s+/).every((t) => hay.includes(t));
}
function sortVal(f, key) {
  switch (key) {
    case "duration": return durationOf(f) ?? -1;
    case "status": return statusOf(f);
    case "label": return verdict(f).label;
    case "eligibility": return LBL.eligibilityOf(f).label;
    case "confidence": return f.event && f.event.confidence != null ? f.event.confidence : -1;
    default: return f[key] ?? "";
  }
}
function renderFlows() {
  const all = [...S.flows.values()];
  const rows = all.filter(matches);
  const { key, dir } = S.sort;
  rows.sort((a, b) => { const x = sortVal(a, key), y = sortVal(b, key); return (x < y ? -1 : x > y ? 1 : 0) * dir || (b.flow_id - a.flow_id); });
  const shown = rows.slice(0, MAX_ROWS_RENDERED);
  $("flowCount").textContent = `${fmt(rows.length)} shown of ${fmt(all.length)} flows`;
  const tbody = $("flowTable").tBodies[0];
  if (!shown.length) {
    const msg = !S.sessionId ? (S.view === "replay" ? "No replay run yet. Choose a source and press Start replay." : "No monitoring session yet. Press Start Monitoring.")
      : all.length ? "No flows match the current filter or search."
      : S.view === "replay" ? "No flows in this replay run (yet, or they were cleared)."
      : S.liveRunning ? "Waiting for flows… open a website to create traffic." : "No flows were recorded in this session.";
    tbody.replaceChildren(el("tr", {}, el("td", { class: "empty", colspan: "13" }, msg)));
  } else {
    tbody.replaceChildren(...shown.map((f) => {
      const v = verdict(f), e = f.event, svc = service(f.sport, f.dport);
      return el("tr", { class: (f.flow_id === S.selected ? "sel " : "") + "row-" + v.cls, "data-id": String(f.flow_id), tabindex: "0" },
        el("td", { class: "mono" }, "F" + f.flow_id),
        el("td", { class: "mono" }, f.flow_start_us ? usTime(f.flow_start_us) : e && e.source_row != null ? "row " + e.source_row : "—"),
        el("td", {}, who(f.src)),
        el("td", { class: "mono" }, f.sport),
        el("td", {}, who(f.dst)),
        el("td", { class: "mono", title: svc || "" }, f.dport),
        el("td", {}, (f.proto || "—") + (f.ip_version === 6 ? "/v6" : "")),
        el("td", { class: "num" }, f.packets == null ? "—" : fmt(f.packets)),
        el("td", { class: "num" }, secs(durationOf(f))),
        el("td", {}, el("span", { class: "st st-" + statusOf(f).toLowerCase().replace(/\s/g, "-") }, statusOf(f)),
          endReason(f) ? el("small", { class: "endr" }, " · " + endReason(f)) : null),
        (() => { const g = LBL.eligibilityOf(f); return el("td", {}, el("span", { class: "elig elig-" + g.cls, title: g.tip }, g.label)); })(),
        el("td", {}, el("span", { class: "badge " + v.cls, title: e && e.reason ? e.reason : (v.group === "attack" || v.group === "benign") ? "Model prediction, not proof" : "" }, v.label),
          e && e.lab_label ? el("span", { class: "lab", title: TIPS.lab_label }, "lab label: " + e.lab_label) : null),
        el("td", { class: "num" }, e && e.confidence != null ? pct(e.confidence) : "—"));
    }));
  }
  $("tableNote").textContent = rows.length > MAX_ROWS_RENDERED
    ? `Showing the first ${MAX_ROWS_RENDERED} of ${fmt(rows.length)} matching flows. Narrow the filter or search to see others.` : "";
}
function renderAlerts() {
  const total = S.view === "replay" ? (S.replay && S.replay.alerts) || 0 : (S.live && S.live.alerts) || 0;
  $("alertCount").textContent = !S.alerts.length ? ""
    : total > S.alerts.length ? `(latest ${fmt(S.alerts.length)} of ${fmt(total)})` : `(${fmt(S.alerts.length)})`;
  const list = S.alerts.slice().reverse();
  $("alertList").replaceChildren(...(list.length ? list.map((a) => el("button", { class: "alert-item" + (a.flow_id === S.selected ? " sel" : ""),
    onclick: () => openFlow(a.flow_id) },
    el("div", { class: "a-top" }, el("span", { class: "badge attack" }, "Predicted: " + a.predicted_class), el("span", { class: "a-conf" }, pct(a.confidence)),
      el("span", { class: "a-time mono" }, new Date(a.time).toLocaleTimeString([], { hour12: false }))),
    el("div", { class: "a-flow" }, flowText(a))))
    : [el("p", { class: "empty" }, !S.sessionId ? (S.view === "replay" ? "No replay run yet." : "No monitoring session yet.")
      : S.view === "replay" ? "No attack alerts in this replay run. Alerts appear only when S69 predicts an attack class."
      : S.classifyOn ? "No attack alerts in this session. Alerts appear only when S69 predicts an attack class for a completed flow."
      : "No alerts: live AI classification is off.")]));
}

// ------------------------------------------------------ investigation panel --
function openFlow(id) {
  if (!S.flows.has(id)) return;
  S.selected = id; S.detailFor = null;
  $("drawer").hidden = false;
  document.body.classList.add("drawer-open");
  renderFlows(); renderAlerts(); refreshDrawer();
}
function closeDrawer() { S.selected = null; S.detailFor = null; $("drawer").hidden = true; document.body.classList.remove("drawer-open"); renderFlows(); renderAlerts(); }

async function refreshDrawer() {
  if (S.selected == null) return;
  const f = S.flows.get(S.selected);
  if (!f) return;
  const eid = f.event ? f.event.id : null;
  const key = `${S.selected}:${eid}:${f.state}:${f.packets}`;
  if (key === S.detailFor) return;                                 // nothing changed for this flow
  S.detailFor = key;
  let d = null, err = null;
  if (eid != null) {
    d = S.detailCache.get(eid);
    if (!d) {
      try { d = await api("/api/events/" + eid); S.detailCache.set(eid, d); }
      catch (e) { err = e.status === 404 ? "The full record has left the server's recent-results buffer (it keeps the latest 5,000 flows per source: live and replay)." : e.message; }
    }
  }
  if (S.selected !== f.flow_id) return;                            // user picked another flow meanwhile
  renderDrawer(f, d, err);
}

function kv(pairs) {
  return el("dl", { class: "kv" }, ...pairs.filter(Boolean).flatMap(([k, v, tipKey]) =>
    [el("dt", {}, k, tipKey ? tipIcon(tipKey) : null), el("dd", {}, v ?? "—")]));
}
function section(title, tipKey, ...body) { return el("section", { class: "d-sec" }, el("h3", {}, title, tipKey ? tipIcon(tipKey) : null), ...body); }

function renderDrawer(f, d, err) {
  const e = f.event, v = verdict(f), svc = service(f.sport, f.dport);
  $("dTitle").replaceChildren(`F${f.flow_id} `, el("span", { class: "badge " + v.cls }, v.group === "attack" ? "Predicted: " + v.label : v.label));
  const feats = d ? d.features : null;
  const startUs = f.flow_start_us, endUs = e ? e.flow_end_us : null;

  // A. connection (replayed records show what their source actually contains)
  const conn = isRecorded(f) ? section("Recorded dataset flow", "replay_source", kv([
    ["Source", LBL.sourceLabel("recorded").badge, "source"],
    ["Dataset file", e.source_file],
    ["Dataset row", fmt(e.source_row)],
    ["Destination port", `${e.dport ?? "—"}${svc ? "  (" + svc + ")" : ""}`, "dst_port"],
    ["Lab label (not used by the model)", e.lab_label || "—", "lab_label"],
    ["Origin", e.origin],
    ["Addresses, source port, packets", "not in the dataset's flow records"],
  ])) : section(isReplay(f) ? "Connection (from the PCAP file)" : "Connection", "flow", kv([
    isReplay(f) ? ["Source", LBL.sourceLabel("pcap", e.source_file).text, "source"] : null,
    ["Source", `${who(f.src)} : ${f.sport}`, "src_ip"],
    ["Destination", `${who(f.dst)} : ${f.dport}${svc ? "  (" + svc + ")" : ""}`, "dst_ip"],
    ["Protocol", `${f.proto} · IPv${f.ip_version || 4}`, "protocol"],
    ["Status", statusOf(f), "status"],
    ["Flow start", startUs ? new Date(startUs / 1000).toLocaleString() : "—"],
    endUs ? ["Flow end", new Date(endUs / 1000).toLocaleString()] : null,
    ["Duration", secs(durationOf(f)) + (e ? "" : " (so far)"), "duration"],
    ["Packets", f.packets == null ? "—" : fmt(f.packets)],
    e && e.end_reason ? ["Flow ended by", endReason(f), "flow_extraction"] : null,
    e && e.latency_s != null ? ["Processing delay", secs(e.latency_s) + " from last packet to result", "latency"] : null,
    e && e.tail_of ? ["Fragment of", `F${e.tail_of} (packet after that connection's FIN)`] : null,
    e && e.continuation_of ? ["Continues", `F${e.continuation_of} (ended early by an idle/reset rule; CICFlowMeter would have kept one flow)`] : null,
    f.fwd_packets != null ? ["Forward packets", `${fmt(f.fwd_packets)} packet${f.fwd_packets === 1 ? "" : "s"} · ${fmt(f.fwd_bytes)} bytes of data`, "fwd_packets"] : null,
    f.bwd_packets != null ? ["Backward packets", `${fmt(f.bwd_packets)} packet${f.bwd_packets === 1 ? "" : "s"} · ${fmt(f.bwd_bytes)} bytes of data`, "bwd_packets"] : null,
    e && e.tcp_flags_seen && Object.keys(e.tcp_flags_seen).length
      ? ["TCP flags seen", Object.entries(e.tcp_flags_seen).map(([k, n]) => `${k}×${n}`).join("  ")] : null,
  ]));

  const scored = !!e && (e.outcome === "benign" || e.outcome === "known_attack");
  const x = d && d.explanation && d.explanation.available ? d.explanation : null;

  // 1. Predicted classification and confidence
  let cls;
  if (!e) {
    cls = section("Prediction", "prediction", el("p", { class: "callout pending" },
      f.state === "unfinished"
        ? "Not classified. This flow was still open when monitoring stopped. S69 only scores completed flows (first TCP FIN, or 120 s after the first packet), so it was never sent to the model."
        : "Not classified yet. The flow is still open (or just finished and waiting for the next ~1 s batch). S69 scores a flow only once it is complete; this panel updates automatically."));
  } else {
    const alert = S.alerts.find((a) => a.event_id === e.id);
    cls = section(scored ? "1 · Prediction" : "Prediction", "prediction", kv([
      ["S69 prediction", scored ? el("span", { class: "badge " + v.cls }, scored && e.outcome === "benign" ? "BENIGN" : e.predicted_class) : "none (no prediction made)", "s69"],
      ["Confidence", scored ? el("span", {}, el("b", {}, pct(e.confidence)), el("span", { class: "conf-note" },
        " — how strongly S69 favours this class over its other 6 classes. It is not the chance that the connection is really safe or really an attack.")) : "—", "confidence"],
      ["Model eligibility", (() => { const g = LBL.eligibilityOf(f); return el("span", { class: "elig elig-" + g.cls }, g.label + " — " + g.tip); })(), "eligibility"],
      ["Attack alert", e.outcome === "known_attack" ? (alert || e.alert_id ? `yes — alert #${(alert && alert.alert_id) || e.alert_id}` : "yes") : "no", "alerts"],
    ]));
    if (scored) cls.append(el("p", { class: "fine" }, "This is the model's prediction, not proof of malicious activity or of safety. Nobody has verified this connection, and S69 can be wrong even at high confidence."));
    if (isRecorded(f) && scored) cls.append(el("p", { class: "fine" }, `Dataset lab label for comparison: ${e.lab_label || "—"} (lab class ${e.lab_class || "—"}). The model never sees it.`));
  }

  // 2. What the predicted category means (plain language, per actual class)
  const meaning = scored ? section("2 · What this prediction means", null, ...classMeaning(e.predicted_class)) : null;

  // 3. Why this particular flow received the prediction (from the real substitution result)
  const why = section(scored ? "3 · Why this connection got this result" : "Why this result?", "explanation");
  if (!e) why.append(el("p", { class: "callout muted" }, "Explanation unavailable: the flow has not been classified."));
  else if (!scored) why.append(el("p", { class: "callout muted" }, "Explanation unavailable: S69 did not score this flow, so there is no model decision to explain. See Limitations below for the reason."));
  else if (err) why.append(el("p", { class: "callout muted" }, "Explanation unavailable: " + err));
  else if (!d) why.append(el("p", { class: "fine" }, "Loading…"));
  else if (!x) why.append(el("p", { class: "callout muted" }, "Explanation unavailable: " + d.explanation.reason + "."));
  else why.append(...whySimple(e, x));

  // 4. Technical details: actual features, values and substitution results
  const tech = section(scored ? "4 · Technical details" : "Technical details", "explanation");
  if (x) {
    tech.append(el("p", { class: "fine" }, `Method: feature substitution (not SHAP). Each measurement was replaced, one at a time, by the typical value of ` +
      `normal (Benign) training traffic, and S69 was asked again. "pts" is how far S69's probability for ${x.predicted_class} ` +
      `(${pct(x.base_probability)}) fell.`));
    if (x.top_features.length) {
      tech.append(el("div", { class: "xlist" }, ...x.top_features.map((r) => el("div", { class: "xrow" },
        el("div", { class: "xhead" }, el("b", {}, readable(r.feature)), el("span", { class: "fname" }, r.feature), tipIcon(null, featureText(r.feature)),
          el("span", { class: "xdrop" }, "−" + (100 * r.prob_drop).toFixed(1) + " pts")),
        el("div", { class: "xbar" }, el("span", { style: `width:${Math.min(100, 100 * r.prob_drop / Math.max(x.top_features[0].prob_drop, 1e-9)).toFixed(0)}%` })),
        el("div", { class: "xmeta" }, `This flow: ${withUnit(r.feature, r.flow_value)} · typical normal: ${withUnit(r.feature, r.typical_benign_value)}` +
          (r.class_if_replaced !== x.predicted_class ? ` · S69 would then predict ${r.class_if_replaced}` : "")),
        el("div", { class: "xdesc" }, featureText(r.feature))))));
    } else {
      tech.append(el("p", { class: "fine" }, "No single replacement lowered the probability by 0.1 points or more, so no feature is listed."));
    }
    tech.append(el("p", { class: "fine" }, "Caveat: " + x.caveat));
  }
  if (scored && e.probabilities) {
    const probs = Object.entries(e.probabilities).sort((a, b) => b[1] - a[1]);
    tech.append(el("div", { class: "bars" }, el("div", { class: "bars-title" }, "S69 probability for each class"),
      ...probs.map(([k, p]) => el("div", { class: "bar" }, el("span", {}, k),
        el("span", { class: "track" }, el("span", { class: "fill " + (k === "Benign" ? "benign" : "attack"), style: `width:${(100 * p).toFixed(1)}%` })),
        el("span", { class: "num" }, pct(p))))));
  }
  if (feats) tech.append(el("div", { class: "bars-title", style: "margin-top:12px" }, "Selected measurements of this connection (as given to S69)"),
    el("table", { class: "mini" }, el("tbody", {}, ...KEY_FEATURES.filter((k) => k in feats).map((k) => el("tr", {},
      el("td", {}, readable(k), tipIcon(null, `${k}: ${featureText(k)}`)), el("td", { class: "num" }, withUnit(k, feats[k])))))),
    el("p", { class: "fine" }, "These describe the connection; on their own they are not the explanation."));
  if (!tech.querySelector("p, div, table")) tech.append(el("p", { class: "fine" }, e ? "No model output to show for this flow." : "Shown once the flow is classified."));

  // 5. Limitations
  const lim = section(scored ? "5 · Limitations" : "Classification limitations", "compat");
  if (e && !scored) {
    lim.append(el("p", { class: "callout " + (e.outcome === "unknown" ? "unknown" : "muted") }, "Backend reason: " + (e.reason || "—")));
    lim.append(el("p", { class: "plain" }, LBL.plainReason(e)));
  }
  if (d && d.range_check && d.range_check.available && d.range_check.outside.length) {
    lim.append(el("p", {}, `${d.range_check.outside.length} of ${d.range_check.features_checked} measured features are outside the range seen in S69's training data:`),
      el("table", { class: "mini" }, el("thead", {}, el("tr", {}, el("th", {}, "Feature"), el("th", {}, "This flow"), el("th", {}, "Training range"))),
        el("tbody", {}, ...d.range_check.outside.map((r) => el("tr", {}, el("td", {}, r.feature, tipIcon(null, featureText(r.feature))),
          el("td", { class: "num" }, fmtNum(r.value)), el("td", { class: "num" }, `${fmtNum(r.train_min)} – ${fmtNum(r.train_max)}`))))));
  } else if (d && d.range_check && d.range_check.available && e && e.compatible) {
    lim.append(el("p", { class: "fine" }, `All ${d.range_check.features_checked} finite features are inside S69's training range.`));
  }
  if (scored && isRecorded(f)) lim.append(el("p", { class: "fine" }, "Recorded dataset replay: these are CICIDS2017 validation flow records (never used to train S69) with the dataset's own measurements. Results show how S69 behaves on its lab dataset, not on your network."));
  else if (scored && isReplay(f)) lim.append(el("p", { class: "fine" }, "PCAP replay: LensNet extracted these measurements from the file; they approximate CICFlowMeter and S69 has not been validated on them. Replay does not apply the live compatibility gate, so single-packet and out-of-range flows are also scored."));
  else if (scored) lim.append(el("p", { class: "fine" }, "Live classification is experimental: LensNet's live feature extractor has not been validated against CICFlowMeter on the same packets, and S69's accuracy on this network is unmeasured. S69 was trained only on the CICIDS2017 lab dataset."));
  if (scored && e.predicted_class === "Bot") lim.append(el("p", { class: "fine" }, "S69 is weak on Bot: in its final test it detected 0 of 293 Bot flows, so Bot predictions deserve extra caution."));
  if (!lim.querySelector("p, table")) lim.append(el("p", { class: "fine" }, e ? "No limitation recorded for this flow." : "Shown once the flow is completed."));

  $("dBody").replaceChildren(...[cls, meaning, why, tech, conn, lim].filter(Boolean));
}

// ------------------------------------------------- plain-language explanations --
// What each S69 class means. S69 predicts the grouped class only, never the specific tool or variant.
const CLASS_MEANING = {
  Benign: ["Normal traffic.", "S69 classified this connection as BENIGN: its measurements were more consistent with the normal traffic it learned during training than with any of its six attack classes. This does not guarantee the connection is safe; it only means it did not resemble the attacks S69 knows."],
  DoS: ["Denial of Service (DoS).", "An attempt by one machine to make a service unavailable, either by flooding it with requests or by holding many slow connections open so real users cannot get in. In S69's training data this class groups DoS Hulk, GoldenEye, slowloris and Slowhttptest. S69 does not say which of these it resembles."],
  DDoS: ["Distributed Denial of Service (DDoS).", "Like DoS, an attempt to overwhelm a service, but coming from many machines at once. A single connection cannot show the \"many machines\" part; S69 judges each connection's own characteristics."],
  PortScan: ["Port scan.", "Probing a computer's ports one after another to find which services are open, often the reconnaissance step before an attack. Each probe is usually a very short connection that carries little or no data."],
  BruteForce: ["Brute-force login.", "Repeatedly trying usernames and passwords against a login service until one works. In S69's training data this class is password guessing against FTP and SSH (FTP-Patator, SSH-Patator)."],
  WebAttack: ["Web application attack.", "Abusing a website through its normal web traffic. In S69's training data this class groups password guessing on a web login form, cross-site scripting (XSS) and SQL injection."],
  Bot: ["Bot (botnet) traffic.", "Traffic from a compromised computer that is being remote-controlled by an attacker, for example checking in with a command server. This is S69's weakest class (see Limitations)."],
};
function classMeaning(cls) {
  const [title, text] = CLASS_MEANING[cls] || [cls, "No description available for this class."];
  return [el("p", {}, el("b", {}, title), " ", text)];
}

// Short readable labels; the real feature name is always shown next to it in the technical section.
const READABLE = {
  "Destination Port": "Destination port (service)", "Flow Duration": "Connection duration",
  "Total Fwd Packets": "Packets sent by the initiator", "Total Backward Packets": "Packets sent back",
  "Total Length of Fwd Packets": "Data sent by the initiator", "Total Length of Bwd Packets": "Data sent back",
  "Flow Bytes/s": "Data rate", "Flow Packets/s": "Packet rate", "Flow IAT Mean": "Average gap between packets",
  "Flow IAT Max": "Longest gap between packets", "Flow IAT Min": "Shortest gap between packets", "Flow IAT Std": "Variation in packet gaps",
  "Init_Win_bytes_forward": "Initiator's TCP window size", "Init_Win_bytes_backward": "Responder's TCP window size",
  "min_seg_size_forward": "Smallest forward header size", "act_data_pkt_fwd": "Forward packets carrying data",
  "Fwd Packet Length Mean": "Average size of sent packets", "Fwd Packet Length Max": "Largest sent packet",
  "Bwd Packet Length Mean": "Average size of returned packets", "Bwd Packet Length Max": "Largest returned packet",
  "Packet Length Mean": "Average packet size", "Average Packet Size": "Average packet size (per packet)",
  "Down/Up Ratio": "Download/upload packet ratio", "Fwd Header Length": "Header bytes sent", "Bwd Header Length": "Header bytes returned",
};
const readable = (name) => READABLE[name] || name.replace(/_/g, " ").replace(/\bFwd\b/g, "forward").replace(/\bBwd\b/g, "backward").replace(/\bIAT\b/g, "packet gap");
function withUnit(name, v) {
  if (typeof v !== "number" || !Number.isFinite(v)) return fmtNum(v);
  if (/^Init_Win/.test(name) && v === -1) return "-1 (not observed)";
  if (/^Total Length/.test(name)) return fmtNum(v) + " bytes";
  if (/Duration|IAT|^Active|^Idle/.test(name)) return `${fmtNum(v)} µs (${v >= 1e6 ? (v / 1e6).toFixed(2) + " s" : (v / 1e3).toFixed(1) + " ms"})`;
  if (/Bytes\/s/.test(name)) return fmtNum(v) + " bytes/s";
  if (/Packets\/s/.test(name)) return fmtNum(v) + " packets/s";
  if (/Length|Size|bytes|Bytes/.test(name) && !/Packets/.test(name)) return fmtNum(v) + " bytes";
  return fmtNum(v);
}

// "Why this connection" in plain words, built only from the real substitution result.
function whySimple(e, x) {
  const out = [];
  const top = x.top_features.filter((r) => r.prob_drop >= 0.05).slice(0, 3);   // >= 5 points: large enough to mention
  // ports are identifiers, not amounts: show them instead of saying higher/lower
  const cmp = (r) => r.feature === "Destination Port"
    ? `port ${fmtNum(r.flow_value)}${SERVICES[r.flow_value] ? " (" + SERVICES[r.flow_value] + ")" : ""}, unlike typical normal traffic (port ${fmtNum(r.typical_benign_value)})`
    : /^Init_Win/.test(r.feature) && r.typical_benign_value === -1
    ? `${withUnit(r.feature, r.flow_value)} here, whereas typical normal traffic has none recorded (-1 = not observed)`
    : `${withUnit(r.feature, r.flow_value)} here, ${r.flow_value > r.typical_benign_value ? "higher than" : r.flow_value < r.typical_benign_value ? "lower than" : "equal to"} typical normal traffic (${withUnit(r.feature, r.typical_benign_value)})`;
  if (e.outcome === "known_attack") {
    if (top.length) {
      out.push(el("p", {}, `S69 flagged this connection because some of its traffic characteristics looked more like ${x.predicted_class} traffic ` +
        `than normal traffic. The prediction depended most on:`));
      out.push(el("ul", { class: "why" }, ...top.map((r) => el("li", {}, el("b", {}, readable(r.feature)), `: ${cmp(r)}. ` +
        (r.class_if_replaced !== x.predicted_class
          ? `Making only this value typical would change S69's answer to ${r.class_if_replaced}.`
          : `Making only this value typical would lower S69's confidence by ${(100 * r.prob_drop).toFixed(0)} points.`)))));
      out.push(el("p", { class: "fine" }, "These show what the model reacted to, not proof of what the connection was doing."));
    } else {
      out.push(el("p", { class: "callout muted" }, `S69 predicted ${x.predicted_class}, but no single characteristic explains it on its own: replacing ` +
        `each measurement one at a time with a typical normal value never lowered S69's confidence by 5 points or more. The prediction ` +
        `rests on several characteristics together, which this method cannot separate. LensNet does not guess a reason.`));
    }
  } else {   // benign
    out.push(el("p", {}, "Its measured characteristics were close to normal traffic patterns S69 learned during training, so no attack class scored higher than BENIGN."));
    if (top.length) {
      out.push(el("p", {}, "S69's BENIGN confidence was most sensitive to:"),
        el("ul", { class: "why" }, ...top.map((r) => el("li", {}, el("b", {}, readable(r.feature)), `: ${cmp(r)}. ` +
          `Making it typical lowers the BENIGN confidence by ${(100 * r.prob_drop).toFixed(0)} points.`))));
    } else {
      out.push(el("p", { class: "fine" }, "No single characteristic changed S69's confidence noticeably when replaced with a typical normal value, which is expected when a connection already looks normal. So there is no individual reason to list."));
    }
  }
  return out;
}

// ---------------------------------------------------------------- tooltips --
function initTips() {
  for (const n of document.querySelectorAll("[data-tip-key]")) n.setAttribute("data-tip", TIPS[n.dataset.tipKey] || "");
  const tt = $("tooltip");
  let cur = null;
  const show = (t) => {
    const text = t.getAttribute("data-tip");
    if (!text) return;
    cur = t; tt.textContent = text; tt.hidden = false;
    const r = t.getBoundingClientRect(), w = tt.offsetWidth, h = tt.offsetHeight;
    let x = Math.min(Math.max(8, r.left + r.width / 2 - w / 2), window.innerWidth - w - 8);
    let y = r.bottom + 8; if (y + h > window.innerHeight - 8) y = r.top - h - 8;
    tt.style.left = x + "px"; tt.style.top = Math.max(8, y) + "px";
  };
  const hide = () => { cur = null; tt.hidden = true; };
  document.addEventListener("mouseover", (ev) => { const t = ev.target.closest && ev.target.closest(".i[data-tip]"); if (t && t !== cur) show(t); else if (!t && cur) hide(); });
  document.addEventListener("focusin", (ev) => { const t = ev.target.closest && ev.target.closest(".i[data-tip]"); if (t) show(t); });
  document.addEventListener("focusout", hide);
  document.addEventListener("scroll", hide, true);
  // make icons keyboard-focusable
  new MutationObserver(() => { for (const n of document.querySelectorAll(".i:not([tabindex])")) { n.tabIndex = 0; n.setAttribute("aria-label", n.getAttribute("data-tip") || "info"); } })
    .observe(document.body, { childList: true, subtree: true });
  for (const n of document.querySelectorAll(".i")) { n.tabIndex = 0; n.setAttribute("aria-label", n.getAttribute("data-tip") || "info"); }
}

// ---------------------------------------------------------------- controls --
$("startBtn").addEventListener("click", async () => {
  S.startError = null;
  $("startBtn").disabled = true;
  banner("starting", "Starting…", "Asking Windows to open the capture. Status changes to 'receiving packets' only when packets actually arrive.");
  try { await post("/api/live/start", { method: "rawsocket", interface_id: +$("iface").value, record_pcap: $("recordPcap").checked }); }
  catch (e) { S.startError = e.message; }
});
$("stopBtn").addEventListener("click", async () => {
  $("stopBtn").disabled = true;
  banner("stopping", TITLES.stopping, "Capture is closing; the connections that were still open are being finished and checked.");
  try { await post("/api/live/stop"); } catch (e) { alert("Could not stop: " + e.message); }
});
$("clearBtn").addEventListener("click", async () => {
  // Clears only this view's records (live or replay). Event ids keep increasing after a reset, so keep the
  // paging cursors and only drop the local rows.
  try {
    await post("/api/reset", { scope: S.view }); const { lastEvent, lastAlert } = S; resetLocal();
    Object.assign(S, { lastEvent, lastAlert, clearedSid: S.view === "live" ? S.sessionId : S.clearedSid }); renderFlows(); renderAlerts();
  }
  catch (e) { alert(e.message); }
});
function setView(v) {
  if (v === S.view) return;
  S.view = v; S.startError = null; S.sessionId = undefined;               // forces a reset on the next poll
  resetLocal();
  $("viewLive").classList.toggle("on", v === "live"); $("viewLive").setAttribute("aria-selected", String(v === "live"));
  $("viewReplay").classList.toggle("on", v === "replay"); $("viewReplay").setAttribute("aria-selected", String(v === "replay"));
  $("liveControls").hidden = v !== "live";
  $("replayControls").hidden = v !== "replay";
  $("replayInfo").hidden = v !== "replay";
  $("rights").hidden = v !== "live";                                    // the Administrator note is about live capture
  renderFlows(); renderAlerts();
}
$("viewLive").addEventListener("click", () => { S.autoView = false; setView("live"); });
$("viewReplay").addEventListener("click", () => { S.autoView = false; setView("replay"); });
$("replaySource").addEventListener("change", fillStartAt);
$("replayStartBtn").addEventListener("click", async () => {
  S.startError = null;
  $("replayStartBtn").disabled = true;
  const s = S.sources.find((x) => x.id === $("replaySource").value);
  const body = { source_id: $("replaySource").value, rate: +$("replayRate").value, limit: +$("replayLimit").value };
  if (s && s.kind === "recorded") body.start_row = +$("replayStart").value;
  try { await post("/api/replay/start", body); } catch (e) { S.startError = e.message; }
});
$("replayStopBtn").addEventListener("click", async () => {
  $("replayStopBtn").disabled = true;
  try { await post("/api/replay/stop"); } catch (e) { alert("Could not stop: " + e.message); }
});
$("filters").addEventListener("click", (ev) => {
  const b = ev.target.closest("button[data-f]"); if (!b) return;
  S.filter = b.dataset.f;
  for (const c of $("filters").querySelectorAll(".chip")) c.classList.toggle("on", c === b);
  renderFlows();
});
$("search").addEventListener("input", () => { S.search = $("search").value.trim().toLowerCase(); renderFlows(); });
$("flowTable").tHead.addEventListener("click", (ev) => {
  if (ev.target.closest(".i")) return;
  const th = ev.target.closest("th[data-sort]"); if (!th) return;
  const k = th.dataset.sort;
  S.sort = { key: k, dir: S.sort.key === k ? -S.sort.dir : (k === "flow_start_us" || k === "flow_id" || k === "confidence" ? -1 : 1) };
  for (const h of $("flowTable").tHead.querySelectorAll("th")) h.classList.toggle("sorted", h === th), h.dataset.dir = h === th ? (S.sort.dir > 0 ? "asc" : "desc") : "";
  renderFlows();
});
const rowOpen = (ev) => { const tr = ev.target.closest("tr[data-id]"); if (tr) openFlow(+tr.dataset.id); };
$("flowTable").tBodies[0].addEventListener("click", rowOpen);
$("flowTable").tBodies[0].addEventListener("keydown", (ev) => { if (ev.key === "Enter") rowOpen(ev); });
$("dClose").addEventListener("click", closeDrawer);
document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && !$("drawer").hidden) closeDrawer(); });

initTips();
poll();
