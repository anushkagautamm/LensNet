"use strict";
// LensNet SOC dashboard. Polls the local API once per second; every value shown comes from the server.

const $ = (id) => document.getElementById(id);
const COLORS = { benign: "#3fb37f", known_attack: "#e5534b", invalid: "#c69026", monitored: "#5b9bd5", incompatible: "#9a7fd1" };
const STACK = ["benign", "known_attack", "invalid", "monitored", "incompatible"];
const state = { lastEvent: 0, lastAlert: 0, events: [], alerts: [], sources: [], online: false };

async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || r.statusText);
  return body;
}
const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v; else if (k === "style") e.style.cssText = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
  }
  for (const c of children) e.append(c instanceof Node ? c : document.createTextNode(c == null ? "" : String(c)));
  return e;
}
const fmt = (n) => (n ?? 0).toLocaleString();
const pct = (x) => (x == null ? "—" : (100 * x).toFixed(x >= 0.9995 ? 2 : 1) + "%");
const time = (iso) => (iso ? new Date(iso).toLocaleTimeString() : "");
function flowText(e) {
  if (e.src) return `${e.src}:${e.sport} → ${e.dst}:${e.dport} ${e.proto}`;
  return `${(e.source_file || "").replace(".pcap_ISCX.csv", "")} #${e.source_row} · dport ${e.dport ?? "?"}`;
}
function outcomePill(o) { return el("span", { class: "pill o-" + o }, o); }

// ---------------------------------------------------------------- setup --
async function loadInfo() {
  const info = await api("/api/info");
  $("model").textContent = "model: " + info.model_version;
  state.sources = info.sources;
  const sel = $("source"); sel.innerHTML = "";
  const groups = { recorded: el("optgroup", { label: "Recorded flows (CICIDS2017 validation data)" }),
                   pcap: el("optgroup", { label: "PCAP files in data/pcap" }) };
  for (const s of info.sources) {
    const label = s.kind === "recorded" ? `${s.name} — ${fmt(s.flows)} flows` : `${s.name} (${fmt(s.bytes)} bytes)`;
    groups[s.kind].append(el("option", { value: s.id }, label));
  }
  if (!groups.pcap.children.length) groups.pcap.append(el("option", { disabled: "" }, "none — put a .pcap/.pcapng in " + info.pcap_dir));
  sel.append(groups.recorded, groups.pcap);
  const pref = info.sources.find((s) => s.name.startsWith("Wednesday"));
  if (pref) sel.value = pref.id;
  showSourceInfo();
  $("notes").replaceChildren(...info.data_notes.map((n) => el("li", {}, n)),
    el("li", {}, "Alert rule: " + info.alert_rule + "."));
  await loadLiveOptions();
}
async function loadLiveOptions() {
  const o = await api("/api/live/options");
  $("adminBadge").textContent = o.admin ? "Administrator: yes" : "Administrator: NO — live capture will be refused";
  $("adminBadge").className = "badge " + (o.admin ? "ok" : "warn");
  $("liveMethod").replaceChildren(...o.methods.map((m) => el("option", m.available ? { value: m.id } : { value: m.id, disabled: "" }, m.label)));
  $("liveIface").replaceChildren(...(o.interfaces.length ? o.interfaces.map((i) => el("option", { value: String(i.id) }, i.label))
    : [el("option", { disabled: "" }, "no IPv4 interface found")]));
  $("liveClassify").checked = o.classify;
  $("liveInfo").textContent = o.compatibility;
}
function showSourceInfo() {
  const s = state.sources.find((x) => x.id === $("source").value);
  const sa = $("startAt"); sa.innerHTML = "";
  sa.append(el("option", { value: "0" }, "beginning (capture order)"));
  if (s && s.jump_points) for (const [cls, row] of Object.entries(s.jump_points))
    sa.append(el("option", { value: String(row) }, `first ${cls} flow (row ${fmt(row)})`));
  sa.disabled = !(s && s.kind === "recorded");
  if (!s) { $("sourceInfo").textContent = ""; return; }
  if (s.kind === "recorded") {
    const parts = Object.entries(s.lab_classes).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${fmt(v)}`);
    $("sourceInfo").textContent = `Lab labels in this source: ${parts.join(" · ")}`;
  } else {
    $("sourceInfo").textContent = "PCAP: flows are extracted from the saved file; features approximate CICFlowMeter (S69 not validated on them).";
  }
}

// ----------------------------------------------------------------- polling --
async function poll() {
  try {
    const st = await api("/api/status");
    setOnline(true);
    renderStatus(st);
    const ev = await api("/api/events?after=" + state.lastEvent);
    if (ev.length) { state.lastEvent = ev[ev.length - 1].id; state.events = state.events.concat(ev).slice(-60); renderEvents(); }
    const al = await api("/api/alerts?after=" + state.lastAlert);
    if (al.length) { state.lastAlert = al[al.length - 1].alert_id; state.alerts = state.alerts.concat(al).slice(-150); renderAlerts(); }
  } catch (e) { setOnline(false); }
  setTimeout(poll, 1000);
}
function setOnline(ok) {
  if (ok === state.online) return;
  state.online = ok;
  $("conn").textContent = ok ? "server: connected (localhost)" : "server: offline";
  $("conn").className = "badge " + (ok ? "ok" : "bad");
}

function renderStatus(st) {
  const r = st.replay, o = st.outcomes || {};
  $("k_flows").textContent = fmt(st.flows_total);
  $("k_benign").textContent = fmt(o.benign); $("k_attack").textContent = fmt(o.known_attack); $("k_invalid").textContent = fmt(o.invalid);
  $("k_monitored").textContent = fmt(o.monitored); $("k_incompatible").textContent = fmt(o.incompatible);
  const running = r.state === "running" || r.state === "stopping";
  const liveRunning = running && (r.source || "").startsWith("live:");
  $("start").disabled = running; $("stop").disabled = !running || liveRunning; $("clear").disabled = running;
  $("liveStart").disabled = running; $("liveStop").disabled = !liveRunning;
  renderLive(st, r, liveRunning);
  $("bar").style.width = (100 * (r.progress_fraction || 0)).toFixed(1) + "%";
  let txt = `${r.state}`;
  if (r.source) txt += ` · ${r.source.replace(/^recorded:|\.pcap_ISCX\.csv$/g, "")}`;
  if (r.processed || running) txt += ` · ${fmt(r.processed)}${r.total ? " / " + fmt(r.total) : ""} flows · ${r.rate_actual.toFixed(0)} flows/s · ${fmt(r.alerts)} alerts this run`;
  if (r.error) txt += ` · ERROR: ${r.error}`;
  if (st.explanation && st.explanation.status !== "ready") txt += " · explanations: reference loading";
  $("replayStatus").textContent = txt;
  renderClasses(st.classes || {});
  renderAgreement(st.lab_agreement);
  drawTimeline(st.timeline || []);
}

const usTime = (us) => (us ? new Date(us / 1000).toLocaleTimeString([], { hour12: false }) + "." + String(Math.floor(us / 1000) % 1000).padStart(3, "0") : "—");
let lastPk = null;
function renderLive(st, r, liveRunning) {
  const l = st.live;
  if (document.activeElement !== $("liveClassify")) $("liveClassify").checked = !!st.live_classify;
  if (!l) return;
  $("l_state").textContent = l.state + (l.method ? ` (${l.method})` : "");
  $("l_packets").textContent = fmt(l.packets); $("l_decoded").textContent = fmt(l.decoded);
  $("l_bytes").textContent = fmt(l.bytes); $("l_active").textContent = fmt(l.active_flows);
  $("l_flows").textContent = fmt(l.flows_emitted);
  $("l_first").textContent = usTime(l.first_packet_us); $("l_last").textContent = usTime(l.last_packet_us);
  const now = performance.now();
  if (lastPk && liveRunning) $("l_pps").textContent = fmt(Math.round((l.packets - lastPk.n) / ((now - lastPk.t) / 1000)));
  else if (!liveRunning) $("l_pps").textContent = "0";
  lastPk = { n: l.packets, t: now };
  let txt = liveRunning ? "Capturing real packets from this computer's interface." : "Capture " + l.state + ".";
  txt += ` TCP ${fmt(l.flows_tcp)} / UDP ${fmt(l.flows_udp)} flows · flows end on FIN/RST, after ${l.idle_timeout_s}s idle or 120s total`;
  if (l.queue_drops) txt += ` · ${fmt(l.queue_drops)} packets dropped (queue full)`;
  if (l.duplicates_removed) txt += ` · ${fmt(l.duplicates_removed)} duplicate pktmon records removed`;
  txt += st.live_classify ? " · S69 classification: ON (experimental)" : " · S69 classification: OFF (monitor only)";
  if (r.error && (r.source || "").startsWith("live:")) txt += " · ERROR: " + r.error;
  $("liveStatus").textContent = txt;
}

function renderClasses(classes) {
  const entries = Object.entries(classes).sort((a, b) => b[1] - a[1]);
  const max = Math.max(1, ...entries.map((e) => e[1]));
  $("classes").replaceChildren(...(entries.length ? entries : [["—", 0]]).map(([k, v]) =>
    el("div", { class: "row" }, el("div", {}, k),
      el("div", { class: "track" }, el("div", { class: "fill " + (k === "Benign" ? "benign" : "attack"), style: `width:${(100 * v / max).toFixed(1)}%` })),
      el("div", { class: "n" }, fmt(v)))));
}
function renderAgreement(a) {
  if (!a || !a.flows_with_lab_label) { $("agreement").textContent = ""; return; }
  const misses = a.confusion.filter((c) => c.lab !== c.predicted).sort((x, y) => y.n - x.n).slice(0, 3)
    .map((c) => `lab ${c.lab} → predicted ${c.predicted}: ${fmt(c.n)}`);
  $("agreement").textContent = `Agreement with lab labels: ${pct(a.agree / a.flows_with_lab_label)} of ${fmt(a.flows_with_lab_label)} scored recorded flows ` +
    `(validation data, for demonstration; not a test result).` + (misses.length ? " Largest disagreements: " + misses.join("; ") : "");
}

function drawTimeline(tl) {
  const c = $("timeline"), dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = 160;
  c.width = w * dpr; c.height = h * dpr;
  const g = c.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
  const now = Math.floor(Date.now() / 1000), span = 90, bw = w / span;
  const by = new Map(tl.map((b) => [b.t, b]));
  let max = 1;
  for (const b of tl) max = Math.max(max, STACK.reduce((s, k) => s + (b[k] || 0), 0));
  g.fillStyle = "#8796a4"; g.font = "11px system-ui"; g.fillText(fmt(max) + "/s", 4, 12);
  for (let i = 0; i < span; i++) {
    const b = by.get(now - span + 1 + i); if (!b) continue;
    let y = h;
    for (const k of STACK) {
      const v = b[k] || 0; if (!v) continue;
      const hh = (h - 16) * v / max; y -= hh; g.fillStyle = COLORS[k]; g.fillRect(i * bw, y, Math.max(1, bw - 1), hh);
    }
  }
}

function renderEvents() {
  $("events").tBodies[0].replaceChildren(...state.events.slice().reverse().map((e) =>
    el("tr", { onclick: () => showDetail(e.id) }, el("td", {}, e.id), el("td", {}, outcomePill(e.outcome)),
      el("td", {}, e.predicted_class || "—"), el("td", {}, pct(e.confidence)), el("td", {}, flowText(e)),
      el("td", {}, e.lab_label ?? "—"))));
}
function renderAlerts() {
  $("alerts").tBodies[0].replaceChildren(...state.alerts.slice().reverse().map((a) =>
    el("tr", { onclick: () => showDetail(a.event_id) }, el("td", {}, a.alert_id), el("td", {}, time(a.time)),
      el("td", {}, el("span", { class: "pill o-known_attack" }, a.predicted_class)), el("td", {}, pct(a.confidence)),
      el("td", {}, flowText(a)), el("td", {}, a.lab_label ?? "—"))));
}

// ------------------------------------------------------------------ detail --
async function showDetail(id) {
  let d;
  try { d = await api("/api/events/" + id); } catch (e) { alert(e.message); return; }
  const e = d.event, x = d.explanation, f = d.features;
  const kv = (pairs) => el("div", { class: "kv" }, ...pairs.flatMap(([k, v]) => [el("div", {}, k), el("div", {}, v ?? "—")]));
  const left = el("div", {}, kv([["Event", e.id], ["Outcome", outcomePill(e.outcome)], ["S69 predicted class", e.predicted_class],
    ["S69 confidence", pct(e.confidence)], ["Flow", flowText(e)], ["Source", e.source], ["Origin", e.origin],
    ["Lab label (not used by model)", e.lab_label], ["Reason / gate", e.reason],
    ...(e.provenance === "live" ? [["Packets in flow", e.packets], ["Flow start", usTime(e.flow_start_us)], ["Flow end", usTime(e.flow_end_us)],
      ["Schema-compatible", e.compatible ? "yes" : "no"], ["Classification", e.experimental ? "S69, experimental on live flows" : "not scored"]] : [])]));
  if (e.probabilities) {
    const probs = Object.entries(e.probabilities).sort((a, b) => b[1] - a[1]);
    left.append(el("h3", {}, "S69 class probabilities"), el("div", { class: "bars" }, ...probs.map(([k, v]) =>
      el("div", { class: "row" }, el("div", {}, k), el("div", { class: "track" },
        el("div", { class: "fill " + (k === "Benign" ? "benign" : "attack"), style: `width:${(100 * v).toFixed(1)}%` })), el("div", { class: "n" }, pct(v))))));
  }
  const right = el("div", {}, el("h3", {}, "Why did S69 decide this?"));
  if (!x.available) right.append(el("p", { class: "caveat" }, "Not available: " + x.reason));
  else if (e.outcome === "benign") right.append(el("p", { class: "caveat" }, "Explanations compare a flow with typical benign traffic, so they are only informative for attack predictions."));
  else {
    right.append(el("p", {}, `Probability of ${x.predicted_class}: ${pct(x.base_probability)}. Features whose replacement by a typical benign value lowers it most:`));
    const t = el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Feature"), el("th", {}, "This flow"), el("th", {}, "Typical benign"),
      el("th", {}, "Prob. drop"), el("th", {}, "Class if replaced"))));
    t.append(el("tbody", {}, ...x.top_features.map((r) => el("tr", {}, el("td", {}, r.feature), el("td", {}, fmtNum(r.flow_value)),
      el("td", {}, fmtNum(r.typical_benign_value)), el("td", {}, pct(r.prob_drop)), el("td", {}, r.class_if_replaced)))));
    right.append(t);
    if (x.note) right.append(el("p", { class: "caveat" }, x.note));
    right.append(el("p", { class: "caveat" }, "Method: " + x.method + ". " + x.caveat));
  }
  const keyF = ["Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Flow Bytes/s", "Init_Win_bytes_forward", "SYN Flag Count"];
  right.append(el("h3", {}, "Selected raw features"), kv(keyF.map((k) => [k, fmtNum(f[k])])));
  $("detail").replaceChildren(el("div", { class: "detail-grid" }, left, right));
  $("detailPanel").hidden = false;
  $("detailPanel").scrollIntoView({ behavior: "smooth" });
}
function fmtNum(v) {
  if (v == null || Number.isNaN(v)) return "—";
  if (!Number.isFinite(v)) return String(v);
  return Math.abs(v) >= 1000 ? Math.round(v).toLocaleString() : (+v.toFixed(3)).toString();
}

// ---------------------------------------------------------------- controls --
$("source").addEventListener("change", showSourceInfo);
$("start").addEventListener("click", async () => {
  try {
    await post("/api/replay/start", { source_id: $("source").value, rate: +$("rate").value, limit: +$("limit").value,
      start_row: +$("startAt").value });
  } catch (e) { alert("Could not start: " + e.message); }
});
$("stop").addEventListener("click", () => post("/api/replay/stop").catch((e) => alert(e.message)));
$("clear").addEventListener("click", async () => {
  try { await post("/api/reset"); state.events = []; state.alerts = []; renderEvents(); renderAlerts(); $("detailPanel").hidden = true; }
  catch (e) { alert(e.message); }
});
$("closeDetail").addEventListener("click", () => { $("detailPanel").hidden = true; });
$("liveStart").addEventListener("click", async () => {
  try {
    await post("/api/live/start", { method: $("liveMethod").value, interface_id: +$("liveIface").value, classify: $("liveClassify").checked });
  } catch (e) { $("liveStatus").textContent = "Could not start live capture: " + e.message; }
});
$("liveStop").addEventListener("click", () => post("/api/live/stop").catch((e) => alert(e.message)));
$("liveClassify").addEventListener("change", () => post("/api/live/classify", { enabled: $("liveClassify").checked }).catch((e) => alert(e.message)));

loadInfo().catch(() => setOnline(false)).finally(poll);
