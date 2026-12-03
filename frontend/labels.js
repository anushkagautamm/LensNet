"use strict";
// LensNet dashboard wording: pure functions with no DOM access, shared by monitor.js and the Node tests
// (tests/frontend/labels.test.mjs). Every label maps a real backend value; nothing here invents data.

(function (root) {
  // Model eligibility of a completed flow, from the backend's `eligibility` field (live) or, for records
  // without it, from the outcome it is derived from (same mapping as backend/services/classifier.py).
  const OUTCOME_TO_ELIGIBILITY = {
    benign: "classified", known_attack: "classified", incomplete: "insufficient_data",
    incompatible: "not_supported", unknown: "outside_training_range", monitored: "eligible_not_scored",
    invalid: "invalid_input",
  };
  // Wording rule: a model prediction is never presented as proof. "AI Classified" means S69 produced a
  // prediction; it does not mean anyone verified the connection, and an attack class is not a confirmed attack.
  const NOT_PROOF = "A prediction is not proof: an attack class does not confirm malicious activity, and BENIGN does not guarantee the connection is safe.";
  const ELIGIBILITY = {
    classified: { label: "AI Classified", cls: "ok",
      tip: "S69, the AI model, was given this connection and produced a prediction (BENIGN or one of six attack classes). " + NOT_PROOF },
    insufficient_data: { label: "Insufficient Data", cls: "muted",
      tip: "Only one packet was seen. The AI model learned from connections with at least two packets, so it was not asked for a prediction. The connection is still listed." },
    outside_training_range: { label: "Rejected: outside training range", cls: "unknown",
      tip: "Some measurements are beyond anything in the AI model's training data, so LensNet rejects the connection instead of asking the model. This is a range check, not detection of a new kind of attack, and it is not a sign of danger." },
    not_supported: { label: "Rejected: not supported", cls: "muted",
      tip: "The AI model cannot read this kind of connection (for example IPv6, or values it could not measure), so it was not asked. This says nothing about whether it is safe." },
    eligible_not_scored: { label: "Not Evaluated (AI off)", cls: "muted",
      tip: "The connection passed the compatibility check, but AI classification is switched off on this server, so no prediction was made." },
    invalid_input: { label: "Rejected: invalid values", cls: "muted",
      tip: "A measurement has an impossible value, so the connection was not given to the AI model." },
    pending: { label: "Not Evaluated yet", cls: "pending",
      tip: "The connection is still open or about to be processed. It is checked once it ends." },
    other: { label: "Not Evaluated", cls: "muted", tip: "No prediction was made by the AI model for this connection." },
  };

  // Where the flows on the main dashboard come from. Recorded-dataset replay and PCAP replay are kept apart:
  // the first replays CICIDS2017 flow records (no packets), the second extracts flows from a saved capture file.
  const SOURCES = {
    live: { badge: "LIVE CAPTURE", tip: "Packets read from this computer's own network adapter while monitoring runs." },
    recorded: { badge: "RECORDED DATASET REPLAY", tip: "Flow records from the CICIDS2017 lab dataset (validation partition), replayed in capture order. These are the dataset's own flow measurements; no packets are captured or replayed, so addresses, source ports and packet counts are not available." },
    pcap: { badge: "PCAP REPLAY", tip: "Flows extracted by LensNet from a saved packet-capture file in data/pcap/. Nothing is captured from the network." },
  };
  function sourceLabel(kind, name) {
    const s = SOURCES[kind];
    if (!s) return { badge: "NO SOURCE", text: "none", tip: "" };
    return { badge: s.badge, text: name ? `${s.badge} — ${name}` : s.badge, tip: s.tip };
  }

  function eligibilityOf(f) {
    const e = f && f.event;
    if (!e) return Object.assign({ key: "pending" }, ELIGIBILITY.pending);
    const key = e.eligibility || OUTCOME_TO_ELIGIBILITY[e.outcome] || "other";
    return Object.assign({ key }, ELIGIBILITY[key] || ELIGIBILITY.other);
  }

  // Plain-language reason a completed flow was NOT given to the model ("" when it was).
  function plainReason(e) {
    if (!e) return "";
    const r = e.reason || "";
    switch (e.outcome) {
      case "unknown":
        return "Some measurements of this connection are beyond anything the AI model saw during training " +
          "(they are listed below). Rather than guess, LensNet gives no verdict. Unfamiliar values are not, " +
          "by themselves, a sign of an attack: ordinary software can behave differently from the 2017 lab network " +
          "the model learned from.";
      case "incomplete":
        return (e.post_close_tail
          ? `This single packet arrived just after connection F${e.tail_of} closed, so it is a leftover of that ` +
            "connection rather than a new one. "
          : "LensNet saw only one packet for this connection, for example a question that got no reply, or a " +
            "connection attempt nobody answered. ") +
          "That is too little to judge: the AI model only learned from connections with at least two packets. " +
          "The connection is still recorded so you can see it.";
      case "incompatible":
        if (r.startsWith("IPv6")) return "This connection uses IPv6, the newer internet address format. The AI model was " +
          "trained only on older IPv4 traffic, so it cannot judge it. This says nothing about whether it is safe.";
        if (r.includes("still loading")) return "LensNet was still loading its reference data (a few seconds after start), " +
          "so this connection could not be checked yet.";
        if (r.includes("TCP/UDP")) return "The AI model only understands TCP and UDP connections, the two common kinds of internet traffic.";
        if (r.includes("negative")) return "One of the measurements came out as an impossible value, so the connection cannot be checked.";
        if (r.includes("missing")) return "Some measurements could not be calculated for this connection, so it cannot be checked.";
        return "The AI model cannot read this connection's measurements, so it was not checked. This says nothing about whether it is safe.";
      case "invalid":
        return "One of the measurements has an impossible value, so the connection cannot be checked.";
      case "monitored":
        return "The connection could be checked, but AI classification is switched off on this server.";
      default:
        return "";
    }
  }

  // Overall monitoring phase from /api/status: keeps starting, capturing, stopping and stopped apart.
  function sessionPhase(st) {
    const r = (st && st.replay) || {};
    const l = st && st.live;
    const engineBusy = r.state === "running" || r.state === "stopping";
    const isLive = (r.source || "").startsWith("live:");
    if (engineBusy && !isLive) return { phase: "replay", running: false };
    if (!l) return { phase: "off", running: false };
    if (l.state === "stopping" || (isLive && r.state === "stopping"))
      return { phase: "stopping", running: true };   // Stop pressed; open connections are still being finished
    if (l.state === "stopped") return { phase: "stopped", running: false };
    if (l.state === "capturing") return { phase: "capturing", running: true };
    return { phase: "starting", running: true };
  }

  // Pipeline-integrity counters: what they mean, and whether they need attention.
  function integrityNotes(l) {
    const dropped = (l && l.flows_dropped_backlog) || 0;
    const splits = (l && l.early_end_conflicts) || 0;
    return {
      dropped, splits,
      droppedText: dropped
        ? `${dropped.toLocaleString()} finished connection${dropped === 1 ? " was" : "s were"} not checked because the AI step fell too far behind. They are counted, not hidden.`
        : "No finished connection was skipped.",
      splitsText: splits
        ? `${splits.toLocaleString()} connection${splits === 1 ? "" : "s"} carried on after LensNet had already ended ${splits === 1 ? "it" : "them"} early ` +
          "(reset or idle rule). The original lab tool would have kept each as one connection, so their measurements differ slightly from the training data."
        : "No connection was ended early and then continued.",
    };
  }

  const api = { ELIGIBILITY, OUTCOME_TO_ELIGIBILITY, NOT_PROOF, SOURCES, eligibilityOf, sourceLabel, plainReason,
    sessionPhase, integrityNotes };
  if (typeof module !== "undefined" && module.exports) module.exports = api;   // Node tests
  else root.LensNetLabels = api;                                               // browser
})(typeof window !== "undefined" ? window : globalThis);
