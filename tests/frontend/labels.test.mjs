// Unit tests for frontend/labels.js (pure dashboard wording). Run: node --test tests/frontend/labels.test.mjs
// Uses only Node's built-in test runner; no packages are installed.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const L = require("../../frontend/labels.js");

const BACKEND_ELIGIBILITY = ["classified", "insufficient_data", "outside_training_range", "not_supported",
  "eligible_not_scored", "invalid_input"];          // backend/services/classifier.py ELIGIBILITY values

test("every backend eligibility value has a label and an explanation", () => {
  for (const k of BACKEND_ELIGIBILITY) {
    const g = L.eligibilityOf({ event: { outcome: "x", eligibility: k } });
    assert.equal(g.key, k);
    assert.ok(g.label && g.tip.length > 30, k);
  }
});

test("records without the field (replay, older sessions) derive it from the outcome", () => {
  const cases = { benign: "classified", known_attack: "classified", incomplete: "insufficient_data",
    incompatible: "not_supported", unknown: "outside_training_range", monitored: "eligible_not_scored", invalid: "invalid_input" };
  for (const [outcome, key] of Object.entries(cases)) assert.equal(L.eligibilityOf({ event: { outcome } }).key, key, outcome);
  assert.equal(L.eligibilityOf({ event: { outcome: "something-new" } }).key, "other");
});

test("open flows are 'Not Evaluated yet', never shown as classified", () => {
  const g = L.eligibilityOf({ state: "open" });
  assert.equal(g.key, "pending");
  assert.equal(g.label, "Not Evaluated yet");
});

test("terminology: AI Classified, Insufficient Data, Not Evaluated, Rejected; predictions are not proof", () => {
  const lab = (k) => L.eligibilityOf({ event: { outcome: "x", eligibility: k } });
  assert.equal(lab("classified").label, "AI Classified");
  assert.equal(lab("insufficient_data").label, "Insufficient Data");
  assert.match(lab("eligible_not_scored").label, /^Not Evaluated/);
  for (const k of ["outside_training_range", "not_supported", "invalid_input"]) assert.match(lab(k).label, /^Rejected: /, k);
  assert.match(lab("classified").tip, /not proof/);
  assert.match(lab("classified").tip, /does not confirm malicious activity/);
  assert.match(lab("outside_training_range").tip, /not detection of a new kind of attack/);
  for (const g of Object.values(L.ELIGIBILITY)) {
    assert.doesNotMatch(g.label + " " + g.tip, /checked by AI|verified|confirmed attack|proven/i, g.label);
    assert.doesNotMatch(g.label, /^Unknown/i, g.label);   // the backend's "unknown" is a range check, not open-set
  }
});

test("source labels keep live capture, recorded-dataset replay and PCAP replay apart", () => {
  assert.equal(L.sourceLabel("live").badge, "LIVE CAPTURE");
  assert.equal(L.sourceLabel("pcap", "a.pcap").text, "PCAP REPLAY — a.pcap");
  const rec = L.sourceLabel("recorded", "Wednesday-workingHours");
  assert.equal(rec.badge, "RECORDED DATASET REPLAY");
  assert.match(rec.tip, /CICIDS2017/);
  assert.match(rec.tip, /no packets are captured or replayed/);
  assert.notEqual(rec.badge, L.sourceLabel("pcap").badge);
  assert.equal(L.sourceLabel("other").badge, "NO SOURCE");
});

test("insufficient-data and not-supported reasons are plain language and never alarming", () => {
  const one = L.plainReason({ outcome: "incomplete", reason: "insufficient data ..." });
  assert.match(one, /only one packet/i);
  assert.match(one, /still recorded/);
  const tail = L.plainReason({ outcome: "incomplete", post_close_tail: true, tail_of: 7 });
  assert.match(tail, /F7/);
  assert.match(tail, /leftover/);
  const v6 = L.plainReason({ outcome: "incompatible", reason: "IPv6 flow: S69 was trained on IPv4" });
  assert.match(v6, /IPv6/);
  assert.match(v6, /nothing about whether it is safe/);
  const unk = L.plainReason({ outcome: "unknown", reason: "outside the training range: Flow Duration" });
  assert.match(unk, /not, by themselves, a sign of an attack/);
  for (const r of [one, tail, v6, unk]) assert.doesNotMatch(r, /S69|CICFlowMeter|gate|feature/i, r);   // no jargon
  assert.equal(L.plainReason({ outcome: "benign" }), "");
  for (const reason of ["training-range reference still loading", "not a TCP/UDP flow",
    "impossible negative value in: X", "missing feature values", "something else"])
    assert.ok(L.plainReason({ outcome: "incompatible", reason }).length > 20, reason);
});

test("session phase keeps starting, capturing, stopping and stopped apart", () => {
  const live = (state, engine = "running") => ({ replay: { state: engine, source: "live:rawsocket" }, live: { state } });
  assert.equal(L.sessionPhase({ replay: { state: "idle" }, live: null }).phase, "off");
  assert.equal(L.sessionPhase(live("starting")).phase, "starting");
  assert.equal(L.sessionPhase(live("capturing")).phase, "capturing");
  assert.equal(L.sessionPhase(live("stopping", "running")).phase, "stopping");
  assert.equal(L.sessionPhase(live("capturing", "stopping")).phase, "stopping");     // engine already told to stop
  assert.equal(L.sessionPhase(live("stopped", "stopped")).phase, "stopped");
  assert.equal(L.sessionPhase(live("stopping")).running, true);
  assert.equal(L.sessionPhase(live("stopped", "stopped")).running, false);
  assert.equal(L.sessionPhase({ replay: { state: "running", source: "recorded:x" }, live: null }).phase, "replay");
});

test("integrity counters: zero is reassuring, non-zero is explained", () => {
  const ok = L.integrityNotes({ flows_dropped_backlog: 0, early_end_conflicts: 0 });
  assert.equal(ok.dropped, 0);
  assert.match(ok.droppedText, /No finished connection was skipped/);
  const bad = L.integrityNotes({ flows_dropped_backlog: 3, early_end_conflicts: 1 });
  assert.equal(bad.dropped, 3);
  assert.match(bad.droppedText, /3 finished connections were not checked/);
  assert.match(bad.splitsText, /1 connection carried on/);
  assert.deepEqual(L.integrityNotes(null), L.integrityNotes({}));
});
