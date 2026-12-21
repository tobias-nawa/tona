# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Behavioral Node ESM tests for Attempt 16 Domain 5 WebUI fixes (#1135)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_webui_behaviors import DOM_SHIM

REPO_ROOT = Path(__file__).resolve().parents[2]
JS_DIR = REPO_ROOT / "app" / "web" / "js"

SHIM_EXT = r"""
const origProto = Object.getPrototypeOf(globalThis.document.body);
origProto.matches = function matches(sel) { return this._matches(sel); };
origProto.addEventListener = function addEventListener(ev, fn) {
  if (!this.listeners.has(ev)) this.listeners.set(ev, []);
  this.listeners.get(ev).push(fn);
};
origProto.dispatchEvent = function dispatchEvent(ev) {
  for (const fn of [...(this.listeners.get(ev.type) || [])]) fn(ev);
};
"""

CANVAS_AND_SWITCH_TEST = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;
const okJson = (data) => ({ ok: true, status: 200, json: async () => data });
let fetchHandler = async () => okJson({});
globalThis.fetch = (url, init) => fetchHandler(url, init);

const { bodyNode } = await import(u("canvas-view.js"));
const { encode } = await import(u("canvas-codec.js"));
const { Canvas } = await import(u("canvas.js"));
const { ChatView } = await import(u("chat.js"));
const { queueStreamDelta } = await import(u("stream-buffer.js"));

// 1. Header-only table (omitted rows) and omitted fields render and encode without throwing.
const headerOnlyTable = { id: "w1", type: "table", title: "Header only", content: { columns: ["A", "B"] } };
const tableEl = bodyNode(headerOnlyTable, () => {});
assert.equal(tableEl.className, "tablewrap");
assert.equal(encode("table", headerOnlyTable.content), "A | B");
assert.equal(encode("table", {}), "");
assert.equal(encode("transcript", {}), "");
assert.equal(encode("keypoints", {}), "");
assert.equal(encode("text", null), "");
for (const w of [
  { id: "w2", type: "text", title: "Empty text", content: {} },
  { id: "w3", type: "transcript", title: "Empty tr", content: {} },
  { id: "w4", type: "keypoints", title: "Empty kp", content: {} },
  { id: "w5", type: "image", title: "Empty img", content: {} },
  { id: "w6", type: "audio", title: "Empty aud", content: {} },
]) {
  assert.ok(bodyNode(w, () => {}), `widget ${w.type} with empty content must render`);
}
const canvas = new Canvas({});
canvas.apply("c1", "Chat 1", { widgets: [headerOnlyTable], deleted: [], err: "" });
assert.equal(canvas.widgets.length, 1);

// 2. Switching chats mid-stream does not reload old chat, replace DOM, or leak mdTimer.
let reloadCalls = 0;
let autoCompactCalls = 0;
let onStreamingCalls = [];
const view = new ChatView({
  ensureChat: async () => "chat-a",
  updated: () => {},
  reload: async () => { reloadCalls += 1; },
  engineDown: () => {},
  onStreaming: (on) => onStreamingCalls.push(on),
});
view.show({ id: "chat-a", title: "Chat A", messages: [] });

let abortSignal = null;
let streamPromise = null;
let sendStarted;
const startedGate = new Promise((r) => { sendStarted = r; });

fetchHandler = async (url, init) => {
  if (url.includes("/compact")) { autoCompactCalls += 1; return okJson({}); }
  if (!url.includes("/messages")) return okJson({});
  abortSignal = init.signal;
  const encoder = new TextEncoder();
  const chunks = [
    encoder.encode('event: start\ndata: {"id":"chat-a","title":"Chat A"}\n\n'),
    encoder.encode('event: delta\ndata: {"text":"First chunk"}\n\n'),
    encoder.encode('event: delta\ndata: {"text":" second chunk"}\n\n'),
  ];
  let idx = 0;
  return {
    ok: true,
    status: 200,
    body: {
      getReader: () => ({
        async read() {
          if (idx < chunks.length) return { done: false, value: chunks[idx++] };
          sendStarted();
          return new Promise((_res, rej) => {
            if (abortSignal.aborted) {
              const e = new Error("Aborted");
              e.name = "AbortError";
              rej(e);
              return;
            }
            abortSignal.addEventListener("abort", () => {
              const e = new Error("Aborted");
              e.name = "AbortError";
              rej(e);
            });
          });
        },
        async cancel() {},
      }),
    },
  };
};

streamPromise = view.sendContent("hello");
await startedGate;
await new Promise((r) => setTimeout(r, 15));
assert.ok(view.controller, "stream must be active before chat switch");

// Simulate clicking another chat: cancelForSwitch() runs BEFORE show(chatB) while activeChatId is still chat-a.
view.cancelForSwitch();
await streamPromise;
assert.equal(reloadCalls, 0, "finishStream must not call reload(oldChat) after cancelForSwitch");
assert.equal(autoCompactCalls, 0, "finishStream must not auto-compact after cancelForSwitch");
assert.equal(view.controller, null, "controller cleared after switched stream finishes");
assert.equal(onStreamingCalls[onStreamingCalls.length - 1], false, "streaming state reset to false");

// Also verify mdTimer is cleared on early controller-mismatch return in finishStream.
let timerFired = false;
const fakeState = {
  id: "chat-a",
  controller: new AbortController(),
  switchGen: view.switchGen,
  mdTimer: setTimeout(() => { timerFired = true; }, 10),
  coalescer: { cancel() {} },
};
view.controller = new AbortController(); // different controller triggers early return
await view.finishStream(fakeState, "chat-a");
assert.equal(fakeState.mdTimer, 0, "mdTimer cleared on controller mismatch early return");
await new Promise((r) => setTimeout(r, 30));
assert.equal(timerFired, false, "cleared mdTimer must never fire");
view.controller = null;

// Verify queueStreamDelta + coalescer.cancel() also clears mdTimer cleanly.
const fakeAnswer = {
  li: globalThis.document.createElement("li"),
  text: globalThis.document.createElement("div"),
  prefill: null,
  thinking: null,
};
globalThis.document.body.append(fakeAnswer.li);
const { newStreamState } = await import(u("stream-buffer.js"));
const st = newStreamState({ id: "c", idx: 0, answer: fakeAnswer }, new Map(), () => {});
queueStreamDelta(st, { text: "one" });
st.coalescer.flushNow();
queueStreamDelta(st, { text: " two" });
await new Promise((r) => setTimeout(r, 15));
assert.ok(st.mdTimer !== 0, "throttled second delta schedules mdTimer");
st.coalescer.cancel();
assert.equal(st.mdTimer, 0, "coalescer.cancel clears mdTimer");
console.log("OK");
"""

APPROVAL_CALC_SCHED_I18N_TEST = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;
const elById = (id) => globalThis.document.getElementById(id);
const okJson = (data) => ({ ok: true, status: 200, json: async () => data });

let fetchHandler = async () => okJson({});
globalThis.fetch = (url, init) => fetchHandler(url, init);

const { previewLocale } = await import(u("i18n.js"));
const { buildScheduleApprovalCard } = await import(u("scheduled-approval.js"));
const { evalCalc } = await import(u("calc-eval.js"));
const { Scheduled } = await import(u("scheduled.js"));
const { typeName } = await import(u("sources-view.js"));
const { canvasTitleFrom } = await import(u("chat-actions.js"));

const EN_STRINGS = {
  "nav.scheduled": "Scheduled",
  "common.delete": "Delete",
  "scheduled.approval_eyebrow": "Schedule approval",
  "scheduled.approval_title": "Schedule these?",
  "scheduled.dont_schedule": "Don't schedule",
  "scheduled.schedule_btn": "Schedule",
  "scheduled.not_scheduled": "Not scheduled",
  "scheduled.approved_one": "Approved 1 entry.",
  "scheduled.approved_other": "Approved {count} entries.",
  "scheduled.declined_detail": "Declined. Nothing was added to Scheduled.",
  "scheduled.approval_delete_title": "Delete scheduled entry?",
  "scheduled.keep_entry": "Keep entry",
  "scheduled.deleted_heading": "Deleted",
  "scheduled.not_deleted": "Not deleted",
  "scheduled.deleted_one": "Deleted 1 entry.",
  "scheduled.deleted_other": "Deleted {count} entries.",
  "scheduled.approval_pause_title": "Pause scheduled entry?",
  "scheduled.pause": "Pause",
  "scheduled.keep_active": "Keep active",
  "scheduled.paused": "Paused",
  "scheduled.not_paused": "Not paused",
  "scheduled.paused_one": "Paused 1 entry.",
  "scheduled.paused_other": "Paused {count} entries.",
  "scheduled.approval_resume_title": "Resume scheduled entry?",
  "scheduled.resume": "Resume",
  "scheduled.keep_paused": "Keep paused",
  "scheduled.resumed_heading": "Resumed",
  "scheduled.not_resumed": "Not resumed",
  "scheduled.resumed_one": "Resumed 1 entry.",
  "scheduled.resumed_other": "Resumed {count} entries.",
  "scheduled.declined_unchanged": "Declined. Nothing was changed.",
  "sources.type_image": "Image",
  "sources.type_file": "File",
  "chat.default_note_name": "Chat note",
};

const DE_STRINGS = {
  "sources.type_image": "Bild",
  "sources.type_file": "Datei",
  "chat.default_note_name": "Chat-Notiz",
  "scheduled.approval_delete_title": "Geplanten Eintrag löschen?",
  "common.delete": "Löschen",
  "scheduled.keep_entry": "Behalten",
};

fetchHandler = async (url) => {
  if (url.includes("/api/i18n")) return okJson({ locale: "en", locales: [{ code: "en" }], strings: EN_STRINGS });
  return okJson({ ok: true });
};
await previewLocale("en");

// 3. schedule_approval respects data.action for delete, pause, resume, and add.
const sampleItem = { title: "Weekly report", kind: "reminder", when_summary: "Mon 09:00", missed_policy: "catch_up" };
const actionCases = [
  [
    "add", "Schedule these?", "Schedule", "Don't schedule",
    "Scheduled", "Approved 1 entry.", "Not scheduled", "Declined. Nothing was added to Scheduled.",
  ],
  [
    "delete", "Delete scheduled entry?", "Delete", "Keep entry",
    "Deleted", "Deleted 1 entry.", "Not deleted", "Declined. Nothing was changed.",
  ],
  [
    "pause", "Pause scheduled entry?", "Pause", "Keep active",
    "Paused", "Paused 1 entry.", "Not paused", "Declined. Nothing was changed.",
  ],
  [
    "resume", "Resume scheduled entry?", "Resume", "Keep paused",
    "Resumed", "Resumed 1 entry.", "Not resumed", "Declined. Nothing was changed.",
  ],
];
for (const [action, title, allowTxt, declineTxt, appHead, appDetail, decHead, decDetail] of actionCases) {
  const approveCard = buildScheduleApprovalCard({ id: `a-${action}`, action, items: [sampleItem] });
  assert.equal(approveCard.dataset.approvalAction, action);
  assert.equal(approveCard.querySelector(".sched-card-title").textContent, title);
  assert.equal(approveCard.querySelector(".send").textContent, allowTxt);
  assert.equal(approveCard.querySelector(".ghost").textContent, declineTxt);
  approveCard.querySelector(".send").click();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(approveCard.querySelector(".sched-card-title").textContent, appHead);
  assert.equal(approveCard.querySelector(".sched-card-status").textContent, appDetail);

  const declineCard = buildScheduleApprovalCard({ id: `d-${action}`, action, items: [sampleItem] });
  declineCard.querySelector(".ghost").click();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(declineCard.querySelector(".sched-card-title").textContent, decHead);
  assert.equal(declineCard.querySelector(".sched-card-status").textContent, decDetail);
}

// Default/omitted action falls back to "add".
const omittedCard = buildScheduleApprovalCard({ id: "omitted", items: [sampleItem] });
assert.equal(omittedCard.dataset.approvalAction, "add");
assert.equal(omittedCard.querySelector(".sched-card-title").textContent, "Schedule these?");

// 4. Calculator round() uses half-away-from-zero matching Go math.Round.
for (const [expr, expected] of [
  ["round(-2.5)", "-3"],
  ["round(-0.5)", "-1"],
  ["round(-1.25, 1)", "-1.3"],
  ["round(-0.4)", "0"],
  ["round(2.5)", "3"],
  ["round(0.5)", "1"],
  ["round(1.25, 1)", "1.3"],
  ["round(-0.49999999999999994)", "0"],
]) {
  const res = evalCalc(expr);
  assert.equal(res.ok, true, `${expr} failed: ${res.error}`);
  assert.equal(res.formatted, expected, `${expr}: got ${res.formatted}, want ${expected}`);
}

// 5. Scheduled.openView switches away from "batch" (and mismatched filters) before onOpenView().
const filterAtOpenView = [];
let showBatchEvents = [];
const sched = new Scheduled({
  onOpenView: () => filterAtOpenView.push(sched.filter),
  onOpenNote: () => {},
  onBack: () => {},
  onShowBatch: (on) => showBatchEvents.push(on),
  onDrawerOpen: () => {},
});
sched.items = [
  {
    id: "r1", title: "Pay rent", kind: "reminder", creator: "you",
    creator_label: "You", when_label: "Now", when_sub: "09:00", paused: false,
  },
];
sched.due = [{ id: "r1", title: "Pay rent", when_label: "Now", when_sub: "09:00" }];

sched.setFilter("batch");
assert.equal(sched.filter, "batch");
assert.equal(elById("sched-reminders-pane").hidden, true);
assert.equal(elById("batch-jobs-pane").hidden, false);

// Clicking due-open switches out of batch BEFORE onOpenView() runs.
elById("due-open").click();
assert.equal(filterAtOpenView.at(-1), "all", "due-open must reset batch filter before onOpenView");
assert.equal(sched.filter, "all");
assert.equal(elById("sched-reminders-pane").hidden, false);
assert.equal(elById("batch-jobs-pane").hidden, true);
assert.equal(sched.highlightID, "r1");

// Clicking catchup-open from batch also switches to "all" before onOpenView().
sched.setFilter("batch");
elById("catchup-open").click();
assert.equal(filterAtOpenView.at(-1), "all", "catchup-open must reset batch filter before onOpenView");

// Opening a highlighted reminder while on "paused" filter resets to "all" before onOpenView().
sched.setFilter("paused");
sched.openView("r1");
assert.equal(filterAtOpenView[filterAtOpenView.length - 1], "all", "hidden highlight must reset filter to all");

// Opening Scheduled without highlight or showReminders (rail click) preserves batch filter.
sched.setFilter("batch");
sched.openView("");
assert.equal(filterAtOpenView[filterAtOpenView.length - 1], "batch", "plain Scheduled nav preserves batch filter");

// 6. Localized "Image", "File", and "Chat note" resolve via i18n.
assert.equal(typeName("photo.jpg"), "Image");
assert.equal(typeName("screenshot.png"), "Image");
assert.equal(typeName("README"), "File");
assert.equal(canvasTitleFrom(""), "Chat note");
assert.equal(canvasTitleFrom("```\ncode\n```"), "Chat note");

fetchHandler = async () => okJson({ locale: "de", locales: [{ code: "de" }], strings: DE_STRINGS });
await previewLocale("de");
assert.equal(typeName("photo.jpg"), "Bild");
assert.equal(typeName("README"), "Datei");
assert.equal(canvasTitleFrom(""), "Chat-Notiz");
const deDel = buildScheduleApprovalCard({ id: "de-del", action: "delete", items: [sampleItem] });
assert.equal(deDel.querySelector(".sched-card-title").textContent, "Geplanten Eintrag löschen?");
assert.equal(deDel.querySelector(".send").textContent, "Löschen");
assert.equal(deDel.querySelector(".ghost").textContent, "Behalten");
console.log("OK");
"""


def _run_node(script: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed in PATH")
    proc = subprocess.run(
        [node, "--input-type=module", "-e", DOM_SHIM + "\n" + SHIM_EXT + "\n" + script, str(JS_DIR)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node behavioral test failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_canvas_omitted_fields_and_stream_switch_guards() -> None:
    _run_node(CANVAS_AND_SWITCH_TEST)


def test_schedule_approval_calc_round_open_view_and_i18n() -> None:
    _run_node(APPROVAL_CALC_SCHED_I18N_TEST)


def test_main_open_chat_orders_show_before_safe_canvas_and_guards_reload() -> None:
    src = (JS_DIR / "main.js").read_text(encoding="utf-8")
    open_match = re.search(r"async function openChat\(id, isReload = false\)\s*\{([\s\S]*?)\n\}", src)
    assert open_match, "openChat function missing from main.js"
    body = open_match.group(1)
    assert "if (isReload && openAbort && !openIsReload)" in body, (
        "openChat must guard background reload against user switch"
    )
    show_pos = body.find("view.show(chat)")
    canvas_pos = body.find("canvas.apply(id, displayTitle(chat.title), canvasState)")
    assert show_pos != -1 and canvas_pos != -1 and show_pos < canvas_pos, "view.show(chat) must run before canvas.apply"
    assert re.search(r"try\s*\{\s*canvas\.apply\(id, displayTitle\(chat\.title\), canvasState\);", body), (
        "canvas.apply must be wrapped in try/catch"
    )
