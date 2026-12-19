# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Behavioral Node ESM tests for Attempt 19 Domain 5 WebUI fixes (#1191)."""

import shutil
import subprocess
from pathlib import Path

import pytest
from test_webui_a18_behaviors import SHIM_EXT
from test_webui_behaviors import DOM_SHIM

REPO_ROOT = Path(__file__).resolve().parents[2]
JS_DIR = REPO_ROOT / "app" / "web" / "js"

JS_HELPERS = r"""
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;
const el = (id) => globalThis.document.getElementById(id);
const okJson = (data) => ({ ok: true, status: 200, json: async () => data });
const errJson = (status, message) => ({ ok: false, status, json: async () => ({ error: "err", message }) });
const deferred = () => {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
};
const sseBody = (events) => {
  const txt = events.map(([n, d]) => `event: ${n}\ndata: ${JSON.stringify(d)}\n\n`).join("");
  const bytes = new TextEncoder().encode(txt);
  let sent = false;
  return {
    getReader() {
      return {
        async read() {
          if (sent) return { done: true, value: undefined };
          sent = true;
          return { done: false, value: bytes };
        },
        async cancel() {},
      };
    },
  };
};
"""

CHAT_QUEUE_NEW_CHAT_TEST = r"""
const sentPayloads = [];
globalThis.fetch = async (url, init) => {
  if (String(url).includes("/messages")) {
    sentPayloads.push(JSON.parse(init.body));
    return {
      ok: true, status: 200,
      body: sseBody([["start", { id: "c-new", title: "New" }], ["done", { role: "assistant", content: "ok" }]]),
    };
  }
  return okJson({});
};

const { ChatView } = await import(u("chat.js"));

// 1a. Queued message + attachment during ensureChat() survive show(chat, { preserveQueue: true }).
let gate = deferred();
let currentId = null;
let view;
view = new ChatView({
  ensureChat: async () => {
    if (currentId) return currentId;
    const chat = await gate.promise;
    currentId = chat.id;
    view.show(chat, { preserveQueue: true });
    return chat.id;
  },
  updated: () => {}, reload: async () => {}, engineDown: () => {}, onStreaming: () => {},
});
const att1 = { name: "a.txt", kind: "text", mime: "text/plain", text: "alpha" };
const att2 = { name: "b.txt", kind: "text", mime: "text/plain", text: "beta" };
el("input").value = "msg-1";
view.attach.restore([att1]);
const p1 = view.submit();
await Promise.resolve();
assert.equal(view.starting, true);
el("input").value = "msg-2";
view.attach.restore([att2]);
await view.submit();
assert.equal(view.queue.items.length, 1);
assert.equal(view.queue.items[0].attachments[0].name, "b.txt");
gate.resolve({ id: "c-new", title: "New chat", messages: [] });
await p1;
assert.equal(sentPayloads.length, 2, "both msg-1 and queued msg-2 must be sent");
assert.equal(sentPayloads[0].content, "msg-1");
assert.equal(sentPayloads[0].attachments[0].name, "a.txt");
assert.equal(sentPayloads[1].content, "msg-2");
assert.equal(sentPayloads[1].attachments[0].name, "b.txt");

// 1b. Normal chat switch still clears queued messages.
view.queue.push({ content: "stale-queued", attachments: [] });
view.show({ id: "c-other", title: "Other", messages: [] });
assert.equal(view.queue.hasItems(), false);

// 1c. ensureChat() failure restores msg-1 + attachment into empty composer while keeping msg-2 queued.
gate = deferred();
const view2 = new ChatView({
  ensureChat: async () => gate.promise,
  updated: () => {}, reload: async () => {}, engineDown: () => {}, onStreaming: () => {},
});
el("input").value = "first-fail";
view2.attach.restore([att1]);
const pFail = view2.submit();
await Promise.resolve();
el("input").value = "second-queued";
view2.attach.restore([att2]);
await view2.submit();
gate.reject(new Error("create failed"));
await pFail;
assert.equal(el("input").value, "first-fail");
assert.equal(view2.attach.items[0].name, "a.txt");
assert.deepEqual(view2.queue.items.map((x) => x.content), ["second-queued"]);
assert.equal(el("notice").textContent, "create failed");

// 1d. ensureChat() failure while user already typed msg-3 preserves msg-3 and unshifts msg-1 ahead of msg-2.
gate = deferred();
const view3 = new ChatView({
  ensureChat: async () => gate.promise,
  updated: () => {}, reload: async () => {}, engineDown: () => {}, onStreaming: () => {},
});
el("input").value = "first-busy";
view3.attach.restore([att1]);
const pFail2 = view3.submit();
await Promise.resolve();
el("input").value = "second-busy";
await view3.submit();
el("input").value = "third-draft";
gate.reject(new Error("offline"));
await pFail2;
assert.equal(el("input").value, "third-draft");
assert.deepEqual(view3.queue.items.map((x) => x.content), ["first-busy", "second-busy"]);
assert.equal(view3.queue.items[0].attachments[0].name, "a.txt");
assert.ok(readFileSync(`${jsDir}/main.js`, "utf8").includes("view.show(chat, { preserveQueue: true })"));
console.log("OK");
"""

SEARCH_FAILING_CHAT_HIT_TEST = r"""
const { createRouter } = await import(u("router.js"));
const { Search } = await import(u("search.js"));

const app = el("app");
app.dataset.section = "chats";
const router = createRouter();
let shouldFail = true;
router.register("chats", async ({ id }) => {
  if (shouldFail) {
    if (app.dataset.section === "search") router.emit("search:notice", `Chat ${id} not found`);
    return;
  }
  router.selectTab("chats");
});

let closeCount = 0;
const search = new Search((hit) => router.navigate({ section: "chats", id: hit.src }), {
  onOpenView: () => router.setSection("search"),
  onCloseView: () => { closeCount += 1; router.setSection("chats"); },
  router,
});

search.open();
search.show([{ kind: "chat", src: "missing-chat", title: "Deleted Chat", snippet: "match" }], "Deleted");
search.pick(0);
await new Promise((r) => setTimeout(r, 10));
assert.equal(app.dataset.section, "search");
assert.equal(search.active, true);
assert.equal(el("search-notice").hidden, false);
assert.equal(el("search-notice").textContent, "Chat missing-chat not found");

const esc = {
  type: "keydown", key: "Escape", defaultPrevented: false,
  preventDefault() { this.defaultPrevented = true; },
};
globalThis.document.dispatchEvent(esc);
assert.equal(esc.defaultPrevented, true);
assert.equal(closeCount, 1);
assert.equal(app.dataset.section, "chats");
assert.equal(el("search-notice").hidden, true);

search.open();
search.show([{ kind: "chat", src: "missing-2", title: "Gone", snippet: "match" }], "Gone");
search.pick(0);
await new Promise((r) => setTimeout(r, 10));
search.active = false;
el("search-close").click();
assert.equal(closeCount, 2);
assert.equal(app.dataset.section, "chats");

shouldFail = false;
search.open();
search.show([{ kind: "chat", src: "ok-chat", title: "Good Chat", snippet: "match" }], "Good");
search.pick(0);
await new Promise((r) => setTimeout(r, 10));
assert.equal(app.dataset.section, "chats");
assert.equal(search.active, false);
const mainSrc = readFileSync(`${jsDir}/main.js`, "utf8");
assert.ok(mainSrc.includes('emit("search:notice", msg)'));
assert.ok(mainSrc.includes("reportOpenChatError(err.message)"));
console.log("OK");
"""

NOTES_HISTORY_STALE_TEST = r"""
let versionsGate = null;
let failVersions = false;
const versionsByPath = {
  NoteA: [
    { id: "v3", time: "2026-05-03T10:00:00Z", size: 30 },
    { id: "v2", time: "2026-05-02T10:00:00Z", size: 20 },
    { id: "v1", time: "2026-05-01T10:00:00Z", size: 10 },
  ],
  NoteB: [
    { id: "b2", time: "2026-05-04T10:00:00Z", size: 40 },
    { id: "b1", time: "2026-05-03T10:00:00Z", size: 15 },
  ],
};
globalThis.fetch = async (url) => {
  const s = String(url);
  if (s.includes("/api/notes/page?")) {
    const p = new URL(s, "http://127.0.0.1").searchParams.get("path");
    return okJson({ path: p, name: p, text: `Body of ${p}`, rev: 1, links: [], backlinks: [] });
  }
  if (s.includes("/api/notes/versions?")) {
    const p = new URL(s, "http://127.0.0.1").searchParams.get("path");
    if (versionsGate) await versionsGate.promise;
    if (failVersions) return errJson(500, "versions failed");
    return okJson({ versions: versionsByPath[p] || [] });
  }
  if (s.includes("/api/notes/version?")) return okJson({ text: "snapshot text" });
  return okJson({ tree: [], messages: [] });
};

const { Notes } = await import(u("notes.js"));
const notes = new Notes(() => {});

await notes.load("NoteA");
await new Promise((r) => setTimeout(r, 15));
assert.equal(notes.versionHistory.versions.length, 3);
assert.equal(el("note-versions-count").textContent, "3 versions");

versionsGate = deferred();
await notes.load("NoteB");
assert.equal(notes.versionHistory.versions.length, 0);
assert.equal(el("note-versions-count").textContent, "0 versions");

failVersions = true;
versionsGate.resolve();
versionsGate = null;
await new Promise((r) => setTimeout(r, 15));
assert.equal(notes.versionHistory.versions.length, 0);
assert.equal(el("note-versions-count").textContent, "0 versions");
assert.equal(el("note-notice").textContent, "versions failed");

el("note-history-bar").hidden = true;
await notes.versionHistory.open();
assert.equal(notes.versionHistory.active, false);
assert.equal(el("note-history-bar").hidden, true);
assert.equal(el("note-versions-open").getAttribute("aria-expanded"), "false");

failVersions = false;
await notes.versionHistory.open();
assert.equal(notes.versionHistory.active, true);
assert.equal(notes.versionHistory.versions.length, 2);
assert.equal(el("note-versions-count").textContent, "2 versions");
assert.equal(el("note-history-bar").hidden, false);
console.log("OK");
"""

TODO_PLANNER_STALE_PROPOSAL_TEST = r"""
let failList = false;
let failPropose = false;
const applyCalls = [];
globalThis.fetch = async (url, init) => {
  const s = String(url);
  if (s.includes("/api/todos?view=all")) {
    if (failList) return errJson(500, "list down");
    return okJson({ todos: [{ id: "t1", title: "Task 1" }, { id: "t2", title: "Task 2" }] });
  }
  if (s === "/api/todos/plan/propose") {
    if (failPropose) return errJson(500, "propose down");
    return okJson({ focus_ids: ["t1"], defer_ids: ["t2"], note: "Focus on Task 1" });
  }
  if (s === "/api/todos/plan/apply") {
    applyCalls.push(JSON.parse(init.body));
    return okJson({ applied: 1 });
  }
  return okJson({});
};

const { TodoPlanner } = await import(u("todos-plan.js"));
let appliedRes = null;
const planner = new TodoPlanner({ onCancel: () => {}, onApplied: (res) => { appliedRes = res; } });
el("todo-plan-workspace").hidden = false;

await planner.open();
assert.deepEqual(planner.proposal.focus_ids, ["t1"]);
assert.equal(el("todo-plan-apply").disabled, false);

planner.cancel();
failList = true;
await planner.open();
assert.equal(planner.proposal, null);
assert.equal(el("todo-plan-apply").disabled, true);
assert.equal(el("todo-plan-note").textContent, "list down");
await planner.apply();
assert.equal(applyCalls.length, 0);

failList = false;
failPropose = true;
await planner.open();
assert.equal(planner.proposal, null);
assert.equal(el("todo-plan-apply").disabled, true);
assert.equal(el("todo-plan-note").textContent, "propose down");
await planner.apply();
assert.equal(applyCalls.length, 0);

failPropose = false;
await planner.open();
assert.equal(el("todo-plan-apply").disabled, false);
await planner.apply();
assert.equal(applyCalls.length, 1);
assert.deepEqual(applyCalls[0], { focus_ids: ["t1"], defer_ids: ["t2"] });
assert.deepEqual(appliedRes, { applied: 1 });
console.log("OK");
"""

DOC_CHAT_CONTEXT_RETRY_TEST = r"""
let mode = "create-fail";
const sent = [];
globalThis.fetch = async (url, init) => {
  const s = String(url);
  if (s === "/api/chats" && init?.method === "POST") {
    return mode === "create-fail" ? errJson(500, "chat create fail") : okJson({ id: "doc-chat-1" });
  }
  if (s.includes("/messages")) {
    sent.push(JSON.parse(init.body));
    if (mode === "http-fail") return errJson(503, "engine down");
    if (mode === "sse-error") {
      return { ok: true, status: 200, body: sseBody([["error", { message: "stream failed" }]]) };
    }
    return { ok: true, status: 200, body: sseBody([["delta", { text: "Total is 42 EUR." }]]) };
  }
  return okJson({});
};

const { DocumentsChat } = await import(u("documents-chat.js"));
const doc = {
  id: "doc-42", title: "Invoice 42", orig_name: "invoice-42.pdf",
  summary: "Electricity invoice", pages: [{ n: 1, text: "Amount due: 42 EUR by June 1." }],
};
const dc = new DocumentsChat({ getDoc: () => doc, openChat: () => {}, onNotice: () => {} });

// The message is the question; the document travels as a text attachment named after it, on every turn (the server
// keeps text attachments only on the current message), so a retry after any failure and a follow-up both carry it
const carries = (body, question) =>
  body.content === question &&
  body.attachments?.length === 1 &&
  body.attachments[0].kind === "text" &&
  body.attachments[0].name === "Invoice 42" &&
  body.attachments[0].text.includes('Document: "Invoice 42"') &&
  body.attachments[0].text.includes("Amount due: 42 EUR");

el("doc-chat-input").value = "What is the amount?";
await dc.submit();
assert.equal(sent.length, 0);

const steps = [
  ["http-fail", "Retry amount?"],
  ["sse-error", "Retry after 503?"],
  ["ok", "Retry after SSE error?"],
  ["ok", "When is it due?"],
];
for (const [m, q] of steps) {
  mode = m;
  el("doc-chat-input").value = q;
  await dc.submit();
  assert.ok(carries(sent.at(-1), q), `turn "${q}" carries the document: ${JSON.stringify(sent.at(-1))}`);
}
console.log("OK");
"""

CLOCK_FIRE_BACKOFF_TEST = r"""
let fakeNow = 100_000;
Date.now = () => fakeNow;
let fireFail = true;
let fireCalls = 0;
globalThis.fetch = async (url, init) => {
  if (String(url).endsWith("/clock/fire") && init?.method === "POST") {
    fireCalls += 1;
    if (fireFail) return errJson(500, "fire backend error");
    return okJson({
      fired: true,
      widget: {
        id: "w-clk-1", type: "clock", title: "Timer", rev: 2,
        content: { clock: { mode: "timer", duration_sec: 10, running: false, fired: true, target_at: 99_000 } },
      },
    });
  }
  return okJson({ widgets: [], deleted: [] });
};

const { Canvas } = await import(u("canvas.js"));
const fmt = await import(u("canvas-clock-fmt.js"));
const { FIRE_BASE_BACKOFF_MS, FIRE_MAX_ATTEMPTS, clearClockFireRetries, createClockFireTrigger } = fmt;

const canvas = new Canvas({});
canvas.chat = "chat-1";
const clk = { mode: "timer", duration_sec: 10, running: true, started_at: 89_000, target_at: 99_000, fired: false };
const expired = { id: "w-clk-1", type: "clock", title: "Timer", rev: 1, content: { clock: clk } };
canvas.widgets = [expired];
const trigger = createClockFireTrigger(expired, expired.content.clock, { onFire: (w) => canvas.fireClock(w) });

await trigger();
assert.equal(fireCalls, 1);
assert.equal(el("cv-notice").textContent, "fire backend error");

for (let dt = 100; dt < FIRE_BASE_BACKOFF_MS; dt += 100) {
  fakeNow = 100_000 + dt;
  await trigger();
}
assert.equal(fireCalls, 1, "no retry storm during 2s backoff");

fakeNow = 102_000;
await trigger();
assert.equal(fireCalls, 2);
fakeNow = 105_900;
await trigger();
assert.equal(fireCalls, 2);
fakeNow = 106_000;
await trigger();
assert.equal(fireCalls, 3);
fakeNow = 114_000;
await trigger();
assert.equal(fireCalls, 4);
fakeNow = 130_000;
await trigger();
assert.equal(fireCalls, FIRE_MAX_ATTEMPTS);
fakeNow = 250_000;
await trigger();
assert.equal(fireCalls, FIRE_MAX_ATTEMPTS);

fireFail = false;
fireCalls = 0;
const restarted = { ...expired, content: { clock: { ...expired.content.clock, target_at: 300_000 } } };
canvas.widgets = [restarted];
clearClockFireRetries(restarted.id, `${restarted.id}:300000`);
const trigger2 = createClockFireTrigger(restarted, restarted.content.clock, { onFire: (w) => canvas.fireClock(w) });
fakeNow = 301_000;
await trigger2();
assert.equal(fireCalls, 1);
assert.equal(canvas.widgets[0].content.clock.fired, true);
fakeNow += 60_000;
await trigger2();
assert.equal(fireCalls, 1);
console.log("OK");
"""


def _run_node(script: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed in PATH")
    full = "\n".join([DOM_SHIM, SHIM_EXT, JS_HELPERS, script])
    proc = subprocess.run(
        [node, "--input-type=module", "-e", full, str(JS_DIR)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"node behavioral test failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_chat_queue_preserved_during_new_chat_and_restored_on_error() -> None:
    _run_node(CHAT_QUEUE_NEW_CHAT_TEST)


def test_search_back_and_escape_survive_failing_chat_hit() -> None:
    _run_node(SEARCH_FAILING_CHAT_HIT_TEST)


def test_notes_history_clears_stale_versions_on_page_change_and_error() -> None:
    _run_node(NOTES_HISTORY_STALE_TEST)


def test_todo_planner_resets_proposal_and_disables_apply_on_error() -> None:
    _run_node(TODO_PLANNER_STALE_PROPOSAL_TEST)


def test_documents_chat_retains_context_after_failed_first_turn() -> None:
    _run_node(DOC_CHAT_CONTEXT_RETRY_TEST)


def test_clock_fire_backoff_and_reset_on_failure() -> None:
    _run_node(CLOCK_FIRE_BACKOFF_TEST)
