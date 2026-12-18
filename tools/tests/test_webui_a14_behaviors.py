# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Behavioral Node ESM tests for WebUI state, routing, and stream fixes (#1097)."""

import shutil
import subprocess
from pathlib import Path

import pytest
from test_webui_behaviors import DOM_SHIM

REPO_ROOT = Path(__file__).resolve().parents[2]
JS_DIR = REPO_ROOT / "app" / "web" / "js"

CANVAS_NOTES_QUEUE_TEST = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;

const deferred = () => {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
};

const sseBody = (events) => {
  const txt = events.map(([name, data]) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`).join("");
  const enc = new TextEncoder().encode(txt);
  let sent = false;
  return {
    getReader() {
      return {
        async read() {
          if (sent) return { done: true, value: undefined };
          sent = true;
          return { done: false, value: enc };
        },
        async cancel() {},
      };
    },
  };
};

let fetchHandler = async () => ({ ok: true, status: 200, json: async () => ({}) });
globalThis.fetch = (url, init) => fetchHandler(url, init);

const { Canvas } = await import(u("canvas.js"));
const { NotesChat } = await import(u("notes-chat.js"));
const { ChatView } = await import(u("chat.js"));
const { NotesHistory } = await import(u("notes-history.js"));

// 1. Canvas.open() does not mutate chat/widgets before await, and fetch() respects AbortSignal.
const mkW = (id, title) => ({ id, type: "text", title, content: { text: "" } });
const canvas = new Canvas({});
canvas.apply("chat-a", "Chat A", { widgets: [mkW("w-a", "A")], deleted: [] });
const cd1 = deferred();
let gotSignal = null;
fetchHandler = async (_url, init) => {
  gotSignal = init?.signal || null;
  return { ok: true, status: 200, json: async () => cd1.promise };
};
const openB = canvas.open("chat-b", "Chat B");
assert.equal(canvas.chat, "chat-a", "Canvas.open must not mutate chat before fetch resolves");
assert.equal(canvas.widgets[0].id, "w-a", "Canvas.open must keep previous widgets while loading");
canvas.apply("chat-c", "Chat C", { widgets: [mkW("w-c", "C")], deleted: [] });
cd1.resolve({ widgets: [mkW("w-b", "B")], deleted: [] });
await openB;
assert.equal(canvas.chat, "chat-c", "stale Canvas.open must not overwrite newer apply");
assert.equal(canvas.widgets[0].id, "w-c");

const ac = new AbortController();
fetchHandler = async (_url, init) => {
  gotSignal = init?.signal;
  const err = new Error("aborted");
  err.name = "AbortError";
  throw err;
};
await assert.rejects(() => canvas.fetch("chat-d", ac.signal), { name: "AbortError" });
assert.equal(gotSignal, ac.signal, "canvas.fetch must forward AbortSignal to api.list");

// 2. NotesChat.reset() sends the active note page path to POST /api/notes/chat/reset.
const resetCalls = [];
fetchHandler = async (url, init) => {
  resetCalls.push({ url, body: init?.body ? JSON.parse(init.body) : null });
  return { ok: true, status: 204, json: async () => null };
};
let activePage = "Private/Secret";
const notesChat = new NotesChat({ page: () => activePage, changed: async () => {}, screen: () => {} });
await notesChat.reset();
assert.deepEqual(resetCalls[0], { url: "/api/notes/chat/reset", body: { page: "Private/Secret" } });
activePage = "";
await notesChat.reset();
assert.deepEqual(resetCalls[1], { url: "/api/notes/chat/reset", body: {} });

// 3. ChatView.afterStream() keeps queued messages and error notice after SSE error or HTTP error.
const sentContents = [];
const view = new ChatView({
  ensureChat: async () => "c1",
  updated: () => {},
  reload: async () => {},
  engineDown: () => {},
  onStreaming: () => {},
});
view.show({ id: "c1", title: "T", messages: [] });

// 3a. SSE error frame does not auto-drain queued message.
const sseGate = deferred();
fetchHandler = async (url, init) => {
  if (url === "/api/chats/c1/messages") {
    const parsed = JSON.parse(init.body);
    sentContents.push(parsed.content);
    await sseGate.promise;
    return {
      ok: true,
      status: 200,
      body: sseBody([
        ["start", { id: "c1", title: "T" }],
        ["error", { error: "backend_error", message: "Backend crashed" }],
      ]),
    };
  }
  return { ok: true, status: 200, json: async () => ({}) };
};
const pErr = view.sendContent("first");
await Promise.resolve();
view.queue.push({ content: "queued-after-sse-error", attachments: [] });
sseGate.resolve();
await pErr;
assert.deepEqual(sentContents, ["first"], "SSE error must not auto-drain queued message");
assert.equal(view.queue.hasItems(), true, "queued message stays in queue after SSE error");
assert.equal(globalThis.document.getElementById("notice").textContent, "Backend crashed");

// 3b. HTTP engine_down error does not auto-drain queued message; the engine banner, not a notice, says how to start.
sentContents.length = 0;
view.queue.clear();
const httpGate = deferred();
fetchHandler = async (url, init) => {
  if (url === "/api/chats/c1/messages") {
    sentContents.push(JSON.parse(init.body).content);
    await httpGate.promise;
    return { ok: false, status: 503, json: async () => ({ error: "engine_down", message: "Engine offline" }) };
  }
  return { ok: true, status: 200, json: async () => ({}) };
};
const pDown = view.sendContent("second");
await Promise.resolve();
view.queue.push({ content: "queued-after-http-error", attachments: [] });
httpGate.resolve();
await pDown;
assert.deepEqual(sentContents, ["second"], "HTTP error must not auto-drain queued message");
assert.equal(view.queue.hasItems(), true, "queued message stays in queue after HTTP error");
assert.equal(globalThis.document.getElementById("notice").textContent, "");

// 3c. Normal stream completion still drains the queue.
sentContents.length = 0;
const okGate = deferred();
fetchHandler = async (url, init) => {
  if (url === "/api/chats/c1/messages") {
    const body = JSON.parse(init.body);
    sentContents.push(body.content);
    if (body.content === "third") await okGate.promise;
    return {
      ok: true,
      status: 200,
      body: sseBody([
        ["start", { id: "c1", title: "T" }],
        ["delta", { text: "ok" }],
        ["done", { role: "assistant", content: "ok" }],
      ]),
    };
  }
  return { ok: true, status: 200, json: async () => ({}) };
};
const pOk = view.sendContent("third");
await Promise.resolve();
okGate.resolve();
await pOk;
assert.deepEqual(sentContents, ["third", "queued-after-http-error"], "normal completion still drains queue");
assert.equal(view.queue.hasItems(), false);

// 4. NotesHistory.open() aborts cleanly when page changes or close() runs during settle() or refreshVersions().
const settleGate = deferred();
let exitEditCalls = 0;
const hist = new NotesHistory({
  settle: () => settleGate.promise,
  refreshVersions: async () => {},
  exitEdit: () => { exitEditCalls += 1; },
  renderSnapshot: () => {},
  onRestore: async () => {},
  onExit: () => {},
  onError: () => {},
});
hist.setVersions("NoteA", [{ id: "v1", time: "2026-01-01T00:00:00Z", size: 10 }]);
globalThis.document.getElementById("note-history-bar").hidden = true;
const openDuringSettle = hist.open();
hist.close(false, "NoteB");
settleGate.resolve(true);
await openDuringSettle;
assert.equal(hist.active, false, "page switch during settle must not activate history");
assert.equal(exitEditCalls, 0);
assert.equal(globalThis.document.getElementById("note-history-bar").hidden, true);

const refreshGate = deferred();
const hist2 = new NotesHistory({
  settle: async () => true,
  refreshVersions: () => refreshGate.promise,
  exitEdit: () => { exitEditCalls += 1; },
  renderSnapshot: () => {},
  onRestore: async () => {},
  onExit: () => {},
  onError: () => {},
});
hist2.setVersions("NoteA", [{ id: "v1", time: "2026-01-01T00:00:00Z", size: 10 }]);
globalThis.document.getElementById("note-history-bar").hidden = true;
const openDuringRefresh = hist2.open();
await Promise.resolve();
hist2.setVersions("NoteB", [{ id: "v2", time: "2026-01-01T00:00:00Z", size: 10 }]);
refreshGate.resolve();
await openDuringRefresh;
assert.equal(hist2.active, false, "page change during refreshVersions must not activate history");
assert.equal(exitEditCalls, 0);
assert.equal(globalThis.document.getElementById("note-history-bar").hidden, true);
console.log("OK");
"""

ROUTER_GRAPH_TODOS_TEST = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;

const deferred = () => {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
};

let fetchHandler = async () => ({ ok: true, status: 200, json: async () => ({}) });
globalThis.fetch = (url, init) => fetchHandler(url, init);
globalThis.getComputedStyle = () => ({ display: "block" });

const { createRouter } = await import(u("router.js"));
const { Notes } = await import(u("notes.js"));
const { Documents } = await import(u("documents.js"));
const { Sources } = await import(u("sources.js"));
const { KnowledgeGraph } = await import(u("graph.js"));
const { TodoDetail, streamTodoAsk } = await import(u("todos-detail.js"));
const { Todos } = await import(u("todos.js"));

// 5. Router navSeq and section-scoped setScreen prevent stale async screen overwrites.
const app = globalThis.document.getElementById("app");
const router = createRouter();
const gateA = deferred();
let openedAfterShow = [];
router.register("notes", async ({ id } = {}, seq) => {
  router.pickTab("notes");
  await gateA.promise;
  if (id && router.isNavCurrent(seq) && app.dataset.section === "notes") {
    openedAfterShow.push(id);
  }
});
router.register("chats", () => {
  router.pickTab("chats");
});
const navNotes = router.navigate({ section: "notes", id: "StaleNote" });
await router.navigate({ section: "chats" });
assert.equal(app.dataset.section, "chats");
assert.equal(app.dataset.screen, "list");
gateA.resolve();
await navNotes;
assert.deepEqual(openedAfterShow, [], "stale async route must not open item after tab switch");
assert.equal(router.setScreen("note", "notes"), false, "setScreen must reject mismatched section");
assert.equal(app.dataset.screen, "list");
app.dataset.section = "settings";
app.dataset.screen = "settings";
assert.equal(router.setScreen("list"), true, "global phone menu screen('list') must work from any section");
assert.equal(app.dataset.screen, "list");

// Direct async panel methods also refuse to overwrite screen when section moved away.
const notes = new Notes(router.screenFor("notes"));
const noteGate = deferred();
fetchHandler = async (url) => {
  if (url.startsWith("/api/notes/page")) return { ok: true, status: 200, json: async () => noteGate.promise };
  return { ok: true, status: 200, json: async () => ({ versions: [], messages: [], tree: [] }) };
};
app.dataset.section = "notes";
app.dataset.screen = "notes";
const noteLoad = notes.load("Alpha", false, true);
app.dataset.section = "chats";
app.dataset.screen = "chat";
noteGate.resolve({ path: "Alpha", name: "Alpha", text: "hi", links: [], backlinks: [], scope: "shared" });
await noteLoad;
assert.equal(app.dataset.screen, "chat", "stale Notes.load must not overwrite chat screen");

const docs = new Documents(router.screenFor("documents"));
const docGate = deferred();
fetchHandler = async () => ({ ok: true, status: 200, json: async () => docGate.promise });
app.dataset.section = "documents";
app.dataset.screen = "documents";
const docOpen = docs.open("d1", true);
app.dataset.section = "chats";
app.dataset.screen = "chat";
docGate.resolve({ document: { id: "d1", title: "Doc 1", fields: [], pages: [] }, versions: [], file_versions: [] });
await docOpen;
assert.equal(app.dataset.screen, "chat", "stale Documents.open must not overwrite chat screen");

const sources = new Sources(router.screenFor("sources"));
const srcGate = deferred();
fetchHandler = async () => ({ ok: true, status: 200, json: async () => srcGate.promise });
app.dataset.section = "sources";
app.dataset.screen = "sources";
const srcPick = sources.pick("s1");
app.dataset.section = "chats";
app.dataset.screen = "chat";
srcGate.resolve({
  id: "s1", name: "file.txt", has_text: false, keep: false, last_used: "2026-01-01T00:00:00Z", used_in: [],
});
await srcPick;
assert.equal(app.dataset.screen, "chat", "stale Sources.pick must not overwrite chat screen");

// 6. KnowledgeGraph.refresh() (missing entity) and reset() hide #kg-inspector and clear stale content.
const kgSvg = globalThis.document.getElementById("kg-svg");
kgSvg.getBoundingClientRect = () => ({ width: 800, height: 600 });
const kg = new KnowledgeGraph({ onOpenView: () => {}, onBack: () => {} });
const emptyGraph = () => ({ entities: [], edges: [], stats: { total: 0, edges: 0, by_kind: {} } });
fetchHandler = async (url) => {
  if (url === "/api/knowledge/entities/e1") {
    const ent = { id: "e1", name: "Acme", kind: "org", summary: "Secret org" };
    return { ok: true, status: 200, json: async () => ({ entity: ent, connections: [], sources: [] }) };
  }
  if (url === "/api/knowledge" || url === "/api/knowledge/reset") {
    return { ok: true, status: 200, json: async () => emptyGraph() };
  }
  return { ok: true, status: 200, json: async () => ({}) };
};
await kg.select("e1");
const insp = globalThis.document.getElementById("kg-inspector");
assert.equal(insp.hidden, false);
assert.equal(globalThis.document.getElementById("kg-insp-title").textContent, "Acme");
assert.equal(globalThis.document.getElementById("kg-graph-chat-dock").hidden, true);
await kg.select("");
assert.equal(insp.hidden, true, "closing inspector via select('') hides inspector");
assert.equal(globalThis.document.getElementById("kg-insp-title").textContent, "Acme");
await kg.select("e1");
await kg.refresh();
assert.equal(kg.selectedID, "");
assert.equal(insp.hidden, true, "refresh with missing entity must hide inspector");
assert.equal(globalThis.document.getElementById("kg-insp-title").textContent, "");
assert.equal(globalThis.document.getElementById("kg-graph-chat-dock").hidden, false);

await kg.select("e1");
assert.equal(insp.hidden, false);
await kg.reset();
assert.equal(kg.selectedID, "");
assert.equal(insp.hidden, true, "reset must hide inspector");
assert.equal(globalThis.document.getElementById("kg-insp-title").textContent, "");
assert.equal(globalThis.document.getElementById("kg-graph-chat-dock").hidden, false);

// 7a. streamTodoAsk() settles AbortError cleanly and concurrent askTaskAI/askListAI never leaves "Thinking..." stuck.
const abortEntry = { q: "Q1", a: "Thinking...", pending: true, error: false };
let flushes = 0;
await streamTodoAsk(async () => {
  const err = new Error("aborted");
  err.name = "AbortError";
  throw err;
}, new AbortController().signal, abortEntry, { schedule() {}, cancel() {}, flushNow() { flushes += 1; } });
assert.equal(abortEntry.pending, false);
assert.equal(abortEntry.error, true);
assert.equal(abortEntry.a, "notes.chat_stopped");
assert.equal(flushes, 1);

const partialAc = new AbortController();
const partialEntry = { q: "Q2", a: "Thinking...", pending: true, error: false };
await streamTodoAsk(async (onEv) => {
  onEv("delta", { text: "Partial answer" });
  partialAc.abort();
  const err = new Error("aborted");
  err.name = "AbortError";
  throw err;
}, partialAc.signal, partialEntry, { schedule() {}, cancel() {}, flushNow() {} });
assert.equal(partialEntry.pending, false);
assert.equal(partialEntry.error, false, "partial response aborted keeps non-error state");
assert.equal(partialEntry.a, "Partial answer");

// Concurrent TodoDetail.askTaskAI updates Q1 DOM bubble to stopped without clobbering Q2.
const detail = new TodoDetail({
  onClose: () => {}, onDelete: () => {}, onToggle: () => {}, onPatch: async () => {},
});
detail.render({ id: "t1", title: "Task 1", subtasks: [] }, []);
let askCall = 0;
const ask1Gate = deferred();
fetchHandler = (_url, init) => {
  askCall += 1;
  if (askCall === 1) {
    return new Promise((_res, rej) => {
      init.signal.addEventListener("abort", () => {
        const err = new Error("aborted");
        err.name = "AbortError";
        rej(err);
      });
      ask1Gate.promise.then(rej);
    });
  }
  const enc = new TextEncoder().encode('event: done\ndata: {"content":"Second answer"}\n\n');
  let sent = false;
  return Promise.resolve({
    ok: true,
    status: 200,
    body: {
      getReader() {
        return {
          async read() {
            if (sent) return { done: true, value: undefined };
            sent = true;
            return { done: false, value: enc };
          },
        };
      },
    },
  });
};
globalThis.document.getElementById("todo-chat-input").value = "First question";
const pAsk1 = detail.askTaskAI({ preventDefault() {} });
await Promise.resolve();
globalThis.document.getElementById("todo-chat-input").value = "Second question";
const pAsk2 = detail.askTaskAI({ preventDefault() {} });
await Promise.all([pAsk1, pAsk2]);
const detailBubbles = globalThis.document.getElementById("todo-chat-thread").querySelectorAll(".todo-chat-a");
assert.equal(detailBubbles.length, 2);
assert.equal(detailBubbles[0].textContent, "notes.chat_stopped", "aborted first todo ask updates its own DOM bubble");
assert.equal(detailBubbles[1].textContent, "Second answer", "second todo ask bubble is not overwritten");

// Concurrent Todos.askListAI also updates Q1 DOM bubble cleanly.
const todos = new Todos({});
askCall = 0;
globalThis.document.getElementById("todo-list-chat-input").value = "List Q1";
const pList1 = todos.askListAI({ preventDefault() {} });
await Promise.resolve();
globalThis.document.getElementById("todo-list-chat-input").value = "List Q2";
const pList2 = todos.askListAI({ preventDefault() {} });
await Promise.all([pList1, pList2]);
const listBubbles = globalThis.document.getElementById("todo-list-chat-thread").querySelectorAll(".todo-chat-a");
assert.equal(listBubbles.length, 2);
assert.equal(listBubbles[0].textContent, "notes.chat_stopped", "aborted first list ask updates its own DOM bubble");
assert.equal(listBubbles[1].textContent, "Second answer");
console.log("OK");
"""


def _run_node(script: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed in PATH")
    proc = subprocess.run(
        [node, "--input-type=module", "-e", DOM_SHIM + "\n" + script, str(JS_DIR)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node behavioral test failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_canvas_notes_reset_queue_and_history_guards() -> None:
    _run_node(CANVAS_NOTES_QUEUE_TEST)


def test_router_screens_graph_inspector_and_todo_abort() -> None:
    _run_node(ROUTER_GRAPH_TODOS_TEST)
