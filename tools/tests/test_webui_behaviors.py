# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Behavioral Node ESM tests for WebUI state, stream error, and race-guard regressions (#1075)."""

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
JS_DIR = REPO_ROOT / "app" / "web" / "js"

DOM_SHIM = r"""
class FakeClassList {
  constructor() { this.set = new Set(); }
  add(...xs) { xs.forEach((x) => this.set.add(x)); }
  remove(...xs) { xs.forEach((x) => this.set.delete(x)); }
  toggle(x, on) {
    if (on === undefined) {
      if (this.set.has(x)) this.set.delete(x);
      else this.set.add(x);
    } else if (on) {
      this.set.add(x);
    } else {
      this.set.delete(x);
    }
  }
  contains(x) { return this.set.has(x); }
}

class FakeNode {
  constructor(tag, id = "") {
    Object.assign(this, {
      tagName: String(tag || "div").toUpperCase(), id, className: "",
      classList: new FakeClassList(), attrs: new Map(), dataset: {}, style: {},
      children: [], parentNode: null, listeners: new Map(),
      hidden: false, disabled: false, open: false, value: "", textContent: "",
      scrollTop: 0, scrollHeight: 100, clientHeight: 100,
    });
    this.nodeName = this.tagName;
  }
  get isConnected() {
    let cur = this;
    while (cur) {
      if (cur === globalThis.document.body) return true;
      cur = cur.parentNode;
    }
    return false;
  }
  get firstChild() { return this.children[0] || null; }
  get lastChild() { return this.children[this.children.length - 1] || null; }
  get lastElementChild() { return this.lastChild; }
  setAttribute(k, v) { this.attrs.set(k, String(v)); }
  getAttribute(k) { return this.attrs.get(k) ?? null; }
  removeAttribute(k) { this.attrs.delete(k); }
  addEventListener(ev, fn) {
    if (!this.listeners.has(ev)) this.listeners.set(ev, []);
    this.listeners.get(ev).push(fn);
  }
  dispatchEvent(ev) {
    for (const fn of this.listeners.get(ev.type) || []) fn(ev);
  }
  click() { this.dispatchEvent({ type: "click", preventDefault() {}, stopPropagation() {} }); }
  append(...nodes) {
    for (const n of nodes) {
      if (typeof n === "string") continue;
      if (n.parentNode) n.remove();
      n.parentNode = this;
      this.children.push(n);
    }
  }
  prepend(...nodes) { this.append(...nodes); }
  insertBefore(node) { this.append(node); }
  replaceChildren(...nodes) {
    for (const c of this.children) c.parentNode = null;
    this.children = [];
    this.append(...nodes);
  }
  replaceWith(node) {
    if (!this.parentNode) return;
    const p = this.parentNode;
    const idx = p.children.indexOf(this);
    if (idx >= 0) {
      this.parentNode = null;
      node.parentNode = p;
      p.children[idx] = node;
    }
  }
  remove() {
    if (!this.parentNode) return;
    const idx = this.parentNode.children.indexOf(this);
    if (idx >= 0) this.parentNode.children.splice(idx, 1);
    this.parentNode = null;
  }
  focus() {}
  closest() { return null; }
  setSelectionRange() {}
  showModal() { this.open = true; }
  close() { this.open = false; this.dispatchEvent({ type: "close" }); }
  _matches(sel) {
    if (sel.startsWith(".")) {
      const cls = sel.slice(1);
      return this.classList.contains(cls) || this.className.split(/\s+/).includes(cls);
    }
    if (sel === "[data-i18n-prompt]") return Boolean(this.dataset.i18nPrompt);
    return false;
  }
  querySelectorAll(sel) {
    const out = [];
    const parts = sel.split(",").map((s) => s.trim());
    const walk = (node) => {
      for (const ch of node.children) {
        if (parts.some((p) => ch._matches(p))) out.push(ch);
        walk(ch);
      }
    };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}

const byId = new Map();
const body = new FakeNode("body");
globalThis.document = {
  body,
  documentElement: { lang: "en" },
  visibilityState: "visible",
  getElementById(id) {
    if (!byId.has(id)) {
      const node = new FakeNode("div", id);
      body.append(node);
      byId.set(id, node);
    }
    return byId.get(id);
  },
  createElement(tag) { return new FakeNode(tag); },
  createElementNS(_ns, tag) { return new FakeNode(tag); },
  createDocumentFragment() { return new FakeNode("#frag"); },
  createTextNode(t) { const n = new FakeNode("#text"); n.textContent = String(t); return n; },
  querySelectorAll(sel) { return body.querySelectorAll(sel); },
  querySelector(sel) { return body.querySelector(sel); },
  addEventListener() {},
};
globalThis.window = {
  matchMedia: () => ({ matches: false, addEventListener() {} }),
  location: { search: "" },
  addEventListener() {},
  removeEventListener() {},
};
globalThis.requestAnimationFrame = (fn) => setTimeout(fn, 0);
globalThis.cancelAnimationFrame = (id) => clearTimeout(id);
globalThis.Option = class { constructor(text, value) { this.text = text; this.value = value; } };
"""

CHAT_AND_TODOS_TEST = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;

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
      };
    },
  };
};

let fetchHandler = async () => ({ ok: true, status: 200, json: async () => ({}) });
globalThis.fetch = (url, init) => fetchHandler(url, init);

const { ChatView } = await import(u("chat.js"));
const { streamTodoAsk, todoChatHistory } = await import(u("todos-detail.js"));
const { applyTranslations, previewLocale, t } = await import(u("i18n.js"));

// 1. ChatView.messageCount exactness across rejected sends and cross-chat finishStream
const scopeCalls = [];
const view = new ChatView({
  ensureChat: async () => "c1",
  updated: () => {},
  reload: async () => {},
  engineDown: () => {},
  onStreaming: () => {},
});
view.show({ id: "c1", title: "T", messages: [] });
assert.equal(view.messageCount, 0);

// 1a. coding_active -> Cancel keeps messageCount at 0
fetchHandler = async (url) => {
  if (url === "/api/chats/c1/messages") {
    return {
      ok: false,
      status: 409,
      json: async () => ({ error: "coding_active", message: "Coding active", coding_active: true }),
    };
  }
  return { ok: true, status: 200, json: async () => ({}) };
};
await view.sendContent("first");
assert.equal(view.messageCount, 0, "coding_active must immediately keep messageCount at 0");
const cancelBtn = view.list.querySelector(".sc-cancel");
assert.ok(cancelBtn, "coding guard cancel button rendered");
cancelBtn.click();
assert.equal(view.messageCount, 0, "coding_active cancel must not double-decrement");

// 1b. coding_active -> Answer here -> scope toggle hits exact server indices 0 (user) and 1 (assistant)
let msgAttempt = 0;
fetchHandler = async (url, init) => {
  if (url === "/api/chats/c1/messages") {
    msgAttempt += 1;
    if (msgAttempt === 1) {
      return {
        ok: false,
        status: 409,
        json: async () => ({ error: "coding_active", message: "Coding active", coding_active: true }),
      };
    }
    return {
      ok: true,
      status: 200,
      body: sseBody([
        ["start", { id: "c1", title: "T", user_index: 0, user_time: "2026-12-01T10:00:00Z" }],
        ["delta", { text: "reply" }],
        ["done", { role: "assistant", content: "reply", index: 1, time: "2026-12-01T10:00:01Z" }],
      ]),
    };
  }
  if (url.includes("/scope")) {
    scopeCalls.push({ url, body: JSON.parse(init.body) });
    return { ok: true, status: 200, json: async () => ({}) };
  }
  return { ok: true, status: 200, json: async () => ({}) };
};
await view.sendContent("second");
assert.equal(view.messageCount, 0);
const answerBtn = view.list.querySelector(".sc-answer");
assert.ok(answerBtn, "coding guard answer button rendered");
answerBtn.click();
await new Promise((r) => setTimeout(r, 20));
assert.equal(view.messageCount, 2, "forced send after coding_active must end at exact count 2");
const userScopeBtns = view.list.querySelectorAll(".msg-act-scope");
assert.ok(userScopeBtns.length >= 2, "scope buttons rendered for user and assistant");
userScopeBtns[0].click();
userScopeBtns[1].click();
await new Promise((r) => setTimeout(r, 10));
assert.deepEqual(
  scopeCalls.map((c) => c.url),
  ["/api/chats/c1/messages/0/scope", "/api/chats/c1/messages/1/scope"],
  "scope toggles must target exact server message indices 0 and 1",
);

// 1c. Pre-persist HTTP 400 drops user node and keeps messageCount at 2
fetchHandler = async () => ({
  ok: false,
  status: 400,
  json: async () => ({ error: "bad_attachment", message: "Bad attachment" }),
});
await view.sendContent("bad");
assert.equal(view.messageCount, 2, "pre-persist HTTP 400 must not drift messageCount");

// 1d. Server-persisted engine_down & model_missing keep user node and increment messageCount (+1 each)
fetchHandler = async () => ({
  ok: false,
  status: 503,
  json: async () => ({ error: "engine_down", message: "Engine down" }),
});
await view.sendContent("kept-down");
assert.equal(view.messageCount, 3, "engine_down keeps persisted user turn on server (+1)");

fetchHandler = async () => ({
  ok: false,
  status: 503,
  json: async () => ({ error: "model_missing", message: "Missing model", model: { id: "m1", name: "M1" } }),
});
await view.sendContent("kept-missing");
assert.equal(view.messageCount, 4, "model_missing keeps persisted user turn on server (+1)");

// 1e. Cross-chat finishStream must not decrement the newly shown chat's messageCount
let rejectPending;
fetchHandler = () => new Promise((_res, rej) => { rejectPending = rej; });
const streamPromise = view.sendContent("pending-in-c1");
await new Promise((r) => setTimeout(r, 0));
view.show({ id: "c2", title: "C2", messages: [{ role: "user", content: "a" }, { role: "assistant", content: "b" }] });
assert.equal(view.messageCount, 2);
const abortErr = new Error("aborted");
abortErr.name = "AbortError";
rejectPending(abortErr);
await streamPromise;
assert.equal(view.messageCount, 2, "cross-chat finishStream must preserve chat c2 messageCount");

// 2. Todo AI SSE error handling and history exclusion
const mkCoalescer = () => {
  let flushes = 0;
  return {
    get flushes() { return flushes; },
    schedule() {},
    flushNow() { flushes += 1; },
    cancel() {},
  };
};
const errEntry = { q: "Q1", a: "Thinking...", pending: true, error: false };
const c1 = mkCoalescer();
await streamTodoAsk(async (onEv) => {
  onEv("error", { message: "Engine overloaded" });
}, new AbortController().signal, errEntry, c1);
assert.equal(errEntry.a, "Engine overloaded");
assert.equal(errEntry.error, true);
assert.equal(errEntry.pending, false);
assert.ok(c1.flushes >= 1);

const silentEntry = { q: "Q2", a: "Thinking...", pending: true, error: false };
const c2 = mkCoalescer();
await streamTodoAsk(async () => {}, new AbortController().signal, silentEntry, c2);
assert.equal(silentEntry.a, "todos.error_engine");
assert.equal(silentEntry.error, true);
assert.equal(silentEntry.pending, false);

const abortedAc = new AbortController();
abortedAc.abort();
const abortedEntry = { q: "Q3", a: "Thinking...", pending: true, error: false };
const c3 = mkCoalescer();
await streamTodoAsk(async (onEv) => {
  onEv("error", { message: "late error" });
}, abortedAc.signal, abortedEntry, c3);
assert.equal(abortedEntry.a, "notes.chat_stopped", "aborted stream must settle stopped label and ignore late error");
assert.equal(abortedEntry.pending, false);
assert.equal(abortedEntry.error, true);
assert.ok(c3.flushes >= 1);

const okEntry = { q: "Q4", a: "Done!", pending: false, error: false };
assert.deepEqual(todoChatHistory([errEntry, silentEntry, abortedEntry, okEntry]), [
  { role: "user", content: "Q4" },
  { role: "assistant", content: "Done!" },
]);

// 3. data-i18n-prompt live translation
fetchHandler = async () => ({
  ok: true,
  status: 200,
  json: async () => ({
    locale: "de",
    locales: [{ code: "de", name: "German", nativeName: "Deutsch" }],
    strings: { "notes.prompt_summarize_text": "Fasse diese Seite zusammen." },
  }),
});
const btn = globalThis.document.createElement("button");
btn.dataset.i18nPrompt = "notes.prompt_summarize_text";
globalThis.document.body.append(btn);
await previewLocale("de");
applyTranslations(globalThis.document);
assert.equal(btn.dataset.prompt, "Fasse diese Seite zusammen.");
assert.equal(t(btn.dataset.i18nPrompt), "Fasse diese Seite zusammen.");
console.log("OK");
"""

SEQUENCE_GUARDS_TEST = r"""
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

const { Canvas } = await import(u("canvas.js"));
const { Scheduled } = await import(u("scheduled.js"));
const { BatchJobs } = await import(u("batch-jobs.js"));

// 1. Canvas.reload() drops stale out-of-order response
const canvas = new Canvas({});
const d1 = deferred();
const d2 = deferred();
let listCall = 0;
fetchHandler = async () => {
  listCall += 1;
  return { ok: true, status: 200, json: async () => (listCall === 1 ? d1.promise : d2.promise) };
};
canvas.chat = "chat1";
const r1 = canvas.reload();
const r2 = canvas.reload();
d2.resolve({ widgets: [{ id: "new", type: "text", title: "New", content: { text: "" } }], deleted: [] });
await r2;
assert.equal(canvas.widgets[0].id, "new");
d1.resolve({ widgets: [{ id: "stale", type: "text", title: "Stale", content: { text: "" } }], deleted: [] });
await r1;
assert.equal(canvas.widgets[0].id, "new", "stale Canvas.reload must not overwrite newer widgets");

// 2. Canvas.openHistory() drops stale response when dialog closed / chat switched, and restores captured chatId
const hd1 = deferred();
const restoreUrls = [];
fetchHandler = async (url) => {
  if (url.includes("/versions")) {
    return { ok: true, status: 200, json: async () => hd1.promise };
  }
  if (url.includes("/restore")) {
    restoreUrls.push(url);
    return { ok: true, status: 200, json: async () => ({}) };
  }
  return { ok: true, status: 200, json: async () => ({ widgets: [], deleted: [] }) };
};
const histP = canvas.openHistory({ id: "w1", title: "W1" });
globalThis.document.getElementById("wgt-history").close();
hd1.resolve({ versions: [{ id: "v2", by: "you", time: "2026-01-01T00:00:00Z", note: "n" }] });
await histP;
const histDlg = globalThis.document.getElementById("wgt-history");
assert.equal(histDlg.open, false, "closed history dialog must not reopen");

const v1 = { id: "v1", by: "you", time: "2026-01-01T00:00:00Z", note: "n" };
const row = canvas.versionRow("chat-original", { id: "w1" }, v1, false);
canvas.chat = "chat-other";
row.querySelector(".textlink").click();
await new Promise((r) => setTimeout(r, 10));
assert.equal(restoreUrls[0], "/api/chats/chat-original/canvas/w1/restore", "versionRow must restore captured chatId");

// 3. Scheduled.refresh() drops stale out-of-order response
const sched = new Scheduled({
  onOpenView: () => {}, onOpenNote: () => {}, onBack: () => {}, onShowBatch: () => {}, onDrawerOpen: () => {},
});
sched.notifyBar.refresh = async () => {};
sched.notifyBar.notifyDueFallback = () => {};
const sd1 = deferred();
const sd2 = deferred();
let sCall = 0;
fetchHandler = async () => {
  sCall += 1;
  return { ok: true, status: 200, json: async () => (sCall === 1 ? sd1.promise : sd2.promise) };
};
const sr1 = sched.refresh();
await Promise.resolve();
const sr2 = sched.refresh();
sd2.resolve({ items: [{ id: "s-new" }], due: [], active_count: 1 });
await sr2;
assert.equal(sched.items[0].id, "s-new");
sd1.resolve({ items: [{ id: "s-stale" }], due: [], active_count: 1 });
await sr1;
assert.equal(sched.items[0].id, "s-new", "stale Scheduled.refresh must not overwrite newer items");

// 4. BatchJobs.refresh() drops stale out-of-order response
const bj = new BatchJobs({});
const bd1 = deferred();
const bd2 = deferred();
let bCall = 0;
fetchHandler = async () => {
  bCall += 1;
  return { ok: true, status: 200, json: async () => (bCall === 1 ? bd1.promise : bd2.promise) };
};
const br1 = bj.refresh();
const br2 = bj.refresh();
const mkJob = (id, title) => ({
  id, title, folder_path: "/x", task: "ocr_scans", schedule_mode: "now",
  state: "done", total_files: 1, done_files: 1, review_files: 0, failed_files: 0, skipped_files: 0,
});
bd2.resolve({ jobs: [mkJob("b-new", "New")] });
await br2;
assert.equal(bj.jobs[0].id, "b-new");
bd1.resolve({ jobs: [mkJob("b-stale", "Old")] });
await br1;
assert.equal(bj.jobs[0].id, "b-new", "stale BatchJobs.refresh must not overwrite newer jobs");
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


def test_chat_message_count_todos_error_and_prompt_i18n() -> None:
    _run_node(CHAT_AND_TODOS_TEST)


def test_canvas_scheduled_batch_jobs_sequence_guards() -> None:
    _run_node(SEQUENCE_GUARDS_TEST)
