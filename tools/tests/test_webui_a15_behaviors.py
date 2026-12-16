# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Behavioral Node ESM tests for WebUI state-machine fixes (#1114)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_webui_behaviors import DOM_SHIM

REPO_ROOT = Path(__file__).resolve().parents[2]
JS_DIR = REPO_ROOT / "app" / "web" / "js"

SHIM_EXT = r"""
const docListeners = new Map();
globalThis.document.addEventListener = (ev, fn) => {
  if (!docListeners.has(ev)) docListeners.set(ev, []);
  docListeners.get(ev).push(fn);
};
globalThis.document.dispatchEvent = (ev) => {
  for (const fn of [...(docListeners.get(ev.type) || [])]) fn(ev);
};
const origNodeProto = Object.getPrototypeOf(globalThis.document.body);
origNodeProto.select = function select() {};
origNodeProto.addEventListener = function addEventListener(ev, fn, opts) {
  if (opts?.signal?.aborted) return;
  if (!this.listeners.has(ev)) this.listeners.set(ev, []);
  const entry = { fn, once: Boolean(opts?.once) };
  this.listeners.get(ev).push(entry);
  opts?.signal?.addEventListener?.("abort", () => {
    const arr = this.listeners.get(ev) || [];
    const idx = arr.indexOf(entry);
    if (idx >= 0) arr.splice(idx, 1);
  });
};
origNodeProto.dispatchEvent = function dispatchEvent(ev) {
  for (const entry of [...(this.listeners.get(ev.type) || [])]) {
    if (typeof entry === "function") { entry(ev); continue; }
    if (entry.once) {
      const live = this.listeners.get(ev.type) || [];
      const idx = live.indexOf(entry);
      if (idx >= 0) live.splice(idx, 1);
    }
    entry.fn(ev);
  }
};
const origQS = globalThis.document.querySelector.bind(globalThis.document);
globalThis.document.querySelector = (sel) => {
  if (sel !== "dialog[open]") return origQS(sel);
  const walk = (n) => {
    for (const c of n.children) {
      if (c.open) return c;
      const found = walk(c);
      if (found) return found;
    }
    return null;
  };
  return walk(globalThis.document.body);
};
"""

SEARCH_CHAT_NOTES_TEST = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;
const elById = (id) => globalThis.document.getElementById(id);
const deferred = () => {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
};
const sseBody = (events) => {
  const txt = events.map(([n, d]) => `event: ${n}\ndata: ${JSON.stringify(d)}\n\n`).join("");
  const enc = new TextEncoder().encode(txt);
  let sent = false;
  return {
    getReader: () => ({
      async read() {
        if (sent) return { done: true, value: undefined };
        sent = true;
        return { done: false, value: enc };
      },
      async cancel() {},
    }),
  };
};
const okJson = (data) => ({ ok: true, status: 200, json: async () => data });
let fetchHandler = async () => okJson({});
globalThis.fetch = (url, init) => fetchHandler(url, init);
globalThis.getComputedStyle = () => ({ display: "block" });

const { createRouter } = await import(u("router.js"));
const { Search } = await import(u("search.js"));
const { wireGlobalKeys } = await import(u("dialogs.js"));
const { ChatView } = await import(u("chat.js"));
const { Notes } = await import(u("notes.js"));

const app = elById("app");
const router = createRouter();

// 1. Search deactivates on section change, aborts in-flight fetch, and never hijacks Escape outside search.
let closeViewCalls = 0;
let searchSignal = null;
const searchGate = deferred();
fetchHandler = async (_url, init) => {
  searchSignal = init?.signal || null;
  await searchGate.promise;
  return okJson({ hits: [] });
};
const search = new Search(() => {}, {
  onOpenView: () => router.setSection("search"),
  onCloseView: () => { closeViewCalls += 1; },
  router,
});
let stopCalls = 0;
wireGlobalKeys({ stop: () => { stopCalls += 1; return true; } }, () => {});

search.open();
assert.equal(search.active, true);
assert.equal(app.dataset.section, "search");
elById("search-input").value = "budget";
const pendingSearch = search.run();
await Promise.resolve();
assert.ok(searchSignal && !searchSignal.aborted, "search request in flight");

router.selectTab("chats");
assert.equal(search.active, false, "leaving search must deactivate Search");
assert.equal(searchSignal.aborted, true, "leaving search must abort in-flight request");
searchGate.resolve();
await pendingSearch;

search.active = true;
const mkEsc = () => ({
  type: "keydown", key: "Escape", defaultPrevented: false,
  preventDefault() { this.defaultPrevented = true; },
});
globalThis.document.dispatchEvent(mkEsc());
assert.equal(closeViewCalls, 0, "Escape outside search must not invoke Search.close");
assert.equal(stopCalls, 1, "Escape in chats must reach wireGlobalKeys view.stop()");

search.open();
globalThis.document.dispatchEvent(mkEsc());
assert.equal(closeViewCalls, 1, "Escape in search must close search");
assert.equal(stopCalls, 1, "Escape handled by search must not also call view.stop()");
assert.equal(search.active, false);

// 2. ChatView.sendNow(), regenerate(), and mountCodingGuard respect starting/compacting/controller guards.
let ensureCalls = 0;
let ensureGate = deferred();
const postedMessages = [];
const view = new ChatView({
  ensureChat: async () => { ensureCalls += 1; return ensureGate.promise; },
  updated: () => {}, reload: async () => {}, engineDown: () => {}, onStreaming: () => {},
});
const doneSse = (content) => ({
  ok: true, status: 200,
  body: sseBody([["start", { id: "c1", title: "T" }], ["done", { role: "assistant", content }]]),
});

fetchHandler = async (url, init) => {
  if (!url.includes("/messages")) return okJson({});
  postedMessages.push(JSON.parse(init.body));
  return doneSse("ok");
};
const firstSend = view.sendContent("first");
await Promise.resolve();
assert.equal(view.starting, true);
view.queue.push({ content: "queued-during-start", attachments: [] });
view.sendNow();
assert.equal(ensureCalls, 1, "sendNow during starting must not call ensureChat again");
assert.equal(view.queue.hasItems(), true, "queued message must stay queued during starting");
ensureGate.resolve("c1");
await firstSend;
assert.deepEqual(postedMessages.map((m) => m.content), ["first", "queued-during-start"]);

postedMessages.length = 0;
ensureGate = { promise: Promise.resolve("c1") };
view.compacting = true;
view.lastUserPrompt = "regen-me";
view.queue.push({ content: "queued-during-compact", attachments: [] });
view.sendNow();
await view.regenerate();
assert.equal(postedMessages.length, 0, "sendNow and regenerate must not send while compacting");
assert.equal(view.queue.hasItems(), true);
view.compacting = false;
view.queue.clear();

let attempt = 0;
const streamGate = deferred();
fetchHandler = async (url, init) => {
  if (!url.includes("/messages")) return okJson({});
  attempt += 1;
  postedMessages.push(JSON.parse(init.body));
  if (attempt === 1) {
    return {
      ok: false, status: 409,
      json: async () => ({ error: "coding_active", message: "Busy", coding_active: true }),
    };
  }
  if (attempt === 2) await streamGate.promise;
  return doneSse("done");
};
await view.sendContent("blocked-prompt");
const answerBtn = view.list.querySelector(".sc-answer");
assert.ok(answerBtn, "coding guard button exists");
const activeStream = view.sendContent("other-prompt");
await new Promise((r) => setTimeout(r, 0));
assert.ok(view.controller, "second prompt is actively streaming");
answerBtn.click();
assert.equal(postedMessages.length, 2, "clicking coding guard while busy must not start concurrent stream");
assert.equal(view.queue.hasItems(), true, "coding guard prompt queued while busy");
streamGate.resolve();
await activeStream;
assert.equal(postedMessages.length, 3, "queued coding guard prompt drains after active stream finishes");
assert.equal(postedMessages[2].content, "blocked-prompt");
assert.equal(postedMessages[2].force, true, "queued coding guard prompt preserves force=true");

// 3 & 4. Notes: saving on dirty open opens Version History; discarding in settle resets #note-editor and mode().
let saveCalls = 0;
let versionFetches = 0;
const mkPage = (text, rev) => ({
  path: "NoteA", name: "NoteA", text, rev, links: [], backlinks: [], scope: "shared",
});
fetchHandler = async (url, init) => {
  if (url.startsWith("/api/notes/page") && (!init || !init.method || init.method === "GET")) {
    return okJson(mkPage("Original", 1));
  }
  if (url.startsWith("/api/notes/page") && init?.method === "PUT") {
    saveCalls += 1;
    return okJson(mkPage(JSON.parse(init.body).text, 2));
  }
  if (url.startsWith("/api/notes/versions")) {
    versionFetches += 1;
    return okJson({
      versions: [
        { id: "v2", time: "2026-01-02T00:00:00Z", size: 12 },
        { id: "v1", time: "2026-01-01T00:00:00Z", size: 8 },
      ],
    });
  }
  if (url.startsWith("/api/notes/version?")) return okJson({ text: "Original" });
  return okJson({ tree: [], messages: [] });
};

const notes = new Notes(() => {});
await notes.load("NoteA");
notes.edit();
const editor = elById("note-editor");
editor.value = "Draft to discard";
notes.edited();
assert.equal(notes.dirty, true);

const discardPromise = notes.settle();
elById("note-dirty-discard").click();
assert.equal(await discardPromise, true);
assert.equal(notes.dirty, false);
assert.equal(notes.editing, false);
assert.equal(editor.value, "Original", "discard must revert #note-editor.value to saved page text");
assert.equal(editor.hidden, true, "discard must hide #note-editor via mode()");
assert.equal(elById("note-view").hidden, false, "discard must show #note-view");
assert.equal(elById("note-save").disabled, true);

notes.edit();
editor.value = "Saved before history";
notes.edited();
elById("note-history-bar").hidden = true;
const openHistPromise = notes.versionHistory.open();
elById("note-dirty-save").click();
await openHistPromise;
assert.equal(saveCalls, 1, "choosing Save persists the note");
assert.ok(versionFetches >= 1, "versions refreshed after save");
assert.equal(notes.versionHistory.active, true, "Version History opens after choosing Save on dirty note");
assert.equal(elById("note-history-bar").hidden, false);
console.log("OK");
"""

SCHEDULED_DEVICES_DOCS_TEST = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;
const elById = (id) => globalThis.document.getElementById(id);
const okJson = (data) => ({ ok: true, status: 200, json: async () => data });

let fetchHandler = async () => okJson({});
globalThis.fetch = (url, init) => fetchHandler(url, init);
globalThis.getComputedStyle = () => ({ display: "block" });

const { previewLocale } = await import(u("i18n.js"));
const { ShellChrome } = await import(u("shell.js"));
const { BatchJobs } = await import(u("batch-jobs.js"));
const { Scheduled } = await import(u("scheduled.js"));
const { DevicesPanel } = await import(u("devices.js"));
const { Documents } = await import(u("documents.js"));

const app = elById("app");
const noop = () => {};

// 5. Returning from Settings/Search to Scheduled -> Folder Batch resumes batchJobs polling.
const shell = new ShellChrome({
  onOpenScheduled: noop, onOpenSettings: noop, onPhoneMenu: noop, onOpenCanvasSheet: noop,
});
let batchFetches = 0;
fetchHandler = async (url) => {
  if (url === "/api/batch-jobs") { batchFetches += 1; return okJson({ jobs: [] }); }
  return okJson({});
};
const batchJobs = new BatchJobs({});
app.dataset.section = "scheduled";
app.dataset.screen = "scheduled";
batchJobs.setPaneVisible(true);
assert.ok(batchJobs.pollTimer, "batchJobs polling active");
shell.rememberView();
batchJobs.setPaneVisible(false);
app.dataset.section = "settings";
assert.equal(batchJobs.pollTimer, null, "polling stopped while in settings");
shell.restoreView(noop, (s) => { app.dataset.screen = s; });
assert.equal(app.dataset.section, "scheduled");
batchJobs.setPaneVisible(true);
assert.equal(batchJobs.paneVisible, true);
assert.ok(batchJobs.pollTimer, "batchJobs polling resumed on restore");
assert.ok(batchFetches >= 2, "batchJobs refreshed on restore");
batchJobs.stopPolling();

// 6. Scheduled subscribes to onLocaleChange and refreshes banners + list (or sets listDirty).
const sched = new Scheduled({
  onOpenView: noop, onOpenNote: noop, onBack: noop, onShowBatch: noop, onDrawerOpen: noop,
});
sched.items = [{
  id: "r1", title: "Pay rent", kind: "reminder", creator: "you",
  creator_label: "You", when_label: "Mon", when_sub: "09:00", paused: false,
}];
sched.due = [
  { id: "r1", title: "Pay rent", when_label: "Mon", when_sub: "09:00" },
  { id: "r2", title: "Call mom", when_label: "Mon", when_sub: "10:00" },
];
app.dataset.section = "scheduled";
sched.renderBanners();
sched.renderList();

fetchHandler = async () => okJson({
  locale: "de", locales: [{ code: "de", name: "German", nativeName: "Deutsch" }],
  strings: {
    "scheduled.more_due_banner": " (+{count} weitere)",
    "scheduled.summary_by_you": "{count} von dir",
    "scheduled.reminder": "Erinnerung",
    "scheduled.pause": "Pausieren",
    "common.edit": "Bearbeiten",
    "common.done": "Erledigt",
  },
});
await previewLocale("de");
assert.ok(elById("due-meta").textContent.includes("(+1 weitere)"), "banner updated on locale change");
assert.equal(elById("sched-summary").textContent, "1 von dir", "summary re-rendered on locale change");
assert.equal(sched.listDirty, false);

app.dataset.section = "settings";
fetchHandler = async () => okJson({
  locale: "fr",
  locales: [{ code: "fr", name: "French", nativeName: "Francais" }],
  strings: { "scheduled.more_due_banner": " (+{count} autres)" },
});
await previewLocale("fr");
assert.ok(elById("due-meta").textContent.includes("(+1 autres)"));
assert.equal(sched.listDirty, true, "hidden scheduled list marked dirty on locale change");

// 7. DevicesPanel.copyLink() handles plain HTTP where navigator.clipboard is undefined.
const devices = new DevicesPanel();
devices.pairURL = "http://192.168.1.10:8667/#pair=abc";
const copyBtn = elById("devices-qr-copy");
const errEl = elById("devices-error");
const origNav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
const setNav = (val) => Object.defineProperty(globalThis, "navigator", { value: val, configurable: true });

setNav({});
globalThis.document.execCommand = () => false;
copyBtn.textContent = "Copy link";
await devices.copyLink();
assert.equal(copyBtn.textContent, "Copy link", "must not display Copied when clipboard and execCommand fail");
assert.equal(errEl.hidden, false, "must display copy error when copy fails");

let copiedViaExec = false;
globalThis.document.execCommand = (cmd) => { copiedViaExec = cmd === "copy"; return true; };
await devices.copyLink();
assert.equal(copiedViaExec, true, "plain HTTP fallback invokes execCommand('copy')");
assert.equal(errEl.hidden, true, "prior error cleared on successful fallback copy");
assert.equal(copyBtn.textContent, "Copied");
clearTimeout(devices.copyTimer);

let clipText = "";
setNav({ clipboard: { writeText: async (txt) => { clipText = txt; } } });
copyBtn.textContent = "Copy link";
await devices.copyLink();
assert.equal(clipText, "http://192.168.1.10:8667/#pair=abc");
assert.equal(copyBtn.textContent, "Copied");
clearTimeout(devices.copyTimer);
if (origNav) Object.defineProperty(globalThis, "navigator", origNav);

// 8. Documents resets #doc-file-input immediately on change even when upload fails.
const docs = new Documents(noop);
const uploaded = [];
fetchHandler = async (url, init) => {
  if (url.startsWith("/api/documents?") && init?.method === "POST") {
    return { ok: false, status: 500, json: async () => ({ error: "upload_failed", message: "Upload failed" }) };
  }
  return okJson({ documents: [], folders: [], counts: {} });
};
const fileInput = elById("doc-file-input");
fileInput.value = "C:\\fakepath\\invoice.pdf";
const origUpload = docs.handleFiles.bind(docs);
docs.handleFiles = async (files) => { uploaded.push(files); return origUpload(files); };
fileInput.files = [{ name: "invoice.pdf" }];
fileInput.dispatchEvent({ type: "change", target: fileInput });
assert.equal(fileInput.value, "", "#doc-file-input must clear synchronously on change before upload settles");
await new Promise((r) => setTimeout(r, 20));
assert.equal(uploaded[0].length, 1, "snapshotted files passed to handleFiles");
assert.equal(fileInput.value, "", "#doc-file-input stays cleared after failed upload so same file can retry");
assert.equal(elById("doc-notice").textContent, "invoice.pdf: Upload failed");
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


def test_search_chat_guards_and_notes_settle_history() -> None:
    _run_node(SEARCH_CHAT_NOTES_TEST)


def test_scheduled_batch_restore_locale_devices_copy_and_doc_input_reset() -> None:
    _run_node(SCHEDULED_DEVICES_DOCS_TEST)


def test_main_wires_search_router_and_restore_view_batch_resume() -> None:
    src = (JS_DIR / "main.js").read_text(encoding="utf-8")
    assert re.search(r"new Search\([\s\S]*?\brouter\b", src), "main.js must pass router to Search"
    restore_match = re.search(r"function restoreView\(\)\s*\{([\s\S]*?)\n\}", src)
    assert restore_match, "restoreView function missing from main.js"
    body = restore_match.group(1)
    assert 'dataset.section === "scheduled"' in body, "restoreView must check scheduled section"
    assert 'scheduled.filter === "batch"' in body, "restoreView must check scheduled.filter === 'batch'"
    assert "batchJobs.setPaneVisible(true)" in body, "restoreView must resume batchJobs polling"
