# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Behavioral Node ESM tests for Attempt 21 Domain 5 phone detail screen resets (#1233)."""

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
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;
const el = (id) => globalThis.document.getElementById(id);
const okJson = (data) => ({ ok: true, status: 200, json: async () => data });

const nodeProto = Object.getPrototypeOf(globalThis.document.body);
const prevMatches = nodeProto._matches;
nodeProto._matches = function _matches(sel) {
  if (/^[a-z]+$/i.test(sel)) return this.tagName === sel.toUpperCase();
  if (sel === "[data-todo-view]") return Boolean(this.dataset.todoView);
  if (sel === "[data-doc-view]") return Boolean(this.dataset.docView);
  return prevMatches.call(this, sel);
};
"""

TODOS_PHONE_RESET_TEST = r"""
let items = [
  { id: "t1", title: "Buy milk", done: false, due_bucket: "today", due_label: "Today", list_name: "Errands" },
  { id: "t2", title: "Send invoice", done: false, due_bucket: "today", due_label: "Today", list_name: "Work" },
];
let activeView = "today";

const listPayload = () => {
  let rows = items;
  if (activeView === "today") rows = items.filter((t) => !t.done && t.due_bucket === "today");
  else if (activeView === "completed") rows = items.filter((t) => t.done);
  else if (activeView.startsWith("list:")) {
    const name = activeView.slice(5);
    rows = items.filter((t) => !t.done && t.list_name === name);
  }
  return {
    todos: rows,
    counts: {
      today: items.filter((t) => !t.done && t.due_bucket === "today").length,
      upcoming: items.filter((t) => !t.done && t.due_bucket === "week").length,
      all: items.filter((t) => !t.done).length,
      completed: items.filter((t) => t.done).length,
    },
    lists: [
      { name: "Errands", count: items.filter((t) => !t.done && t.list_name === "Errands").length },
      { name: "Work", count: items.filter((t) => !t.done && t.list_name === "Work").length },
    ],
  };
};

globalThis.fetch = async (url, init = {}) => {
  const s = String(url);
  const method = (init.method || "GET").toUpperCase();
  if (s.startsWith("/api/todos?")) {
    const q = new URL("http://127.0.0.1" + s).searchParams;
    const v = q.get("view") || "today";
    activeView = v === "list" ? `list:${q.get("list") || ""}` : v;
    return okJson(listPayload());
  }
  if (method === "POST" && s.endsWith("/toggle")) {
    const id = s.split("/")[3];
    const hit = items.find((t) => t.id === id);
    hit.done = !hit.done;
    return okJson(hit);
  }
  if (method === "PATCH" && s.startsWith("/api/todos/")) {
    const id = s.split("/")[3];
    const body = JSON.parse(init.body || "{}");
    const hit = items.find((t) => t.id === id);
    Object.assign(hit, body);
    return okJson(hit);
  }
  return okJson({});
};

const { Todos } = await import(u("todos.js"));
const todos = new Todos();
await todos.show();

// 1a. Completing a selected task in Today resets phone screen from detail to list.
todos.selectedId = "t1";
todos.setPhoneScreen("detail");
todos.render();
assert.equal(el("view-todos").dataset.phoneScreen, "detail");
assert.equal(el("todo-detail").hidden, false);

await todos.toggleTodo(items[0]);
assert.equal(todos.selectedId, null);
assert.equal(el("todo-detail").hidden, true);
assert.equal(el("view-todos").dataset.phoneScreen, "list", "completing open task resets phone screen to list");

// 1b. Reopening a selected task in Completed resets phone screen from detail to list.
await todos.setView("completed");
todos.selectedId = "t1";
todos.setPhoneScreen("detail");
todos.render();
assert.equal(el("view-todos").dataset.phoneScreen, "detail");
await todos.toggleTodo(items[0]);
assert.equal(todos.selectedId, null);
assert.equal(el("view-todos").dataset.phoneScreen, "list", "reopening completed task resets phone screen to list");

// 1c. Rescheduling out of Today resets phone screen to list, while an in-view title edit keeps detail open.
await todos.setView("today");
todos.selectedId = "t2";
todos.setPhoneScreen("detail");
todos.render();
await todos.patchTodo("t2", { title: "Send Q2 invoice" });
assert.equal(todos.selectedId, "t2");
assert.equal(el("view-todos").dataset.phoneScreen, "detail", "in-view edit preserves detail screen");

await todos.patchTodo("t2", { due_bucket: "week" });
assert.equal(todos.selectedId, null);
assert.equal(el("view-todos").dataset.phoneScreen, "list", "rescheduling out of Today resets phone screen to list");

// 1d. Moving a task out of a list view resets phone screen from detail to list.
await todos.setView("list:Errands");
todos.selectedId = "t1";
todos.setPhoneScreen("detail");
todos.render();
await todos.patchTodo("t1", { list_name: "Work" });
assert.equal(todos.selectedId, null);
assert.equal(el("view-todos").dataset.phoneScreen, "list", "moving task to another list resets phone screen to list");

// 1e. Background refresh while on views screen does not clobber views with list.
todos.setPhoneScreen("views");
await todos.refresh();
assert.equal(el("view-todos").dataset.phoneScreen, "views");
console.log("OK");
"""

DOCS_PHONE_RESET_TEST = r"""
let docsData = [
  {
    id: "d1", title: "Bill A", orig_name: "a.pdf", folder: "Finance/Utilities",
    deadline: "2026-06-01", state: "ready",
  },
  {
    id: "d2", title: "Bill B", orig_name: "b.pdf", folder: "Finance/Utilities",
    deadline: "2026-06-05", state: "ready",
  },
  {
    id: "d3", title: "Dup Bill", orig_name: "dup.pdf", folder: "Finance/Tax",
    duplicate_of: "d1", duplicate_kind: "exact_hash", state: "ready",
  },
  { id: "d4", title: "Failed Scan", orig_name: "bad.pdf", folder: "Finance/Tax", state: "failed" },
];

const listDocs = (view, folder) => {
  let out = docsData;
  if (view === "folder" && folder) out = docsData.filter((d) => d.folder === folder);
  else if (view === "deadlines") out = docsData.filter((d) => Boolean(d.deadline));
  else if (view === "attention") out = docsData.filter((d) => Boolean(d.duplicate_of) || d.state === "failed");
  return {
    documents: out,
    folders: ["Finance/Utilities", "Finance/Tax"],
    counts: {
      all: docsData.length,
      deadlines: docsData.filter((d) => Boolean(d.deadline)).length,
      attention: docsData.filter((d) => Boolean(d.duplicate_of) || d.state === "failed").length,
      folders: {
        "Finance/Utilities": docsData.filter((d) => d.folder === "Finance/Utilities").length,
        "Finance/Tax": docsData.filter((d) => d.folder === "Finance/Tax").length,
      },
    },
  };
};

globalThis.fetch = async (url, init = {}) => {
  const s = String(url);
  const method = (init.method || "GET").toUpperCase();
  if (method === "GET" && s.startsWith("/api/documents?")) {
    const q = new URL("http://127.0.0.1" + s).searchParams;
    return okJson(listDocs(q.get("view") || "all", q.get("folder") || ""));
  }
  if (method === "GET" && /^\/api\/documents\/[^/?]+$/.test(s)) {
    const id = s.split("/")[3];
    const hit = docsData.find((d) => d.id === id);
    return okJson({ document: hit, versions: [{ version: 1 }], file_versions: [] });
  }
  if (method === "PATCH" && /^\/api\/documents\/[^/?]+$/.test(s)) {
    const id = s.split("/")[3];
    const body = JSON.parse(init.body || "{}");
    const hit = docsData.find((d) => d.id === id);
    Object.assign(hit, body);
    return okJson({ document: hit });
  }
  if (method === "POST" && s.endsWith("/resolve-duplicate")) {
    const id = s.split("/")[3];
    docsData = docsData.filter((d) => d.id !== id);
    return okJson({ status: "deleted" });
  }
  return okJson({});
};

const { createRouter } = await import(u("router.js"));
const { Documents } = await import(u("documents.js"));

globalThis.window.innerWidth = 400;
const router = createRouter();
const docs = new Documents(router.screenFor("documents"));
router.pickTab("documents");
await docs.show();

// 2a. Moving a doc out of a folder on phone (other docs still in folder) clears detail and returns to documents list.
docs.view = "folder";
docs.folder = "Finance/Utilities";
await docs.refresh();
await docs.open("d1", true);
assert.equal(el("app").dataset.screen, "document");
await docs.moveDocument("d1", "Finance/Tax");
assert.equal(docs.selected, null);
assert.equal(docs.detail.doc, null);
assert.equal(el("doc-detail-body").hidden, true);
assert.equal(el("app").dataset.screen, "documents", "moving doc out of non-empty folder returns phone to list");

// 2b. Moving the last doc out of a folder on phone (empty folder) clears detail and returns to documents list.
await docs.open("d2", true);
assert.equal(el("app").dataset.screen, "document");
await docs.moveDocument("d2", "Finance/Tax");
assert.equal(docs.selected, null);
assert.equal(docs.detail.doc, null);
assert.equal(el("app").dataset.screen, "documents", "moving last doc out of folder returns phone to list");

// 2c. Clearing a deadline in Deadlines view on phone returns to documents list.
docs.view = "deadlines";
docs.folder = "";
await docs.refresh();
await docs.open("d1", true);
assert.equal(el("app").dataset.screen, "document");
el("doc-f-title").value = "Bill A";
el("doc-f-sender").value = "";
el("doc-f-date").value = "";
el("doc-f-amount").value = "";
el("doc-f-deadline").value = "";
el("doc-f-tags").value = "";
await docs.detail.saveFields({ preventDefault() {} });
await new Promise((r) => setTimeout(r, 10));
assert.equal(docs.selected, null);
assert.equal(docs.detail.doc, null);
assert.equal(el("app").dataset.screen, "documents", "clearing deadline in Deadlines returns phone to list");

// 2d. resolveDuplicate("keep_existing") on phone clears deleted doc and returns to documents list.
docs.view = "attention";
docs.folder = "";
await docs.refresh();
await docs.open("d3", true);
assert.equal(el("app").dataset.screen, "document");
await docs.detail.resolveDuplicate("keep_existing");
await new Promise((r) => setTimeout(r, 10));
assert.equal(docs.selected, null);
assert.equal(docs.detail.doc, null);
assert.equal(el("doc-detail-body").hidden, true);
assert.equal(el("app").dataset.screen, "documents", "keep_existing duplicate resolution returns phone to list");

// 2e. Desktop viewport still auto-selects visible[0] when the open doc leaves the view.
globalThis.window.innerWidth = 1280;
docs.view = "folder";
docs.folder = "Finance/Tax";
await docs.refresh();
assert.equal(docs.selected?.id, "d1", "desktop auto-selects first visible document");
await docs.moveDocument("d1", "Finance/Utilities");
assert.equal(docs.selected?.id, "d2", "desktop selects next visible document when current leaves folder");
console.log("OK");
"""

NOTES_PHONE_RESET_TEST = r"""
let pages = {
  "Keep": { path: "Keep", name: "Keep", text: "# Keep\nbody", rev: 1, links: [], backlinks: [], scope: "shared" },
  "Draft": {
    path: "Draft", name: "Draft", text: "# Draft\ncreated by AI", rev: 1,
    links: [], backlinks: [], scope: "shared", edit: { task: "task-1", label: "Created page" },
  },
};

globalThis.fetch = async (url, init = {}) => {
  const s = String(url);
  const method = (init.method || "GET").toUpperCase();
  if (s === "/api/notes") {
    const tree = Object.values(pages).map((p) => ({
      path: p.path, name: p.name, depth: 0, scope: p.scope, children: [],
    }));
    return okJson({ tree, skipped: [] });
  }
  if (s.startsWith("/api/notes/page?")) {
    const path = new URL("http://127.0.0.1" + s).searchParams.get("path");
    return okJson(pages[path]);
  }
  if (s.startsWith("/api/notes/versions?")) return okJson({ versions: [] });
  if (s.startsWith("/api/notes/chat")) return okJson({ messages: [] });
  if (method === "POST" && s === "/api/notes/undo-task") {
    delete pages["Draft"];
    return okJson({ ok: true });
  }
  return okJson({});
};

const { createRouter } = await import(u("router.js"));
const { Notes } = await import(u("notes.js"));

const router = createRouter();
const notes = new Notes(router.screenFor("notes"));
router.pickTab("notes");
await notes.show();

// 3a. When open page disappears while phone is on "note" screen (e.g. #note-mark-undo), afterModel returns to "notes".
await notes.open("Draft");
assert.equal(el("app").dataset.screen, "note");
assert.equal(notes.page?.path, "Draft");
await notes.undoMark();
assert.equal(notes.page, null);
assert.equal(el("note-body").hidden, true);
assert.equal(el("app").dataset.screen, "notes", "afterModel resets phone screen from note to notes tree");

// 3b. Open page removed while on "notechat": screen stays "notechat", then #note-chat-back goes to "notes".
pages["Temp"] = { path: "Temp", name: "Temp", text: "# Temp", rev: 1, links: [], backlinks: [], scope: "shared" };
await notes.loadTree();
await notes.open("Temp");
assert.equal(el("app").dataset.screen, "note");
el("note-ask").dispatchEvent({ type: "click" });
assert.equal(el("app").dataset.screen, "notechat");

delete pages["Temp"];
await notes.afterModel();
assert.equal(notes.page, null);
assert.equal(el("app").dataset.screen, "notechat", "afterModel leaves phone on notechat until user taps Back");
el("note-chat-back").dispatchEvent({ type: "click" });
assert.equal(el("app").dataset.screen, "notes", "#note-chat-back returns to notes tree when open page was cleared");

// 3c. When open page still exists, #note-chat-back returns to "note".
await notes.open("Keep");
el("note-ask").dispatchEvent({ type: "click" });
assert.equal(el("app").dataset.screen, "notechat");
await notes.afterModel();
assert.equal(notes.page?.path, "Keep");
assert.equal(el("app").dataset.screen, "notechat");
el("note-chat-back").dispatchEvent({ type: "click" });
assert.equal(el("app").dataset.screen, "note", "#note-chat-back returns to note when page still exists");

// 3d. If user already switched to another section, afterModel does not hijack data-screen.
await notes.open("Keep");
router.pickTab("chats");
assert.equal(el("app").dataset.section, "chats");
assert.equal(el("app").dataset.screen, "list");
delete pages["Keep"];
await notes.afterModel();
assert.equal(el("app").dataset.screen, "list", "afterModel must not overwrite screen of another section");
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


def test_todos_phone_detail_resets_to_list_when_selected_disappears() -> None:
    _run_node(TODOS_PHONE_RESET_TEST)


def test_documents_phone_sync_selection_clears_and_returns_to_list() -> None:
    _run_node(DOCS_PHONE_RESET_TEST)


def test_notes_phone_after_model_and_chat_back_reset_to_tree() -> None:
    _run_node(NOTES_PHONE_RESET_TEST)
