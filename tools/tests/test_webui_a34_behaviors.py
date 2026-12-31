# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Behavioral Node ESM tests for Attempt 34 WebUI fixes: stale note rev, todo chat history bound, expired approvals."""

import shutil
import subprocess
from pathlib import Path

import pytest
from test_webui_a18_behaviors import SHIM_EXT
from test_webui_a22_behaviors import JS_HELPERS
from test_webui_behaviors import DOM_SHIM

REPO_ROOT = Path(__file__).resolve().parents[2]
JS_DIR = REPO_ROOT / "app" / "web" / "js"

NOTE_409_TEST = r"""
const pages = { Keep: { path: "Keep", name: "Keep", text: "v1", rev: 1, links: [], backlinks: [], scope: "shared" } };
let saves = [];
globalThis.fetch = async (url, init = {}) => {
  const s = String(url);
  const method = (init.method || "GET").toUpperCase();
  if (s === "/api/notes") {
    return okJson({ tree: [{ path: "Keep", name: "Keep", depth: 0, scope: "shared", children: [] }], skipped: [] });
  }
  if (s.startsWith("/api/notes/page?")) return okJson(pages.Keep);
  if (method === "PUT" && s === "/api/notes/page") {
    const body = JSON.parse(init.body);
    saves.push(body);
    if (body.rev !== pages.Keep.rev) {
      const err = { error: "changed", message: "The page changed" };
      return { ok: false, status: 409, statusText: "Conflict", json: async () => err };
    }
    pages.Keep = { ...pages.Keep, text: body.text, rev: body.rev + 1 };
    return okJson(pages.Keep);
  }
  if (s.startsWith("/api/notes/versions?")) return okJson({ versions: [] });
  if (s.startsWith("/api/notes/chat")) return okJson({ messages: [] });
  return okJson({});
};
const { createRouter } = await import(u("router.js"));
const { Notes } = await import(u("notes.js"));
const router = createRouter();
const notes = new Notes(router.screenFor("notes"));
router.pickTab("notes");
await notes.show();
await notes.open("Keep", true);

// The chat edits the page: an idle open page follows it.
pages.Keep = { ...pages.Keep, text: "v2 by chat", rev: 2 };
await notes.afterModel();
assert.equal(notes.page.rev, 2);
assert.equal(el("note-editor").value, "v2 by chat");

// Typing makes the page dirty; a later change elsewhere leaves the editor text alone and the save hits a 409.
el("note-editor").value = "my edit";
notes.edited();
pages.Keep = { ...pages.Keep, text: "v3 by todo", rev: 3 };
notes.page = { ...notes.page, rev: 2 };
assert.equal(await notes.save(), false);
assert.equal(notes.page.rev, 3, "the new rev is adopted");
assert.equal(el("note-editor").value, "my edit", "typed text is kept");
assert.equal(notes.dirty, true);
assert.ok(allText(el("note-notice")).includes("notes.changed_elsewhere"));
assert.equal(await notes.save(), true, "saving again overwrites on purpose");
assert.equal(pages.Keep.text, "my edit");
console.log("OK");
"""

TODO_HISTORY_TEST = r"""
const { todoChatHistory, TODO_HISTORY_BYTES } = await import(u("todos-detail.js"));
const entries = [];
for (let i = 0; i < 40; i++) entries.push({ q: `q${i}`, a: "ä".repeat(1000), pending: false, error: false });
entries.push({ q: "pending", a: "", pending: true, error: false });
const h = todoChatHistory(entries);
const bytes = h.reduce((n, m) => n + new TextEncoder().encode(m.content).length, 0);
assert.ok(bytes <= TODO_HISTORY_BYTES, `history ${bytes} exceeds bound`);
assert.ok(h.length > 0 && h.length < 80);
assert.equal(h[h.length - 2].content, "q39", "newest turn is kept");
assert.equal(h[0].role, "user");
console.log("OK");
"""

APPROVAL_EXPIRED_TEST = r"""
let streams = [];
globalThis.fetch = async (url, init = {}) => {
  const s = String(url);
  if (s === "/api/chats" && init.method === "POST") return okJson({ id: "c1" });
  if (s === "/api/chats/c1/messages" && init.method === "POST") {
    const stream = controllableSse(init.signal);
    stream.push("web_approval", { id: "w1", kind: "search", host: "h", queries: ["q"] });
    stream.push("delta", { text: "Answer without the search." });
    stream.push("done", { content: "Answer without the search." });
    stream.close();
    return { ok: true, status: 200, body: stream.body };
  }
  if (s.startsWith("/api/web-search/approvals/")) {
    const err = { error: "not_found", message: "gone" };
    return { ok: false, status: 404, statusText: "Not Found", json: async () => err };
  }
  return okJson({});
};
const { DocumentsChat } = await import(u("documents-chat.js"));
const doc = { id: "d1", title: "T", orig_name: "t.pdf", pages: [{ n: 1, text: "x" }] };
const dc = new DocumentsChat({ getDoc: () => doc, openChat: () => {}, onNotice: () => {} });
dc.render(doc);
el("doc-chat-input").value = "Q";
await dc.submit();
assert.equal(el("doc-chat-thread").querySelector(".web-card"), null, "unresolved card is dropped after the turn");

// A 404 on resolve expires the card instead of re-enabling it.
const { buildWebApprovalCard } = await import(u("web-approval.js"));
const card = buildWebApprovalCard({ id: "w2", kind: "search", host: "h", queries: ["q"] }, {});
card.querySelector(".send").click();
await new Promise((r) => setTimeout(r, 15));
assert.equal(card.classList.contains("resolved"), true);
assert.ok(allText(card).includes("web.approval_expired"));
assert.equal(card.querySelector(".send"), null, "no clickable button is left");
console.log("OK");
"""


def _run_node(body: str) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed in PATH")
    script = DOM_SHIM + SHIM_EXT + JS_HELPERS + body
    res = subprocess.run(
        [node, "--input-type=module", "-e", script, str(JS_DIR)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, f"node failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert res.stdout.strip().endswith("OK")


def test_note_409_adopts_rev_and_keeps_text() -> None:
    _run_node(NOTE_409_TEST)


def test_todo_chat_history_is_bounded() -> None:
    _run_node(TODO_HISTORY_TEST)


def test_doc_chat_drops_unresolved_cards_and_404_expires() -> None:
    _run_node(APPROVAL_EXPIRED_TEST)
