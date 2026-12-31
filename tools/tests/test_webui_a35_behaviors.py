# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Behavioral Node ESM tests for Attempt 35 WebUI fixes: scope toggle identity, UTF-8 attachments, huge Markdown."""

import shutil
import subprocess
from pathlib import Path

import pytest
from test_webui_a18_behaviors import SHIM_EXT
from test_webui_a22_behaviors import JS_HELPERS
from test_webui_behaviors import DOM_SHIM

REPO_ROOT = Path(__file__).resolve().parents[2]
JS_DIR = REPO_ROOT / "app" / "web" / "js"

SSE_HELPERS = r"""
const sseBody = (events) => {
  const text = events.map(([n, d]) => `event: ${n}\ndata: ${JSON.stringify(d)}\n\n`).join("");
  const bytes = new TextEncoder().encode(text);
  let sent = false;
  const reader = {
    async read() {
      if (sent) return { done: true, value: undefined };
      sent = true;
      return { done: false, value: bytes };
    },
    async cancel() {},
  };
  return { getReader() { return reader; } };
};
const conflictBody = { error: "message_changed", message: "The chat changed." };
const conflict = () => ({ ok: false, status: 409, statusText: "Conflict", json: async () => conflictBody });
"""

SCOPE_EXPECT_TEST = r"""
const patches = [];
let reloads = [];
let answer409 = false;
globalThis.fetch = async (url, init = {}) => {
  const s = String(url);
  if (init.method === "PATCH" && s.includes("/scope")) {
    patches.push({ url: s, body: JSON.parse(init.body) });
    return answer409 ? conflict() : okJson({ scope: "local" });
  }
  if (s === "/api/chats/c1/messages" && init.method === "POST") {
    return { ok: true, status: 200, body: sseBody([
      ["start", { id: "c1", title: "T", user_index: 4, user_time: "2026-12-01T10:00:00.5Z" }],
      ["delta", { text: "A" }],
      ["done", { role: "assistant", content: "A", index: 5, time: "2026-12-01T10:00:01.25Z" }],
    ]) };
  }
  return okJson({});
};
const { ChatView } = await import(u("chat.js"));
const view = new ChatView({
  ensureChat: async () => "c1", updated: () => {}, engineDown: () => {}, onStreaming: () => {},
  reload: async (id) => { reloads.push(id); },
});
const chat = { id: "c1", title: "T", messages: [
  { role: "user", content: "q", time: "2026-12-01T09:00:00.123456789Z" },
  { role: "assistant", content: "a", time: "2026-12-01T09:00:01Z" },
] };
view.show(chat);

// History: the toggle names the stored role and time next to the index.
const userOpts = view.msgOpts("c1", 0, false, true, chat.messages[0]);
assert.equal(await userOpts.onToggleScope("local"), true);
assert.deepEqual(patches[0].body, { scope: "local", expect: { role: "user", time: "2026-12-01T09:00:00.123456789Z" } });
assert.ok(patches[0].url.endsWith("/messages/0/scope"));
const asstOpts = view.msgOpts("c1", 1, true, false, chat.messages[1]);
assert.equal(await asstOpts.onToggleAttachmentScope(2, "shared"), true);
assert.deepEqual(patches[1].body, {
  scope: "shared", attachment_index: 2, expect: { role: "assistant", time: "2026-12-01T09:00:01Z" },
});

// A 409 reloads the chat, shows the notice, and reports no change.
answer409 = true;
assert.equal(await userOpts.onToggleScope("local"), false);
assert.deepEqual(reloads, ["c1"]);
assert.equal(el("notice").textContent, "chat.scope_changed");
answer409 = false;

// A message without a stored time is never toggled blind.
const before = patches.length;
assert.equal(await view.msgOpts("c1", 0, false, false, { role: "user", content: "x" }).onToggleScope("local"), false);
assert.equal(patches.length, before);

// Streaming: index and time come from the start and done events, not from a local count.
view.show({ id: "c1", title: "T", messages: [] });
el("input").value = "hello";
await view.submit();
patches.length = 0;
const answerRow = [...el("messages").children].at(-1);
assert.ok(answerRow, "answer rendered");
const find = (node, pred) => (pred(node) ? node : (node.children || []).map((c) => find(c, pred)).find(Boolean));
const buttons = [];
const walk = (n) => { if (n.tagName === "BUTTON") buttons.push(n); (n.children || []).forEach(walk); };
[...el("messages").children].forEach(walk);
const isScope = (b) => (b.className || "").includes("scope") || (b.dataset && b.dataset.scope !== undefined);
const toggles = buttons.filter(isScope);
assert.ok(toggles.length >= 2, `scope buttons found: ${toggles.length}`);
for (const b of toggles) b.click();
await new Promise((r) => setTimeout(r, 20));
const seen = patches.map((p) => {
  const idx = p.url.split("/messages/")[1].split("/")[0];
  return `${idx}:${p.body.expect.role}:${p.body.expect.time}`;
}).sort();
assert.deepEqual(seen, ["4:user:2026-12-01T10:00:00.5Z", "5:assistant:2026-12-01T10:00:01.25Z"]);
console.log("OK");
"""

UTF8_ATTACH_TEST = r"""
const { ComposerAttachments } = await import(u("composer-attach.js"));
const errors = [];
const ca = new ComposerAttachments({ onChange: () => {}, onError: (m) => errors.push(m), onAudioFile: () => {} });
const file = (bytes, name) => ({
  name, type: "text/plain", size: bytes.length,
  arrayBuffer: async () => new Uint8Array(bytes).buffer,
  text: async () => new TextDecoder().decode(new Uint8Array(bytes)),
});
// "Gr\xfc\xdfe" in Windows-1252 is not valid UTF-8; the old file.text() path stored U+FFFD instead.
await ca.addFiles([file([0x47, 0x72, 0xfc, 0xdf, 0x65], "cp1252.txt")]);
assert.equal(ca.items.length, 0, "a non-UTF-8 file is refused");
assert.ok(errors.some((m) => m.includes("attach.err_not_utf8")), JSON.stringify(errors));
errors.length = 0;
await ca.addFiles([file([...new TextEncoder().encode("Grüße")], "utf8.txt")]);
assert.equal(ca.items.length, 1);
assert.equal(ca.items[0].text, "Grüße");
// A UTF-8 BOM is dropped by the decoder, so the stored text is the same size or smaller than the file.
await ca.addFiles([file([0xef, 0xbb, 0xbf, 0x41], "bom.txt")]);
assert.equal(ca.items.at(-1).text, "A");
console.log("OK");
"""

MARKDOWN_HUGE_TEST = r"""
const { renderMarkdown } = await import(u("markdown.js"));
const textOf = (n) => (n.children || []).map(textOf).join("") + (n.textContent || "");
const count = (n) => 1 + (n.children || []).reduce((a, c) => a + count(c), 0);
const t0 = Date.now();
// 256 KiB of two-character emphasis in one paragraph: one inline call with ~64k nodes.
let frag = renderMarkdown("*a* ".repeat(64 * 1024), new Map(), () => {});
assert.ok(frag.children.length >= 1);
assert.ok(count(frag) < 100000, `inline nodes are capped, got ${count(frag)}`);
assert.ok(textOf(frag).includes("*a*"), "text beyond the cap stays visible as plain text");
// 2 MiB of one-line headings: 512k blocks.
frag = renderMarkdown("# h\n".repeat(512 * 1024), new Map(), () => {});
assert.ok(count(frag) < 120000, `blocks are capped, got ${count(frag)}`);
assert.ok(textOf(frag).length > 1_000_000, "the rest of the source is still shown");
// A 2 MiB list and a table do not throw either.
frag = renderMarkdown("- x\n".repeat(512 * 1024), new Map(), () => {});
assert.ok(count(frag) < 120000);
frag = renderMarkdown("`c` ".repeat(256 * 1024), new Map(), () => {});
assert.ok(frag.children.length >= 1);
// Small input is unchanged.
frag = renderMarkdown("# Title\n\nSome *text* here.", new Map(), () => {});
assert.equal(frag.children.length, 2);
assert.ok(Date.now() - t0 < 20000, "rendering stays fast");
console.log("OK");
"""


def _run_node(body: str, timeout: int = 60) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed in PATH")
    script = DOM_SHIM + SHIM_EXT + JS_HELPERS + SSE_HELPERS + body
    res = subprocess.run(
        [node, "--input-type=module", "-e", script, str(JS_DIR)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert res.returncode == 0, f"node failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert res.stdout.strip().endswith("OK")


def test_scope_toggles_send_message_identity_and_handle_409() -> None:
    _run_node(SCOPE_EXPECT_TEST)


def test_text_attachment_must_be_utf8() -> None:
    _run_node(UTF8_ATTACH_TEST)


def test_markdown_huge_input_does_not_throw_or_explode() -> None:
    _run_node(MARKDOWN_HUGE_TEST, timeout=120)
