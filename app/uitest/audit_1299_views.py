# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright regression test for #1299: the Documents chat dock renders markdown like the main chat."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000

ANSWER = "The total is **EUR 42.00** (see [Invoice March p. 1](/api/documents/doc-1299#page=1))."

MOCK_JS = """(answer) => {
  const orig = window.fetch.bind(window);
  window.__origFetch1299 = orig;
  const enc = new TextEncoder();
  window.fetch = async (input, init = {}) => {
    const url = typeof input === "string" ? input : (input?.url || "");
    const method = (init?.method || "GET").toUpperCase();
    if (method === "POST" && url.includes("/api/chats/") && url.endsWith("/messages")) {
      const body = `event: delta\\ndata: ${JSON.stringify({ text: answer })}\\n\\n`
        + `event: done\\ndata: ${JSON.stringify({ content: answer })}\\n\\n`;
      return new Response(enc.encode(body), { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
    return orig(input, init);
  };
}"""


def test_audit1299_documents_chat_renders_markdown(env) -> None:
    """A finished dock answer shows bold text and a working citation link, not the raw markdown characters."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))
    if env.phone:
        env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.locator("#doc-rows .doc-row", has_text="Electricity Invoice March 2025").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    page.evaluate(MOCK_JS, ANSWER)

    page.fill("#doc-chat-input", "What is the total?")
    page.click("#doc-chat-send")
    wait_until(lambda: page.locator("#doc-chat-thread .doc-chat-a .md strong").count() == 1, "bold rendered")
    text = page.inner_text("#doc-chat-thread .doc-chat-a")
    expect("**" not in text and "](" not in text, f"no raw markdown left in the dock: {text!r}")
    expect(page.inner_text("#doc-chat-thread .md strong") == "EUR 42.00", "bold text is the answer figure")
    link = page.locator("#doc-chat-thread .md a, #doc-chat-thread .md button", has_text="Invoice March p. 1")
    expect(link.count() == 1, "citation link rendered as one control")
    page.evaluate("() => { window.fetch = window.__origFetch1299; }")
    page.screenshot(path="work/tmp/docchat-1280.png") if not env.phone else None
    expect(not errors, f"unexpected pageerrors: {errors}")


AUDIT_1299 = [test_audit1299_documents_chat_renders_markdown]
