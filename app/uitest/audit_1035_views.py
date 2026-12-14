# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for #1035: local-scope document chat isolation and notes chat page-switch reload."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000


def _open_tab(env, page, tab_id: str) -> None:
    if env.phone:
        env.to_list(page)
    page.click(tab_id)


def _open_note_from_tree(env, page, name: str) -> None:
    if env.phone and page.locator("#note-chat-back").is_visible():
        page.click("#note-chat-back")
    if env.phone and page.locator("#note-back").is_visible():
        page.click("#note-back")
    page.locator("#note-tree button.pgname", has_text=name).first.click()
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)


def _show_notes_chat(env, page) -> None:
    if env.phone and page.locator("#note-ask").is_visible():
        page.click("#note-ask")
    page.wait_for_selector("#note-chat-input", state="visible", timeout=WAIT)


def test_audit1035_local_doc_chat_stays_local_without_rename(env) -> None:
    """Local-scope doc chat sends scope=local on every turn, skips rename, and stays out of search and sync."""
    page = env.open()
    _open_tab(env, page, "#tab-documents")
    page.locator('#doc-folder-tree [data-folder-path="Manuals/Workshop"]').click()
    page.locator("#doc-rows .doc-row", has_text="Helios-9 Compressor Manual").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)

    # Lock the document to scope=local.
    doc_lock = page.locator("#doc-scope")
    if doc_lock.get_attribute("aria-pressed") != "true":
        doc_lock.click()
        wait_until(lambda: doc_lock.get_attribute("aria-pressed") == "true", "document locked to local")

    # Record chat creation, rename, and message send requests made by DocumentsChat.
    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__docChat1035 = { created: [], renames: [], messages: [] };
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            const method = (init?.method || (typeof input === "object" ? input?.method : "") || "GET").toUpperCase();
            const bodyText = typeof init?.body === "string" ? init.body : "";
            if (method === "POST" && url === "/api/chats") {
              const resp = await orig(input, init);
              const clone = resp.clone();
              clone.json().then((j) => window.__docChat1035.created.push(j.id)).catch(() => {});
              return resp;
            }
            if (method === "PATCH" && /\\/api\\/chats\\/[^/?]+$/.test(url)) {
              window.__docChat1035.renames.push({ url, body: bodyText });
            }
            if (method === "POST" && /\\/api\\/chats\\/[^/?]+\\/messages$/.test(url)) {
              window.__docChat1035.messages.push({ url, body: JSON.parse(bodyText || "{}") });
            }
            return orig(input, init);
          };
        }"""
    )

    page.fill("#doc-chat-input", "SECRET_DOC_TURN_ONE_1035")
    page.click("#doc-chat-send")
    wait_until(
        lambda: (
            page.locator("#doc-chat-thread .doc-chat-a").count() == 1 and page.locator("#doc-chat-input").is_enabled()
        ),
        "first local doc chat turn completed",
    )

    page.fill("#doc-chat-input", "SECRET_DOC_TURN_TWO_1035")
    page.click("#doc-chat-send")
    wait_until(
        lambda: (
            page.locator("#doc-chat-thread .doc-chat-a").count() == 2 and page.locator("#doc-chat-input").is_enabled()
        ),
        "second local doc chat turn completed",
    )

    rec = page.evaluate("() => window.__docChat1035")
    expect(len(rec["created"]) == 1, f"expected 1 created chat, got {rec['created']!r}")
    expect(len(rec["renames"]) == 0, f"local doc chat must not call PATCH rename: {rec['renames']!r}")
    expect(len(rec["messages"]) == 2, f"expected 2 sent messages, got {rec['messages']!r}")
    for idx, msg in enumerate(rec["messages"]):
        expect(msg["body"].get("scope") == "local", f"turn {idx} missing scope=local: {msg!r}")

    chat_id = rec["created"][0]
    hits = page.evaluate(
        "async () => (await (await fetch('/api/search?q=SECRET_DOC_TURN_ONE_1035',"
        " {headers:{'X-Tona-App':'1'}})).json()).hits"
    )
    expect(len(hits) == 0, f"local doc chat leaked into search: {hits!r}")

    sync_chats = page.evaluate(
        "async () => ((await (await fetch('/api/sync?since=0', {headers:{'X-Tona-App':'1'}})).json()).chats || [])"
    )
    expect(all(c.get("id") != chat_id for c in sync_chats), f"local doc chat leaked into /api/sync: {sync_chats!r}")


def test_audit1035_notes_chat_reloads_with_page_param_on_switch(env) -> None:
    """Switching from a local note to a shared note clears private turns and reloads ?page=<new>."""
    page = env.open()
    _open_tab(env, page, "#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)

    # Record every GET /api/notes/chat request URL.
    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__noteChatGets1035 = [];
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            const method = (init?.method || (typeof input === "object" ? input?.method : "") || "GET").toUpperCase();
            if (method === "GET" && url.startsWith("/api/notes/chat")) {
              window.__noteChatGets1035.push(url);
            }
            return orig(input, init);
          };
        }"""
    )

    _open_note_from_tree(env, page, "Reading list")
    note_lock = page.locator("#note-scope")
    if note_lock.get_attribute("aria-pressed") != "true":
        note_lock.click()
        wait_until(lambda: note_lock.get_attribute("aria-pressed") == "true", "Reading list locked to local")

    _show_notes_chat(env, page)
    page.fill("#note-chat-input", "PRIVATE_NOTE_TURN_1035")
    page.click("#note-chat-send")
    wait_until(
        lambda: (
            "PRIVATE_NOTE_TURN_1035" in page.inner_text("#note-chat-msgs")
            and page.locator("#note-chat-input").is_enabled()
        ),
        "private notes chat turn rendered",
    )

    # Switch to a shared note: private turn must disappear and GET /api/notes/chat?page=Home must run.
    _open_note_from_tree(env, page, "Home")
    _show_notes_chat(env, page)
    wait_until(
        lambda: "PRIVATE_NOTE_TURN_1035" not in page.inner_text("#note-chat-msgs"),
        "private notes chat turn cleared on switch to shared note",
    )
    gets = page.evaluate("() => window.__noteChatGets1035")
    expect(any("page=Home" in u for u in gets), f"expected GET /api/notes/chat?page=Home, got {gets!r}")

    # Switch back to the local note: GET /api/notes/chat?page=Reading+list must restore the private turn.
    _open_note_from_tree(env, page, "Reading list")
    _show_notes_chat(env, page)
    wait_until(
        lambda: "PRIVATE_NOTE_TURN_1035" in page.inner_text("#note-chat-msgs"),
        "private notes chat turn restored when returning to local note",
    )
    gets = page.evaluate("() => window.__noteChatGets1035")
    expect(
        any("page=Reading" in u for u in gets),
        f"expected GET /api/notes/chat?page=Reading..., got {gets!r}",
    )


AUDIT_1035 = [
    test_audit1035_local_doc_chat_stays_local_without_rename,
    test_audit1035_notes_chat_reloads_with_page_param_on_switch,
]
