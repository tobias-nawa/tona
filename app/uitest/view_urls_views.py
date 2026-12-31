# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for #1510: every view has an address and a history entry; reload and links restore the view."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000

SEED_JS = """async () => {
  const h = { "X-Tona-App": "1", "Content-Type": "application/json" };
  await fetch("/api/notes/pages", {
    method: "POST", headers: h,
    body: JSON.stringify({ parent: "", name: "Route Target", text: "# Route Target\\nBody of the target page." }),
  });
}"""


def _hash(page) -> str:
    return page.evaluate("location.hash")


def _tab(env, page, tab: str) -> None:
    if env.phone:
        env.to_list(page)
    page.click(f"#tab-{tab}")


def test_views_have_addresses_and_back_stays_in_the_app(env) -> None:
    page = env.open()
    page.evaluate(SEED_JS)
    _tab(env, page, "notes")
    wait_until(lambda: _hash(page) == "#/notes", "the notes view has an address")
    page.click("#note-tree >> text=Route Target")
    wait_until(lambda: _hash(page) == "#/notes/Route%20Target", f"a page has an address: {_hash(page)!r}")
    _tab(env, page, "todos")
    wait_until(lambda: _hash(page) == "#/todos", "the todos view has an address")
    page.go_back()
    wait_until(lambda: page.get_attribute("#app", "data-section") == "notes", "Back returns to the open page")
    wait_until(lambda: _hash(page) == "#/notes/Route%20Target", "the address follows Back")
    wait_until(lambda: page.locator("#note-body").is_visible(), "the page is shown again")
    page.go_back()
    wait_until(lambda: _hash(page) == "#/notes", "Back returns to the notes view")
    expect(page.url.startswith(env.base), "Back stayed in the app")
    # The address names the notes view without a page, and the screen shows it that way.
    wait_until(lambda: page.locator("#note-body").is_hidden(), "no page is open under #/notes")
    wait_until(lambda: page.locator("#note-empty").is_visible() or env.phone, "the empty state shows (desktop)")
    page.wait_for_timeout(400)
    expect(_hash(page) == "#/notes", f"the address stays what the screen shows: {_hash(page)!r}")
    page.go_forward()
    wait_until(lambda: _hash(page) == "#/notes/Route%20Target", "Forward opens the page again")
    wait_until(lambda: page.locator("#note-body").is_visible(), "the page is shown after Forward")


def test_phone_list_from_a_page_is_its_own_entry(env) -> None:
    page = env.open()
    page.evaluate(SEED_JS)
    _tab(env, page, "notes")
    page.click("#note-tree >> text=Route Target")
    wait_until(lambda: _hash(page) == "#/notes/Route%20Target", "a page has an address")
    if env.phone:
        page.click("#note-back")
        wait_until(lambda: _hash(page) == "#/notes", f"the list has its own address: {_hash(page)!r}")
        page.go_back()
        wait_until(lambda: _hash(page) == "#/notes/Route%20Target", "Back returns to the page")
        wait_until(lambda: page.locator("#note-body").is_visible(), "the page is shown")
    else:
        page.click("#tab-todos")
        page.click("#tab-notes")
        wait_until(lambda: _hash(page) == "#/notes/Route%20Target", "the notes tab shows the open page and its address")


def test_documents_address_names_the_open_document(env) -> None:
    page = env.open()
    _tab(env, page, "documents")
    wait_until(lambda: page.locator("#doc-rows .doc-row").count() >= 1, "documents are listed")
    if env.phone:
        page.locator("#doc-rows .doc-row").first.click()
        wait_until(lambda: _hash(page).startswith("#/documents/"), f"a document has an address: {_hash(page)!r}")
        opened = _hash(page)
        page.click("#doc-back")
        wait_until(lambda: _hash(page) == "#/documents", "the document list has its own address")
        page.go_back()
        wait_until(lambda: _hash(page) == opened, "Back returns to the document")
    else:
        wait_until(lambda: _hash(page).startswith("#/documents/"), f"the open document is named: {_hash(page)!r}")
        opened = _hash(page)
        page.evaluate("location.hash = '#/documents'")
        wait_until(lambda: _hash(page) == opened, "an address without a document is replaced by the open one")


def test_reload_and_deep_link_restore_the_view(env) -> None:
    page = env.open()
    page.evaluate(SEED_JS)
    page.goto(env.base + "/#/notes/Route%20Target")
    page.reload()
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    wait_until(lambda: page.get_attribute("#app", "data-section") == "notes", "a deep link opens the notes view")
    wait_until(lambda: "Body of the target page" in page.inner_text("#note-body"), "a deep link opens the page")
    page.reload()
    wait_until(lambda: "Body of the target page" in page.inner_text("#note-body"), "a reload keeps the page")
    expect(_hash(page) == "#/notes/Route%20Target", f"the address survives a reload: {_hash(page)!r}")
    page.goto(env.base + "/#/settings")
    page.reload()
    wait_until(lambda: page.get_attribute("#app", "data-section") == "settings", "settings open from a link")
    page.goto(env.base + "/#/nonsense/x")
    page.reload()
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    wait_until(lambda: page.get_attribute("#app", "data-section") == "chats", "an unknown address opens the chats")


def test_reload_during_an_answer_reopens_the_chat(env) -> None:
    env.fx.engine("slow")
    env.fx.slow_hold(prefill=False, tail=True)
    page = env.open()
    page.fill("#input", "First slow question")
    page.click("#send")
    wait_until(lambda: "Answer" in page.inner_text("#messages"), "the answer has started")
    wait_until(lambda: _hash(page).startswith("#/chat/"), f"the open chat has an address: {_hash(page)!r}")
    address = _hash(page)
    page.reload()
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    expect(_hash(page) == address, f"the address survives a reload: {_hash(page)!r}")
    wait_until(lambda: "First slow question" in page.inner_text("#messages"), "the chat is open again")
    wait_until(lambda: "Answer" in page.inner_text("#messages"), "the stored part of the answer is shown")
    wait_until(
        lambda: page.locator("#messages .cut, #messages .msg-note").count() >= 1, "the answer is marked as stopped"
    )


def test_each_open_chat_is_a_history_entry(env) -> None:
    page = env.open()
    if env.phone:
        env.to_list(page)
    items = page.locator("#chat-list li .item")
    expect(items.count() >= 2, "the fixture has two chats")
    items.nth(0).click()
    wait_until(lambda: _hash(page).startswith("#/chat/"), f"a chat has an address: {_hash(page)!r}")
    first = _hash(page)
    if env.phone:
        env.to_list(page)
    items.nth(1).click()
    wait_until(lambda: _hash(page).startswith("#/chat/") and _hash(page) != first, "the next chat has its own address")
    page.go_back()
    wait_until(lambda: _hash(page) == first, "Back opens the chat before")
    title = page.inner_text("#chat-title")
    expect(title.strip() != "", f"the chat is shown: {title!r}")


VIEW_URLS = [
    test_phone_list_from_a_page_is_its_own_entry,
    test_documents_address_names_the_open_document,
    test_each_open_chat_is_a_history_entry,
    test_views_have_addresses_and_back_stays_in_the_app,
    test_reload_and_deep_link_restore_the_view,
    test_reload_during_an_answer_reopens_the_chat,
]
