# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for #1514: a change in one tab shows in the other tabs of the same session without a reload."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000

MAKE_CHAT_JS = """async () => {
  const { api } = await import("/js/api.js");
  const chat = await api.createChat();
  await api.rename(chat.id, "Made in the other tab");
  return chat.id;
}"""

MAKE_NOTE_JS = """async () => {
  const { notesApi } = await import("/js/api.js");
  await notesApi.create("", "Other Tab Page", "Written in the other tab.");
}"""


def _second_tab(env):
    page = env.ctx.new_page()
    page.goto(env.base + "/")
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    page.wait_for_selector("#chat-list li", state="attached", timeout=WAIT)
    return page


def test_chat_list_follows_another_tab(env) -> None:
    first = env.open()
    second = _second_tab(env)
    before = first.locator("#chat-list li").count()
    chat_id = second.evaluate(MAKE_CHAT_JS)
    wait_until(lambda: first.locator("#chat-list li").count() == before + 1, "the other tab shows the new chat")
    wait_until(lambda: first.locator("#chat-list").inner_text().count("Made in the other tab") == 1, "with its title")
    expect(bool(chat_id), "the chat was made")


def test_notes_follow_another_tab(env) -> None:
    first = env.open()
    second = _second_tab(env)
    if env.phone:
        env.to_list(first)
    first.click("#tab-notes")
    first.wait_for_selector("#note-tree", timeout=WAIT)
    second.evaluate(MAKE_NOTE_JS)
    wait_until(lambda: first.locator("#note-tree >> text=Other Tab Page").count() == 1, "the new page is in the tree")


TAB_SYNC = [test_chat_list_follows_another_tab, test_notes_follow_another_tab]
