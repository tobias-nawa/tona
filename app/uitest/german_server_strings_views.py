# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""German UI: text the server sends in English must reach the screen in German (#1306).

The localization audits skip user-data areas (chat list, todo rows, notes) and the server's own messages, so an English
default title, due label or error message went unnoticed there. This test seeds exactly those and reads the screen."""

from __future__ import annotations

import re
from datetime import UTC, datetime

from harness import expect, wait_until
from todos_views import _open_todos, _select_view

WAIT = 15000

SEED_JS = """async () => {
  const day = (offset) => new Date(Date.now() + offset * 86400000).toISOString().slice(0, 10);
  const post = (path, body) => fetch(path, {
    method: "POST", headers: { "X-Tona-App": "1", "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  await post("/api/chats", { title: "" });
  const out = [];
  const todos = [["Due yesterday", -1], ["Due today", 0], ["Due tomorrow", 1], ["Due in ten days", 10]];
  for (const [title, offset] of todos) {
    const r = await post("/api/todos", { title, due_date: day(offset) });
    out.push(r.status + (r.ok ? "" : await r.text()));
  }
  return out;
}"""

FIXTURE_DAY = datetime(2026, 4, 1, 12, 0, tzinfo=UTC)
ENGLISH_DUE = ("Today", "Tomorrow", "Yesterday")


def _german(env):
    """The app in German with the seeded chat and todos."""
    page = env.open()
    # The fixture's server keeps the date of its seeded todos; the browser reads the same day.
    page.clock.install(time=FIXTURE_DAY)
    page.evaluate(SEED_JS)
    page.goto(f"{env.base}/?locale=de")
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    env.to_list(page)
    return page


def _chat_title(env, page) -> None:
    wait_until(
        lambda: page.locator("#chat-list li >> text=Neuer Chat").count() >= 1, "the default chat title is German"
    )
    expect(page.locator("#chat-list li >> text=New chat").count() == 0, "no English default title in the chat list")
    page.click("#chat-list li >> text=Neuer Chat >> nth=0")
    wait_until(lambda: page.inner_text("#chat-title").strip() == "Neuer Chat", "the open chat is titled in German")


def _due_labels(env, page) -> None:
    _open_todos(env, page)
    _select_view(env, page, "all")
    page.wait_for_selector("#todo-scroll .todo-title >> text=Due in ten days", timeout=WAIT)
    labels = page.locator("#todo-scroll .todo-due").all_inner_texts()
    for want in ("Heute", "Morgen", "Gestern"):
        expect(want in labels, f"due label {want!r} among {labels}")
    expect(not any(word in labels for word in ENGLISH_DUE), f"English due label left in {labels}")
    english_month = re.compile(r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d")
    expect(not any(english_month.match(label) for label in labels), f"English date format left in {labels}")


def _page_exists_error(env, page) -> None:
    env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    page.click("#note-new")
    page.wait_for_selector("#note-name-dialog[open]", timeout=WAIT)
    page.select_option("#note-parent", value="")
    page.fill("#note-name-input", "Reading list")
    page.click("#note-name-ok")
    wait_until(lambda: page.locator("#note-notice").is_visible(), "the notice of a duplicate page name appears")
    text = page.inner_text("#note-notice")
    expect("gibt es schon" in text, f"duplicate page name is explained in German, got {text!r}")
    expect("already there" not in text, f"no English server message, got {text!r}")


def test_server_strings_are_german(env) -> None:
    page = _german(env)
    _chat_title(env, page)
    _due_labels(env, page)
    _page_exists_error(env, page)


def _due_label_of(env, page, title: str) -> str:
    _open_todos(env, page)
    _select_view(env, page, "all")
    row = page.locator("#todo-scroll .todo-row", has=page.locator(f'.todo-title:text-is("{title}")'))
    row.wait_for(timeout=WAIT)
    return row.locator(".todo-due").inner_text()


def test_due_labels_follow_the_browser_day(env) -> None:
    """A todo due on 1 April reads Heute at 23:30 and Gestern at 00:30 on 2 April, whatever day the server is on."""
    page = env.open()
    page.clock.install(time=FIXTURE_DAY)
    page.evaluate(SEED_JS)
    page.goto(f"{env.base}/?locale=de")
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    for when, want in (
        (datetime(2026, 4, 1, 23, 30, tzinfo=UTC), "Heute"),
        (datetime(2026, 4, 2, 0, 30, tzinfo=UTC), "Gestern"),
        (datetime(2026, 3, 31, 23, 30, tzinfo=UTC), "Morgen"),
    ):
        page.clock.set_fixed_time(when)
        page.reload()
        page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
        env.to_list(page)
        got = _due_label_of(env, page, "Due today")
        expect(got == want, f"at {when:%Y-%m-%d %H:%M} a todo due 2026-04-01 reads {got!r}, want {want!r}")


GERMAN_SERVER_STRINGS = [test_server_strings_are_german, test_due_labels_follow_the_browser_day]
