# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for #1414 and #1443: files and unsent text in the composer belong to their chat, and a message sent
to a stopped engine stays in the input."""

from __future__ import annotations

from harness import expect, wait_until

CHIPS = "#attach-chips .attach-name"


def _attach(page, name: str) -> None:
    page.set_input_files("#attach-input", {"name": name, "mimeType": "text/plain", "buffer": b"hello"})
    wait_until(lambda: name in page.inner_text("#attach-chips"), f"{name} shows as a chip")


def _chips(page) -> list[str]:
    return page.locator(CHIPS).all_text_contents()


def _new_chat(env, page) -> None:
    env.to_list(page)
    page.click("#new-chat")


def _open_chat(env, page, title: str) -> None:
    env.to_list(page)
    page.click(f"#chat-list .item >> text={title}")
    wait_until(lambda: page.inner_text("#chat-title") == title, f"{title} is open")


def test_attachments_stay_in_their_chat(env) -> None:
    page = env.open()
    _open_chat(env, page, "Rust lifetimes")
    _attach(page, "report.txt")
    _new_chat(env, page)
    expect(_chips(page) == [], f"a new chat starts without the file: {_chips(page)}")
    expect(page.locator("#attach-chips").is_hidden(), "the chip row is hidden in the new chat")
    _open_chat(env, page, "Garden plan")
    expect(_chips(page) == [], f"another chat does not get the file: {_chips(page)}")
    _open_chat(env, page, "Rust lifetimes")
    expect(_chips(page) == ["report.txt"], f"the chat it was added in still has it: {_chips(page)}")


def test_unsent_text_stays_in_its_chat(env) -> None:
    page = env.open()
    _open_chat(env, page, "Rust lifetimes")
    page.fill("#input", "draft A")
    _new_chat(env, page)
    expect(page.input_value("#input") == "", f"a new chat starts empty: {page.input_value('#input')!r}")
    page.fill("#input", "draft B")
    _open_chat(env, page, "Rust lifetimes")
    expect(page.input_value("#input") == "draft A", f"the chat gets its own draft back: {page.input_value('#input')!r}")
    _open_chat(env, page, "Garden plan")
    expect(page.input_value("#input") == "", f"another chat does not get a draft: {page.input_value('#input')!r}")
    _new_chat(env, page)
    expect(page.input_value("#input") == "draft B", f"the new chat keeps its text: {page.input_value('#input')!r}")


def test_new_chat_drops_files_added_in_a_new_chat(env) -> None:
    page = env.open()
    _new_chat(env, page)
    _attach(page, "report.txt")
    _new_chat(env, page)
    expect(_chips(page) == [], f"New chat clears files added in the new chat: {_chips(page)}")


def test_stopped_engine_keeps_the_message(env) -> None:
    env.fx.engine("down")
    page = env.open()
    page.wait_for_selector("#engine-banner:not([hidden])", timeout=15000)
    page.fill("#input", "hello there")
    page.click("#send")
    wait_until(lambda: page.locator("#send").is_enabled() and not page.locator("#stop").is_visible(), "send settled")
    page.wait_for_timeout(500)
    expect(page.input_value("#input") == "hello there", f"the text stays in the input: {page.input_value('#input')!r}")
    expect(page.locator("#notice").is_hidden(), "no second box: the banner is the one place")
    expect(page.locator("#engine-start").is_visible(), "the banner offers Start")
    expect("tona start" not in page.inner_text("body"), "no terminal command next to the Start button")
    expect("hello there" not in page.inner_text("#messages"), "the unsent message is not in the history")


COMPOSER = [
    test_attachments_stay_in_their_chat,
    test_unsent_text_stays_in_its_chat,
    test_new_chat_drops_files_added_in_a_new_chat,
    test_stopped_engine_keeps_the_message,
]
