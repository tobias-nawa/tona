# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests: one quiet line under an answer the engine cut off at its length limit or ended because it kept
repeating itself, kept after a reload of the chat, and no line under an answer that ended normally."""

from __future__ import annotations

from harness import expect, wait_until

LENGTH = "The answer reached its length limit."
LOOP = "The answer was ended because it kept repeating itself."


def _ask(env, state: str):
    env.fx.engine(state)
    page = env.open()
    page.fill("#input", "List everything")
    page.click("#send")
    wait_until(lambda: "The list goes on" in page.inner_text("#messages"), "the answer is shown")
    return page


def _line(page) -> list[str]:
    return page.locator(".msg.assistant .cut[data-ended]").all_text_contents()


def _check(env, state: str, text: str, other: str) -> None:
    page = _ask(env, state)
    wait_until(lambda: len(_line(page)) == 1, "one line under the answer")
    expect(_line(page) == [text], f"the line says {_line(page)!r}")
    expect(other not in page.inner_text("#messages"), "only one of the two lines")
    page.reload()
    page.wait_for_selector("#app:not([hidden])", timeout=15000)
    env.to_list(page)
    page.click("#chat-list .item >> text=List everything")
    page.wait_for_selector("#messages li >> nth=1", timeout=15000)
    wait_until(lambda: len(_line(page)) == 1 and _line(page)[0] == text, "the line is still there after a reload")


def test_answer_at_its_length_limit_says_so(env) -> None:
    _check(env, "ended-length", LENGTH, LOOP)


def test_answer_ended_by_the_loop_guard_says_so(env) -> None:
    _check(env, "ended-loop", LOOP, LENGTH)


def test_finished_answer_has_no_end_line(env) -> None:
    env.fx.engine("ok")
    page = env.open()
    page.fill("#input", "Say something")
    page.click("#send")
    wait_until(lambda: page.locator(".msg.assistant").count() >= 1, "an answer is shown")
    page.wait_for_timeout(1500)
    expect(len(_line(page)) == 0, "no end line under a finished answer")


def test_answer_shows_context_use_and_speed(env) -> None:
    env.fx.engine("usage")
    page = env.open()
    page.fill("#input", "List everything")
    page.click("#send")
    wait_until(lambda: "Here is the list." in page.inner_text("#messages"), "the answer is shown")
    wait_until(lambda: page.locator(".msg.assistant .usage").count() == 1, "one usage line under the answer")
    line = page.locator(".msg.assistant .usage").inner_text()
    expect("13.2K" in line and "62 tokens per second" in line, f"the usage line says {line!r}")
    page.reload()
    page.wait_for_selector("#app:not([hidden])", timeout=15000)
    env.to_list(page)
    page.click("#chat-list .item >> text=List everything")
    page.wait_for_selector("#messages li >> nth=1", timeout=15000)
    wait_until(lambda: page.locator(".msg.assistant .usage").count() == 1, "the line is still there after a reload")


ENDED = [
    test_answer_shows_context_use_and_speed,
    test_answer_at_its_length_limit_says_so,
    test_answer_ended_by_the_loop_guard_says_so,
    test_finished_answer_has_no_end_line,
]
