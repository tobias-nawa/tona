# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for #1416: one final state per answer, the sidebar in the interface language, and a plain
sentence for an image the model cannot read."""

from __future__ import annotations

import base64
import os
from pathlib import Path

from ended_views import ENDED
from harness import expect, wait_until

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")

# A connection that breaks after the first words, as on a laptop that sleeps mid-answer: the real request runs, the
# page sees a network error, and the server keeps the partial answer as stopped.
CUT_STREAM = """
const realFetch = window.fetch.bind(window);
window.fetch = async (url, opts) => {
  const res = await realFetch(url, opts);
  if (!String(url).endsWith('/messages') || (opts && opts.method) !== 'POST') return res;
  const reader = res.body.getReader();
  const body = new ReadableStream({
    async pull(ctrl) {
      const { value, done } = await reader.read();
      if (done) { ctrl.close(); return; }
      ctrl.enqueue(value);
      if (new TextDecoder().decode(value).includes('Answer')) {
        await new Promise((r) => setTimeout(r, 200));
        reader.cancel();
        ctrl.error(new TypeError('network error'));
      }
    }
  });
  return new Response(body, { status: res.status, headers: res.headers });
};
"""


def _page(env, locale: str):
    """A page in its own context so the browser language is the one asked for."""
    width = 400 if env.phone else 1280
    ctx = env.ctx.browser.new_context(viewport={"width": width, "height": 800}, locale=locale, reduced_motion="reduce")
    page = ctx.new_page()
    page.goto(env.fx.link)
    page.wait_for_selector("#app:not([hidden])", timeout=15000)
    page.wait_for_selector("#chat-list li", state="attached", timeout=15000)
    return ctx, page


def _send_image(page, text: str) -> None:
    page.set_input_files("#attach-input", {"name": "scan.png", "mimeType": "image/png", "buffer": PNG})
    wait_until(lambda: "scan.png" in page.inner_text("#attach-chips"), "the image shows as a chip")
    page.fill("#input", text)
    page.click("#send")


def test_failed_answer_has_one_final_state(env) -> None:
    env.fx.engine("slow")
    ctx, page = _page(env, "en-US")
    try:
        page.evaluate("1")  # the page is loaded; reload with the init script in place
        page.add_init_script(CUT_STREAM)
        page.reload()
        page.wait_for_selector("#chat-list li", state="attached", timeout=15000)
        page.fill("#input", "first question")
        page.click("#send")
        wait_until(lambda: page.locator(".msg-note").count() == 1, "the failure is shown")
        page.wait_for_timeout(2500)  # the partial answer is reloaded from the server
        line = page.inner_text(".msg-note")
        expect(
            line == "The connection to Tona was lost. Reload this page when Tona is back.",
            f"one plain line for a lost connection: {line!r}",
        )
        expect("network error" not in page.inner_text("body"), "no raw error text on the page")
        expect(page.locator("#notice").is_hidden(), "no second box above the chat")
        status = page.inner_text("#status")
        expect(status != "Answer complete.", f"a failed answer is not announced as complete: {status!r}")
        expect(page.locator(".msg .cut").count() == 0, "no second end marker next to the failure notice")
    finally:
        ctx.close()


def test_image_without_vision_says_what_to_do(env) -> None:
    ctx, page = _page(env, "en-US")
    try:
        _send_image(page, "what does it say?")
        page.wait_for_selector(".msg-note", timeout=15000)
        note = page.inner_text(".msg-note")
        expect(
            "cannot read images" in note and "choose a model" in note.lower(),
            f"plain sentence with a next step: {note!r}",
        )
        expect("tower" not in page.inner_text("body"), "no engine jargon on the page")
        expect(page.locator("#notice").is_hidden(), "the sentence is not in the notice above the chat")
        prev = page.evaluate("document.querySelector('.msg-note').previousElementSibling.className")
        expect("user" in prev, f"the sentence sits right under the message it belongs to: {prev!r}")
    finally:
        ctx.close()


def test_german_interface_translates_default_title_and_image_sentence(env) -> None:
    ctx, page = _page(env, "de-DE")
    try:
        _send_image(page, "Was steht darauf?")
        page.wait_for_selector(".msg-note", timeout=15000)
        expect(
            "Bilder lesen" in page.inner_text(".msg-note"), f"German image sentence: {page.inner_text('.msg-note')!r}"
        )
        items = page.locator("#chat-list .item").all_text_contents()
        expect("New chat" not in items and "Neuer Chat" in items, f"sidebar in German: {items}")
    finally:
        ctx.close()


def test_answer_cut_by_engine_stop_has_one_plain_line(env) -> None:
    env.fx.engine("slow")
    env.fx.slow_hold(prefill=False, tail=True)
    page = env.open()
    page.fill("#input", "First slow question")
    page.click("#send")
    wait_until(lambda: "Answer" in page.inner_text("#messages"), "the answer has started")
    env.fx.engine("down")  # closes the engine's connection in the middle of the answer
    wait_until(lambda: page.locator(".msg-note").count() == 1, "the cut is shown once")
    wait_until(lambda: page.locator("#engine-start").is_visible(), "the engine banner offers Start")
    page.wait_for_timeout(2500)  # the partial answer is reloaded from the server
    line = page.inner_text(".msg-note")
    expect(line == "The answer stopped because the engine stopped.", f"one plain line: {line!r}")
    body = page.inner_text("body")
    expect("EOF" not in body and "reading the engine" not in body, "no raw error text on the page")
    expect(page.locator(".msg-note").count() == 1, "still one line after the reload")
    expect(page.locator("#notice").is_hidden(), "no second box above the chat")
    expect(
        page.locator("#messages button:has-text('Start')").count() == 0,
        "no second Start button next to the answer",
    )
    expect(page.locator("#engine-start").is_visible(), "the banner is the one place with Start")


def test_stopped_after_a_start_shows_start_within_seconds(env) -> None:
    env.fx.engine("down")
    page = env.open()
    page.wait_for_selector("#engine-start", state="visible", timeout=15000)
    page.click("#engine-start")
    wait_until(lambda: page.locator("#engine-banner").is_hidden(), "the engine is ready after Start", 20)
    env.fx.engine("down")  # `tona stop` from a terminal, well inside 60 s of the start
    wait_until(lambda: page.locator("#engine-start").is_visible(), "Start shows without waiting a minute", 9)
    text = page.inner_text("#engine-banner-text")
    expect("Starting" not in text, f"the banner does not claim a start: {text!r}")
    if not env.phone:
        expect(page.get_attribute("#rail-status", "data-state") == "stopped", "the rail says Stopped")


def test_busy_engine_is_not_offered_a_start(env) -> None:
    """An engine that accepts the connection and does not answer is busy: the page says so in plain words and has no
    Start button, because a second engine beside it would fill the graphics memory."""
    env.fx.engine("busy")
    page = env.open()
    page.wait_for_selector("#engine-banner:not([hidden])", timeout=20000)
    wait_until(lambda: "busy" in page.inner_text("#engine-banner-text"), "the banner says busy", 20)
    text = page.inner_text("#engine-banner-text")
    expect("not running" not in text and "Starting" not in text, f"the banner does not claim a stop: {text!r}")
    expect(page.locator("#engine-start").is_hidden(), "no Start button next to a busy engine")
    expect("busy or still loading" in text, f"plain words: {text!r}")
    if not env.phone:
        expect(page.get_attribute("#rail-status", "data-state") == "busy", "the rail says Busy")
        expect(page.inner_text("#rail-status-text") == "Busy", "the rail label is Busy, not Loading")
    shots = Path(os.environ.get("TONA_BUSY_SHOTS", ""))
    if shots.name:
        shots.mkdir(parents=True, exist_ok=True)
        for width, height in ((1280, 800), (400, 820)):
            page.set_viewport_size({"width": width, "height": height})
            page.wait_for_timeout(300)
            page.screenshot(path=str(shots / f"busy-banner-{width}.png"))
    env.fx.engine("up")


ANSWER_STATE = [
    test_failed_answer_has_one_final_state,
    test_image_without_vision_says_what_to_do,
    test_german_interface_translates_default_title_and_image_sentence,
    test_answer_cut_by_engine_stop_has_one_plain_line,
    test_stopped_after_a_start_shows_start_within_seconds,
    test_busy_engine_is_not_offered_a_start,
    *ENDED,
]
