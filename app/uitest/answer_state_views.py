# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for #1416: one final state per answer, the sidebar in the interface language, and a plain
sentence for an image the model cannot read."""

from __future__ import annotations

import base64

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
        wait_until(lambda: "network error" in page.inner_text("#notice"), "the failure is shown")
        page.wait_for_timeout(2500)  # the partial answer is reloaded from the server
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


ANSWER_STATE = [
    test_failed_answer_has_one_final_state,
    test_image_without_vision_says_what_to_do,
    test_german_interface_translates_default_title_and_image_sentence,
]
