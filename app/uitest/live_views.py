# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for live engine status (Idle/Running/Stopped), prefill/streaming animations, and message queue."""

from __future__ import annotations

from harness import expect, wait_until


def _wait_text(page, selector: str, text: str) -> None:
    wait_until(lambda: text in page.inner_text(selector), f"{text!r} in {selector}")


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def test_live_status_and_prefill(env) -> None:
    """Sidebar footer stays quiet when Idle, shows Running while streaming and Stopped when down."""
    env.fx.engine("slow")
    env.fx.slow_hold(prefill=True, tail=True)
    page = env.open()
    if not env.phone:
        wait_until(lambda: page.get_attribute("#rail-status", "data-state") == "idle", "rail status starts Idle")
        expect(page.locator("#rail-status").is_hidden(), "idle rail status stays hidden per design guide")

    page.fill("#input", "First slow question")
    page.click("#send")
    page.wait_for_selector("li.msg.assistant.is-prefilling .prefill-dots", timeout=15000)
    if not env.phone:
        expect(page.locator("#rail-status").is_visible(), "running rail status is visible")
        expect(page.get_attribute("#rail-status", "data-state") == "running", "rail status turns Running")
        expect(page.inner_text("#rail-status-text") == "Running", "label reads Running")

    # Release prefill; once the first delta arrives, prefill dots clear and streaming Markdown renders with aria-busy.
    env.fx.slow_release("prefill")
    wait_until(
        lambda: (
            page.locator("li.msg.assistant[aria-busy='true'] .stream-text").count() == 1
            and "Answer" in page.inner_text("#messages")
            and page.locator(".prefill-dots").count() == 0
        ),
        "prefill clears on first delta while streaming",
    )
    env.fx.slow_release("tail")
    _wait_text(page, "#messages", "Western Australia")
    wait_until(lambda: page.locator("li.msg.assistant[aria-busy='true']").count() == 0, "busy clears after stream")
    if not env.phone:
        expect(page.get_attribute("#rail-status", "data-state") == "idle", "rail status returns to Idle")
        expect(page.locator("#rail-status").is_hidden(), "idle rail status hides again after stream")

    env.fx.engine("down")
    page.reload()
    page.wait_for_selector("#engine-banner:not([hidden])", timeout=15000)
    if not env.phone:
        wait_until(lambda: page.get_attribute("#rail-status", "data-state") == "stopped", "rail status shows Stopped")
        expect(page.locator("#rail-status").is_visible(), "stopped rail status is visible")
        expect(page.inner_text("#rail-status-text") == "Stopped", "label reads Stopped")


def test_message_queue_and_send_now(env) -> None:
    """User can type while streaming, queue with Enter, auto-drain sequentially, cancel with X, and Send now."""
    env.fx.engine("slow")
    env.fx.slow_hold(prefill=False, tail=True)
    page = env.open()
    page.fill("#input", "First slow question")
    page.click("#send")
    page.wait_for_selector("li.msg.assistant[aria-busy='true']", timeout=15000)
    expect(not page.locator("#input").is_disabled(), "composer input stays enabled while streaming")

    # Queue a follow-up message while the first answer is still streaming.
    page.fill("#input", "Queued follow-up")
    page.press("#input", "Enter")
    page.wait_for_selector("#queue-bar:not([hidden])", timeout=15000)
    expect("Queued follow-up" in page.inner_text("#queue-text"), "queue bar shows queued snippet")
    _no_hscroll(page, "queue-bar")

    # Cancel restores the queued text to the empty composer; re-queue to test natural sequential drain.
    page.click("#queue-cancel")
    expect(page.locator("#queue-bar").is_hidden(), "queue bar hides after cancel")
    expect(page.input_value("#input") == "Queued follow-up", "cancel restores queued text into empty input")
    page.press("#input", "Enter")
    page.wait_for_selector("#queue-bar:not([hidden])", timeout=15000)

    # First turn finishes, then the queued turn automatically drains and answers.
    env.fx.slow_release("tail")
    _wait_text(page, "#messages", "from the queued follow-up turn.")
    expect(page.locator("#queue-bar").is_hidden(), "queue bar clears once drained")

    # Send now aborts the active stream and immediately sends the queued message.
    env.fx.slow_hold(prefill=False, tail=True)
    page.fill("#input", "Another slow prompt")
    page.press("#input", "Enter")
    page.wait_for_selector("li.msg.assistant[aria-busy='true']", timeout=15000)
    page.fill("#input", "Urgent now")
    page.press("#input", "Enter")
    page.wait_for_selector("#queue-bar:not([hidden])", timeout=15000)
    page.click("#queue-send-now")
    _wait_text(page, "#messages", "immediately after Send now.")
    expect(page.locator("#queue-bar").is_hidden(), "queue bar hides after Send now")


LIVE = [
    test_live_status_and_prefill,
    test_message_queue_and_send_now,
]
