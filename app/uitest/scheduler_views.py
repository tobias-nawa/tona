# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for the model scheduler UI (#67): inline chat guard and coding-waiting GPU return banner."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def _check_phone_targets(page, selector: str, view: str) -> None:
    boxes = page.evaluate(
        """(sel) => [...document.querySelectorAll(sel)].map((el) => {
            const r = el.getBoundingClientRect();
            return {text: el.textContent.trim(), w: r.width, h: r.height};
        })""",
        selector,
    )
    small = [b for b in boxes if b["w"] < 43.5 or b["h"] < 43.5]
    expect(not small, f"{view}: touch targets under 44px: {small}")


def test_scheduler_inline_chat_guard(env) -> None:
    """Sending a chat message while a coding agent is active prompts inline inside the chat only (#67)."""
    env.fx.engine("coding")
    page = env.open()

    # Never prompt outside chat when browsing without sending a message
    expect(page.locator(".scheduler-card").count() == 0, "no inline scheduler card before sending")
    expect(not page.locator("#switch-confirm-dialog").is_visible(), "no modal dialog outside chat")

    page.fill("#input", "Summarize the sprint notes")
    page.click("#send")
    page.wait_for_selector(".scheduler-card", timeout=WAIT)
    card_text = page.inner_text(".scheduler-card")
    expect("Coding agent is active" in card_text, f"guard text missing: {card_text!r}")
    expect("inference-engine" in card_text, f"project hint missing: {card_text!r}")
    _no_hscroll(page, "scheduler-guard")
    if env.phone:
        _check_phone_targets(page, ".scheduler-card button", "scheduler-guard")

    # Cancel restores the typed prompt cleanly without leaving an unanswered bubble
    page.click(".scheduler-card .sc-cancel")
    wait_until(lambda: page.locator(".scheduler-card").count() == 0, "guard card removed on cancel")
    expect(page.input_value("#input") == "Summarize the sprint notes", "prompt restored into composer on cancel")

    # Resending and clicking Answer here forces the reply cleanly
    page.click("#send")
    page.wait_for_selector(".scheduler-card .sc-answer", timeout=WAIT)
    page.click(".scheduler-card .sc-answer")
    wait_until(lambda: page.locator(".scheduler-card").count() == 0, "guard card removed on confirm")
    wait_until(
        lambda: page.locator(".msg.assistant").count() >= 1 and len(page.inner_text(".msg.assistant").strip()) > 0,
        "assistant answers after confirming Answer here",
    )


def test_scheduler_waiting_banner_and_yield(env) -> None:
    """While a coding agent waits for the GPU, tona-app shows a calm banner with Return GPU (#67)."""
    env.fx.engine("coding-wait")
    page = env.open()

    page.wait_for_selector("#scheduler-banner:not([hidden])", timeout=WAIT)
    banner_text = page.inner_text("#scheduler-banner-text")
    expect("Coding agent waiting for GPU" in banner_text, f"waiting banner text: {banner_text!r}")
    expect(page.locator("#scheduler-yield").is_visible(), "Return GPU button visible")
    _no_hscroll(page, "scheduler-waiting")
    if env.phone:
        _check_phone_targets(page, "#scheduler-yield", "scheduler-waiting")

    # Clicking Return GPU calls POST /api/engine/yield and clears the waiting banner
    page.click("#scheduler-yield")
    wait_until(lambda: page.locator("#scheduler-banner").is_hidden(), "waiting banner hides after Return GPU")


SCHEDULER = [test_scheduler_inline_chat_guard, test_scheduler_waiting_banner_and_yield]
