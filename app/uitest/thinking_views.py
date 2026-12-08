# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for the 4-level thinking effort selector (Off / Low / Medium / High) in the chat composer."""

from __future__ import annotations

from harness import expect, settle, wait_until

WAIT = 15000


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def _send_and_wait(page, prompt: str, expected: str) -> None:
    page.fill("#input", prompt)
    page.click("#send")
    wait_until(lambda: expected in page.inner_text("#messages"), f"{expected!r} in #messages")
    wait_until(lambda: page.locator("#stop").is_hidden(), "stream finished")


def _check_phone_target(page) -> None:
    box = page.locator("#think-btn").bounding_box()
    expect(box is not None and box["width"] >= 43.5 and box["height"] >= 43.5, f"think-btn phone target: {box}")


def test_thinking_effort_selector(env) -> None:
    """Select Off/Low/Medium/High, verify localStorage persistence, request payload, and Light/Dark layout."""
    errors: list[str] = []
    page = env.open()
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.on("pageerror", lambda err: errors.append(str(err)))

    # Default state is Off (reasoning_effort: "none").
    expect(page.inner_text("#think-label").strip() == "Off", "default thinking label is Off")
    expect(page.get_attribute("#think-btn", "data-effort") == "none", "default data-effort is none")
    _no_hscroll(page, "thinking-default")
    if env.phone:
        _check_phone_target(page)

    _send_and_wait(page, "Run effort check default", "Effort received: none.")
    expect(page.locator("#messages details.thinking").count() == 0, "no thinking block when effort is Off")

    # Open menu, verify all 4 options, pick High, and confirm persistence across reload.
    page.click("#think-btn")
    page.wait_for_selector("#think-menu:not([hidden])", timeout=WAIT)
    labels = [el.inner_text().strip() for el in page.locator("#think-menu .think-opt-name").all()]
    expect(labels == ["Off", "Low", "Medium", "High"], f"expected 4 effort levels, got {labels}")
    _no_hscroll(page, "thinking-menu-open")

    page.click('#think-menu .think-opt[data-effort="high"]')
    expect(page.locator("#think-menu").is_hidden(), "menu closes after choosing High")
    expect(page.inner_text("#think-label").strip() == "High", "button shows High")
    expect(page.get_attribute("#think-btn", "data-effort") == "high", "data-effort is high")

    page.reload()
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    expect(page.inner_text("#think-label").strip() == "High", "High persists across reload")
    expect(page.get_attribute("#think-btn", "data-effort") == "high", "data-effort persists across reload")

    _send_and_wait(page, "Run effort check high", "Effort received: high.")
    expect(page.locator("#messages details.thinking").count() >= 1, "thinking block shown when effort is High")

    # Keyboard selection from High -> ArrowUp -> Enter picks Medium; click Low and verify payload.
    page.focus("#think-btn")
    page.keyboard.press("ArrowDown")
    page.wait_for_selector("#think-menu:not([hidden])", timeout=WAIT)
    page.keyboard.press("ArrowUp")
    page.keyboard.press("Enter")
    expect(page.inner_text("#think-label").strip() == "Medium", "keyboard navigation selects Medium")
    _send_and_wait(page, "Run effort check medium", "Effort received: medium.")

    page.click("#think-btn")
    page.click('#think-menu .think-opt[data-effort="low"]')
    expect(page.inner_text("#think-label").strip() == "Low", "button shows Low")
    _send_and_wait(page, "Run effort check low", "Effort received: low.")

    # Verify Dark mode has zero overflow or errors, then reset to Off.
    page.emulate_media(color_scheme="dark")
    settle()
    _no_hscroll(page, "thinking-dark")
    page.emulate_media(color_scheme="light")

    page.click("#think-btn")
    page.click('#think-menu .think-opt[data-effort="none"]')
    expect(page.inner_text("#think-label").strip() == "Off", "resets cleanly to Off")
    expect(not errors, f"console/page errors: {errors}")


THINKING = [test_thinking_effort_selector]
