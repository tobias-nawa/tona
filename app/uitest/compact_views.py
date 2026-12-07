# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for automatic background summarization, summary divider, and single-retry guard."""

from __future__ import annotations

from harness import expect, wait_until


def _wait_text(page, selector: str, text: str) -> None:
    wait_until(lambda: text in page.inner_text(selector), f"{text!r} in {selector}")


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def test_compact_and_recovery(env) -> None:
    """context_too_long summarizes automatically, renders the divider, retries once, and guards loops."""
    page = env.open()
    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=15000)

    # 1. Automatic background summarization and seamless retry (zero user prompt, zero 'compact' jargon)
    env.fx.engine("overflow")
    page.fill("#input", "Continue with a lifetime example")
    page.click("#send")
    page.wait_for_selector("#compact-recovery:not([hidden])", timeout=15000)
    expect("Summarizing earlier messages" in page.inner_text("#recovery-text"), "shows calm summarizing status")
    _no_hscroll(page, "auto-summarizing")

    page.wait_for_selector(".compact-divider", timeout=15000)
    _wait_text(page, "#messages", "Conversation continued cleanly after summary.")
    expect(page.locator("#compact-recovery").is_hidden(), "status bar hides after automatic retry succeeds")

    divider = page.locator(".compact-divider")
    expect("Earlier messages summarized" in divider.inner_text(), "divider uses plain human label")
    expect("compact" not in divider.inner_text().lower(), "no compact jargon in UI")
    expect(not divider.evaluate("e => e.open"), "summary divider starts collapsed")
    page.click(".compact-summary")
    expect(divider.evaluate("e => e.open"), "summary divider expands on click")
    expect("Discussed Rust borrow lifetimes." in page.inner_text(".compact-body"), "expanded divider shows summary")
    _no_hscroll(page, "summary-expanded")

    # 2. Single-retry guard: when a message still overflows after summarizing once, stop and offer Start new chat
    env.fx.engine("overflow-hard")
    page.fill("#input", "Single message that still exceeds context")
    page.click("#send")
    page.wait_for_selector("#compact-new:visible", timeout=15000)
    expect(
        "This message is too long for the current model. Start a new chat or shorten it."
        in page.inner_text("#recovery-text"),
        "fallback explains message is too long after single retry",
    )
    _no_hscroll(page, "too-long-fallback")


COMPACT = [test_compact_and_recovery]
