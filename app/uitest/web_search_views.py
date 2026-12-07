# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for web search approval cards, arbitrary URL prompts, auto-skip, and privacy guard (#106)."""

from __future__ import annotations

from harness import expect, settle, wait_until

WAIT = 15000


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def _wait_text(page, selector: str, text: str) -> None:
    wait_until(lambda: text in page.inner_text(selector), f"{text!r} in {selector}")


def _card_touch_targets(page, view: str) -> None:
    small = page.evaluate(
        """() => [...document.querySelectorAll(".web-card button, .web-card input[type='text']")]
        .map((e) => [e, e.getBoundingClientRect()])
        .filter(([, r]) => r.width > 0 && r.height > 0 && (r.width < 43.5 || r.height < 43.5))
        .map(([e, r]) => `${e.tagName.toLowerCase()}.${e.className} ${Math.round(r.width)}x${Math.round(r.height)}`)"""
    )
    expect(not small, f"{view}: controls under 44 px: {small}")


def _send_prompt(page, text: str) -> None:
    page.fill("#input", text)
    page.click("#send")


def test_web_search_approval_and_citations(env) -> None:
    """Model proposes editable queries; user edits/adds/removes, approves, result link fetches, and source cites."""
    errors: list[str] = []
    page = env.open()
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.on("pageerror", lambda err: errors.append(str(err)))

    _send_prompt(page, "Run a web search about quokkas")
    page.wait_for_selector('.web-card[data-approval-kind="search"]', timeout=WAIT)
    card = page.locator('.web-card[data-approval-kind="search"]').first
    expect(card.locator("code").first.inner_text().strip() == "html.duckduckgo.com", "provider host is shown")
    expect(card.locator(".web-q-input").count() == 2, "two proposed queries rendered as editable inputs")
    _no_hscroll(page, "web-search-approval")
    if env.phone:
        _card_touch_targets(page, "web-search-approval")

    # Remove second query, edit first query, add a new query, then approve.
    card.locator(".web-q-rm").nth(1).click()
    expect(card.locator(".web-q-input").count() == 1, "removing a query drops its row")
    card.locator(".web-q-input").first.fill("quokka Rottnest Island habitat")
    card.locator(".web-add-q").click()
    expect(card.locator(".web-q-input").count() == 2, "adding a query creates a new input row")
    card.locator(".web-q-input").nth(1).fill("Western Australia quokka")
    card.locator(".web-actions .send").click()

    _wait_text(page, "#messages", "Rottnest Island")
    page.wait_for_selector(".web-sources .web-src-chip", timeout=WAIT)
    expect("Quokka Habitat Guide" in page.inner_text(".web-sources"), "fetched page appears as a citable source")
    _no_hscroll(page, "web-search-cited")

    # Clicking the cited source opens it in the Sources tab with its extracted text.
    page.locator(".web-sources .web-src-chip").first.click()
    page.wait_for_selector("#src-body:not([hidden])", timeout=WAIT)
    expect("Quokka Habitat Guide" in page.inner_text("#src-title"), "source detail opens from chat citation")
    expect(not errors, f"console/page errors: {errors}")


def test_web_search_decline_and_url_approval(env) -> None:
    """Declining search sends nothing; arbitrary non-result PDF URL requires explicit fetch approval."""
    page = env.open()
    _send_prompt(page, "Run a web search about quokkas")
    page.wait_for_selector('.web-card[data-approval-kind="search"]', timeout=WAIT)
    page.locator('.web-card[data-approval-kind="search"] .web-actions .ghost').first.click()
    _wait_text(page, "#messages", "did not search the web")

    _send_prompt(page, "Please fetch pdf report")
    page.wait_for_selector('.web-card[data-approval-kind="fetch"]', timeout=WAIT)
    card = page.locator('.web-card[data-approval-kind="fetch"]').first
    expect("https://papers.example.org/annual-wildlife-report.pdf" in card.inner_text(), "exact URL shown")
    _no_hscroll(page, "web-fetch-approval")
    if env.phone:
        _card_touch_targets(page, "web-fetch-approval")

    card.locator(".web-actions .send").click()
    _wait_text(page, "#messages", "annual-wildlife-report.pdf")
    _no_hscroll(page, "web-fetch-after")


def test_web_search_auto_skip_and_privacy_guard(env) -> None:
    """Always skip runs clean queries automatically, while local document overlap still forces approval."""
    page = env.open()
    _send_prompt(page, "Run clean auto search")
    page.wait_for_selector('.web-card[data-approval-kind="search"]', timeout=WAIT)
    card = page.locator('.web-card[data-approval-kind="search"]').first
    card.locator(".web-skip input").check()
    card.locator(".web-actions .send").click()
    _wait_text(page, "#messages", "Go 1.27")

    # Clean follow-up query skips approval automatically.
    _send_prompt(page, "Run clean auto search again")
    wait_until(
        lambda: page.locator(".ran-line .ran-action").count() >= 1, "auto-approved search shows Ask before searching"
    )
    expect(
        page.locator('.web-card[data-approval-kind="search"]:not(.resolved)').count() == 0,
        "no prompt on clean auto query",
    )

    # Query matching seeded local document overrides always-skip and shows privacy warning.
    _send_prompt(page, "Run leak check on my invoice")
    page.wait_for_selector(".web-card.has-guard", timeout=WAIT)
    guard_card = page.locator(".web-card.has-guard").first
    expect("Privacy check" in guard_card.inner_text(), "privacy guard banner is shown")
    expect("document" in guard_card.inner_text().lower(), "matched local document is named")
    _no_hscroll(page, "web-search-guard")
    guard_card.locator(".web-actions .ghost").click()
    _wait_text(page, "#messages", "Kept your document details local")

    # Verify the Sources panel toggle reflects auto-approve state and toggles back off cleanly.
    env.to_list(page)
    page.click("#tab-sources")
    page.wait_for_selector("#web-auto-approve", timeout=WAIT)
    wait_until(lambda: page.get_attribute("#web-auto-approve", "aria-checked") == "true", "toggle shows auto-skip on")
    page.click("#web-auto-approve")
    wait_until(lambda: page.get_attribute("#web-auto-approve", "aria-checked") == "false", "toggle turns auto-skip off")
    settle()
    _no_hscroll(page, "sources-web-toggle")


WEB_SEARCH = [
    test_web_search_approval_and_citations,
    test_web_search_decline_and_url_approval,
    test_web_search_auto_skip_and_privacy_guard,
]
