# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for web search approval cards, arbitrary URL prompts, auto-skip, and privacy guard (#106)."""

from __future__ import annotations

from contrast import assert_wcag_contrast
from harness import expect, settle, wait_until

WAIT = 15000


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def _wait_text(page, selector: str, text: str) -> None:
    wait_until(lambda: text in page.inner_text(selector), f"{text!r} in {selector}")


def _card_touch_targets(page, view: str) -> None:
    small = page.evaluate(
        """() => [...document.querySelectorAll(".web-card button, .web-card input[type='text'], .web-card select")]
        .map((e) => [e, e.getBoundingClientRect()])
        .filter(([, r]) => r.width > 0 && r.height > 0 && (r.width < 43.5 || r.height < 43.5))
        .map(([e, r]) => `${e.tagName.toLowerCase()}.${e.className} ${Math.round(r.width)}x${Math.round(r.height)}`)"""
    )
    expect(not small, f"{view}: controls under 44 px: {small}")


def _send_prompt(page, text: str) -> None:
    page.fill("#input", text)
    page.click("#send")


def _open_chat(page, env) -> None:
    if env.phone:
        env.to_list(page)
    if page.locator("#tab-chats").is_visible():
        page.click("#tab-chats")
    page.locator("#chat-list li").first.click()
    page.wait_for_selector("#input", state="visible", timeout=WAIT)


def _set_locale(page, env, locale: str) -> None:
    if env.phone:
        env.to_list(page)
        if page.locator("#tab-chats").is_visible():
            page.click("#tab-chats")
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)
    page.select_option("#lang-select", locale)
    wait_until(lambda: page.get_attribute("html", "lang") == locale, f"html lang switches to {locale}")
    _open_chat(page, env)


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
    """Permission dropdown supports Allow this time, Always allow (with hint), and Never allow (persists disabled)."""
    page = env.open()
    _send_prompt(page, "Run clean auto search")
    page.wait_for_selector('.web-card[data-approval-kind="search"]', timeout=WAIT)
    card = page.locator('.web-card[data-approval-kind="search"]').first
    select = card.locator(".web-perm-select")
    hint = card.locator(".web-perm-hint")
    submit = card.locator(".web-actions .send")
    expect(select.input_value() == "once", "permission dropdown defaults to Allow this time")
    expect(hint.is_hidden(), "privacy guard hint stays hidden for Allow this time")
    expect(submit.inner_text().strip() == "Search", "primary button says Search for Allow this time")

    select.select_option("always")
    expect(hint.is_visible(), "privacy guard hint appears when Always allow is selected")
    expect(submit.inner_text().strip() == "Search", "primary button says Search for Always allow")
    submit.click()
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

    # Never allow persists disabled in settings, cancels the pending search, and can be re-enabled in Sources.
    _open_chat(page, env)
    _send_prompt(page, "Run a web search about quokkas")
    page.wait_for_selector('.web-card[data-approval-kind="search"]:not(.resolved)', timeout=WAIT)
    never_card = page.locator('.web-card[data-approval-kind="search"]:not(.resolved)').first
    never_select = never_card.locator(".web-perm-select")
    never_submit = never_card.locator(".web-actions .send")
    never_select.select_option("never")
    expect(never_card.locator(".web-perm-hint").is_hidden(), "privacy guard hint stays hidden for Never allow")
    expect(never_submit.inner_text().strip() == "Save & cancel", "primary button switches to Save & cancel")
    never_submit.click()
    _wait_text(page, "#messages", "Skipped web search (disabled)")

    env.to_list(page)
    page.click("#tab-sources")
    page.wait_for_selector("#web-disabled-row:not([hidden])", timeout=WAIT)
    page.click("#web-enable-btn")
    wait_until(lambda: page.locator("#web-disabled-row").is_hidden(), "re-enabling hides disabled notice")
    settle()


def test_web_search_german_labels_and_dropdown(env) -> None:
    """German UI localizes the 3-option dropdown, WCAG contrast passes in Light/Dark, and ran lines are German."""
    page = env.open()
    _set_locale(page, env, "de")
    _send_prompt(page, "Run a web search about quokkas")
    page.wait_for_selector('.web-card[data-approval-kind="search"]', timeout=WAIT)
    card = page.locator('.web-card[data-approval-kind="search"]').first
    opts = card.locator(".web-perm-select option").all_inner_texts()
    expect(opts == ["Diesmal erlauben", "Immer erlauben", "Nie erlauben"], f"German dropdown options: {opts}")
    card.locator(".web-perm-select").select_option("always")
    expect(card.locator(".web-perm-hint").is_visible(), "German helper hint visible on Immer erlauben")
    settle()
    assert_wcag_contrast(page, f"web-search-de-light-{env.tag}")
    page.emulate_media(color_scheme="dark")
    settle()
    assert_wcag_contrast(page, f"web-search-de-dark-{env.tag}")
    page.emulate_media(color_scheme="light")
    settle()
    card.locator(".web-perm-select").select_option("once")
    card.locator(".web-actions .send").click()
    _wait_text(page, "#messages", "Rottnest Island")
    ran_texts = page.locator("#messages .ran-line").all_inner_texts()
    expect(
        any("Im Web gesucht" in txt and "Anfragen" in txt and "Ergebnis" in txt for txt in ran_texts),
        f"German search ran line: {ran_texts}",
    )
    expect(any("Abgerufen: wildlife.example.org" in txt for txt in ran_texts), f"German fetch ran line: {ran_texts}")


WEB_SEARCH = [
    test_web_search_approval_and_citations,
    test_web_search_decline_and_url_approval,
    test_web_search_auto_skip_and_privacy_guard,
    test_web_search_german_labels_and_dropdown,
]
