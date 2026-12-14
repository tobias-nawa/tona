# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for Issue #606: local-only scope toggles, classic update banner, and Settings About & Licenses."""

from __future__ import annotations

import json

from harness import expect, wait_until


def _open_tab(env, page, tab_id: str) -> None:
    if env.phone:
        env.to_list(page)
    page.click(tab_id)


def _open_settings(env, page) -> None:
    if env.phone:
        env.to_list(page)
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=15000)


def test_scope_lock_toggles_and_isolation(env) -> None:
    """Attachment chips, chat rows, and notes support local-only lock toggles that exclude from shared search."""
    page = env.open()
    page.set_input_files(
        "#attach-input",
        {"name": "private-brief.txt", "mimeType": "text/plain", "buffer": b"Top secret brief contents."},
    )
    page.wait_for_selector("#attach-chips .attach-chip .attach-scope", timeout=15000)
    chip_lock = page.locator("#attach-chips .attach-chip .attach-scope").first
    expect(chip_lock.get_attribute("aria-pressed") == "false", "composer attachment starts shared")
    expect(chip_lock.get_attribute("title") == "Remember in this chat only", "composer lock hover title")
    chip_lock.click()
    expect(chip_lock.get_attribute("aria-pressed") == "true", "composer attachment locks to local")
    expect("This chat only" in page.inner_text("#attach-chips"), "locked composer chip shows This chat only badge")

    page.fill("#input", "Summarize attached private brief")
    page.click("#send")
    wait_until(lambda: "Western Australia" in page.inner_text("#messages"), "assistant answer rendered")
    wait_until(lambda: page.locator("li.msg.assistant[aria-busy='true']").count() == 0, "stream completed")

    # Sent attachment chip preserves local-only state and remains toggleable.
    sent_lock = page.locator(".msg.user .attach-chip.sent .attach-scope").first
    expect(sent_lock.get_attribute("aria-pressed") == "true", "sent attachment chip stays local")
    expect(sent_lock.get_attribute("title") == "Remembered in this chat only", "sent chip active title")

    # Assistant reply to a local-attachment turn automatically inherits local-only scope and stays toggleable.
    asst_lock = page.locator("li.msg.assistant .msg-act-scope").last
    expect(
        asst_lock.get_attribute("aria-pressed") == "true",
        "assistant reply to local attachment inherits local scope",
    )
    expect("This chat only" in asst_lock.inner_text(), "locked message shows This chat only label")
    asst_lock.click()
    wait_until(lambda: asst_lock.get_attribute("aria-pressed") == "false", "assistant message unlocked to shared")
    asst_lock.click()
    wait_until(lambda: asst_lock.get_attribute("aria-pressed") == "true", "assistant message re-locked")
    expect("This chat only" in asst_lock.inner_text(), "re-locked message shows This chat only label")

    hits = page.evaluate(
        "async () => (await (await fetch('/api/search?q=quokka', {headers:{'X-Tona-App':'1'}})).json()).hits"
    )
    expect(all("quokka" not in (h.get("snippet") or "").lower() for h in hits), f"locked message leaked: {hits}")

    # Toggle note scope in Notes header and confirm tree indicator + search exclusion.
    _open_tab(env, page, "#tab-notes")
    page.locator("#note-tree button.pgname", has_text="Reading list").first.click()
    page.wait_for_selector("#note-body:not([hidden])", timeout=15000)
    note_lock = page.locator("#note-scope")
    expect(note_lock.get_attribute("aria-pressed") == "false", "note starts shared")
    expect(note_lock.get_attribute("title") == "Remember in this note only", "note lock hover title")
    note_lock.click()
    wait_until(lambda: note_lock.get_attribute("aria-pressed") == "true", "note locked")
    expect("This note only" in page.inner_text("#note-scope"), "locked note button shows This note only")
    expect(note_lock.get_attribute("title") == "Remembered in this note only", "note active title")
    if not env.phone:
        wait_until(lambda: page.locator("#note-tree .pg-lock").count() >= 1, "local note shows lock in tree")

    note_hits = page.evaluate(
        "async () => (await (await fetch('/api/search?q=Pragmatic', {headers:{'X-Tona-App':'1'}})).json()).hits"
    )
    expect(len(note_hits) == 0, f"locked note leaked into search: {json.dumps(note_hits)}")


def test_update_banner_and_about_licenses(env) -> None:
    """Update banner shows on newer cached version, copies, and stays dismissed; Settings shows About & Licenses."""
    page = env.open()
    expect(page.locator("#update-banner").is_hidden(), "update banner stays hidden when no update is cached")

    env.fx.update_status(True, "1.0.1")
    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector("#update-banner:not([hidden])", timeout=15000)
    banner_text = page.inner_text("#update-banner")
    expect("v1.0.1" in banner_text and "tona update" in banner_text, f"unexpected update banner: {banner_text!r}")

    page.click("#update-copy")
    page.click("#update-dismiss")
    wait_until(lambda: page.locator("#update-banner").is_hidden(), "dismiss hides update banner")

    # Reload confirms dismissal persisted for exact version 1.0.1.
    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector("#app:not([hidden])", timeout=15000)
    expect(page.locator("#update-banner").is_hidden(), "dismissed update banner stays hidden after reload")

    # Settings -> About & Third-Party Licenses.
    _open_settings(env, page)
    wait_until(lambda: "v1.0.0" in page.inner_text("#about-version"), "Settings shows version and MIT")
    expect("MIT" in page.inner_text("#about-version"), "Settings shows MIT license")
    notice = page.inner_text("#about-notice")
    expect("Nothing leaves your machine." in notice, f"unexpected workspace notice: {notice!r}")
    page.click("#about-licenses-details summary")
    wait_until(lambda: len(page.inner_text("#about-licenses-text").strip()) > 40, "third-party licenses rendered")
    if env.phone:
        page.click("#settings-close")
    else:
        page.click("#new-chat")


SCOPE_UPDATES = [
    test_scope_lock_toggles_and_isolation,
    test_update_banner_and_about_licenses,
]
