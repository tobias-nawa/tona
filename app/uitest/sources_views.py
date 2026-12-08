# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for the Sources tab: list, search, filter, upload, detail, keep forever, delete, and forget."""

from __future__ import annotations

from harness import expect, wait_until


def _wait_text(page, selector: str, text: str) -> None:
    wait_until(lambda: text in page.inner_text(selector), f"{text!r} in {selector}")


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def test_sources_flow(env) -> None:
    """Sources tab lists seeded uploads, filters, searches, uploads a new file, keeps forever, deletes, and forgets."""
    page = env.open()
    env.to_list(page)
    page.click("#tab-sources")
    page.wait_for_selector("#src-list .src", timeout=15000)
    expect("borrowing-notes.md" in page.inner_text("#src-list"), "seeded Markdown source appears")
    expect("quarterly-report.pdf" in page.inner_text("#src-list"), "seeded PDF source appears")
    _no_hscroll(page, "sources-list")

    # Search and filter
    page.fill("#src-search", "borrowing")
    wait_until(lambda: "quarterly-report.pdf" not in page.inner_text("#src-list"), "search narrows list")
    expect("borrowing-notes.md" in page.inner_text("#src-list"), "search keeps matching source")
    page.fill("#src-search", "")
    wait_until(lambda: "quarterly-report.pdf" in page.inner_text("#src-list"), "clearing search restores list")

    page.click('#src-filters .chip[data-kind="web"]')
    _wait_text(page, "#src-empty-list", "No matching sources.")
    page.click('#src-filters .chip[data-kind=""]')
    page.wait_for_selector("#src-list .src", timeout=15000)

    # Open Markdown source detail
    page.click("#src-list .src >> text=borrowing-notes.md")
    page.wait_for_selector("#src-body:not([hidden])", timeout=15000)
    expect("Every value has one owner." in page.inner_text("#src-view"), "Markdown source text renders")
    expect(page.locator("#src-text").is_visible(), "Text (.md) action visible for Markdown source")
    _no_hscroll(page, "source-detail")

    # Keep forever toggles
    page.click("#src-keep")
    _wait_text(page, "#src-keep", "Allow forgetting")

    # Upload a new Markdown file and verify it opens automatically
    if env.phone:
        page.click("#src-back")
        page.wait_for_selector("#src-add", timeout=15000)
    page.set_input_files(
        "#src-file",
        {
            "name": "release-checklist.md",
            "mimeType": "text/markdown",
            "buffer": b"# Release checklist\n\n- Run full verification suite.\n",
        },
    )
    _wait_text(page, "#src-title", "release-checklist.md")
    expect("Run full verification suite." in page.inner_text("#src-view"), "uploaded Markdown renders immediately")

    # Delete the uploaded source
    page.click("#src-delete")
    page.wait_for_selector("#src-delete-dialog[open]", timeout=15000)
    page.click("#src-delete-confirm")
    wait_until(lambda: "release-checklist.md" not in page.inner_text("#src-list"), "deleted source leaves list")

    # Toggle 90-day forgetting setting in Settings
    page.click("#settings-open-sources" if env.phone else "#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=15000)
    expect(page.get_attribute("#src-forget", "aria-checked") == "false", "forgetting defaults to off")
    page.click("#src-forget")
    wait_until(lambda: page.get_attribute("#src-forget", "aria-checked") == "true", "forgetting toggles on")
    if env.phone:
        page.click("#settings-close")
    else:
        page.click("#tab-sources")
    page.click("#settings-open-sources" if env.phone else "#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=15000)
    wait_until(lambda: page.get_attribute("#src-forget", "aria-checked") == "true", "forgetting persists")
    page.click("#src-forget")
    wait_until(lambda: page.get_attribute("#src-forget", "aria-checked") == "false", "forgetting toggles back off")
    if env.phone:
        page.click("#settings-close")
    else:
        page.click("#tab-sources")


SOURCES = [test_sources_flow]
