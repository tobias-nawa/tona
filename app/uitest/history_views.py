# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for Issue #658: Notes Version history inline timeline scrubber and diff view."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000

V2_TEXT = (
    "# Reading list\n\n"
    "1. The Pragmatic Programmer\n"
    "2. Designing Data-Intensive Applications\n"
    "3. Structure and Interpretation\n"
)
V3_TEXT = (
    "# Reading list\n\n"
    "1. The Pragmatic Programmer\n"
    "2. Systems Performance\n"
    "3. Structure and Interpretation\n"
    "4. Crafting Interpreters\n"
)


def _attach_error_guard(page) -> list[str]:
    errs: list[str] = []
    page.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
    page.on("console", lambda m: errs.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
    return errs


def _check_no_overflow(page, label: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{label}: page scrolls sideways by {wide}px")


def _check_phone_targets(page, label: str) -> None:
    sel = "#note-versions-open, #note-history-bar button, #note-history-bar input"
    small = page.evaluate(
        """(sel) => [...document.querySelectorAll(sel)]
          .filter((e) => !e.closest("[hidden]") && !e.hidden && getComputedStyle(e).visibility !== "hidden")
          .map((e) => [e.id, e.getBoundingClientRect()])
          .filter(([, r]) => r.width > 0 && r.height > 0 && (r.width < 43.5 || r.height < 43.5))
          .map(([id, r]) => `${id} ${Math.round(r.width)}x${Math.round(r.height)}`)""",
        sel,
    )
    expect(not small, f"{label}: controls under 44px: {small}")


def _open_reading_list(env, page) -> None:
    env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    page.click("#note-tree >> text=Reading list")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    wait_until(lambda: "1 version" in page.inner_text("#note-versions-count"), "initial 1 version loaded")


def _save_revision(page, text: str, expected_count: str) -> None:
    page.click("#note-edit")
    page.wait_for_selector("#note-editor:not([hidden])", timeout=WAIT)
    page.fill("#note-editor", text)
    page.click("#note-save")
    wait_until(lambda: expected_count in page.inner_text("#note-versions-count"), f"saved {expected_count}")
    page.click("#note-done")
    page.wait_for_selector("#note-view:not([hidden])", timeout=WAIT)


def _scrub_to(page, value: int) -> None:
    page.locator("#note-history-slider").evaluate(
        "(el, val) => { el.value = String(val); el.dispatchEvent(new Event('input', { bubbles: true })); }",
        value,
    )


def _verify_scrubber_and_diff(page, env) -> None:
    # Opens on latest historical version (Version 2 of 3) with live preview and Restore CTA visible.
    wait_until(lambda: page.inner_text("#note-history-label").strip() == "Version 2 of 3", "defaults to Version 2 of 3")
    expect("Structure and Interpretation" in page.inner_text("#note-view"), "v2 text previewed")
    expect("Crafting Interpreters" not in page.inner_text("#note-view"), "v3 line absent in v2 preview")
    expect(page.locator("#note-history-restore").is_visible(), "Restore button visible on historical version")
    expect(
        "B" in page.inner_text("#note-history-meta") or "KB" in page.inner_text("#note-history-meta"),
        "size shown in meta",
    )

    # Scrub slider to oldest (0 -> Version 1 of 3), then step Next to Version 2 and Current (Version 3 of 3).
    _scrub_to(page, 0)
    wait_until(lambda: page.inner_text("#note-history-label").strip() == "Version 1 of 3", "scrubbed to Version 1 of 3")
    wait_until(lambda: "Designing Data-Intensive Applications" in page.inner_text("#note-view"), "v1 preview rendered")
    expect(page.locator("#note-history-prev").is_disabled(), "Previous disabled at oldest version")

    page.click("#note-history-next")
    wait_until(lambda: page.inner_text("#note-history-label").strip() == "Version 2 of 3", "Next stepped to v2")
    page.click("#note-history-next")
    wait_until(
        lambda: (
            "Version 3 of 3" in page.inner_text("#note-history-label")
            and "Current" in page.inner_text("#note-history-label")
        ),
        "Next stepped to Current",
    )
    expect(page.locator("#note-history-next").is_disabled(), "Next disabled on Current")
    expect(page.locator("#note-history-restore").is_hidden(), "Restore hidden on Current")
    page.click("#note-history-prev")
    wait_until(
        lambda: page.inner_text("#note-history-label").strip() == "Version 2 of 3", "Previous stepped back to v2"
    )

    # Toggle Show changes diff view and verify added/removed lines plus scrubbing while diff is active.
    page.click("#note-history-diff")
    page.wait_for_selector("#note-view .nh-diff", timeout=WAIT)
    expect(page.get_attribute("#note-history-diff", "aria-pressed") == "true", "Show changes pressed")
    diff_text = page.inner_text("#note-view .nh-diff")
    expect("Changes from Version 2 to Current" in diff_text, f"diff header: {diff_text!r}")
    expect("Systems Performance" in diff_text and "Crafting Interpreters" in diff_text, "added lines shown in diff")
    expect("Designing Data-Intensive Applications" in diff_text, "removed line shown in diff")
    expect(page.locator("#note-view .nh-line-add").count() >= 2, "added diff rows present")
    expect(page.locator("#note-view .nh-line-del").count() >= 1, "removed diff rows present")

    # Check Light and Dark themes + phone 400x820 layout while diff view is open.
    if env.phone:
        page.set_viewport_size({"width": 400, "height": 820})
        _check_phone_targets(page, "history-diff-phone")
    for theme in ("light", "dark"):
        page.evaluate("(t) => { document.documentElement.dataset.theme = t; }", theme)
        _check_no_overflow(page, f"history-diff-{theme}-{env.tag}")
    page.evaluate("() => { document.documentElement.dataset.theme = 'light'; }")

    # Toggle Show changes off -> returns to rendered Markdown preview.
    page.click("#note-history-diff")
    wait_until(lambda: page.locator("#note-view .nh-diff").count() == 0, "diff closed")
    expect("Structure and Interpretation" in page.inner_text("#note-view"), "Markdown preview restored")


def _verify_keyboard_and_restore(page) -> None:
    # Keyboard shortcuts: focus outside slider to verify document-level ArrowLeft / ArrowRight / Escape.
    page.locator("#note-history-diff").focus()
    page.keyboard.press("ArrowLeft")
    wait_until(lambda: page.inner_text("#note-history-label").strip() == "Version 1 of 3", "ArrowLeft stepped to v1")
    page.keyboard.press("ArrowRight")
    wait_until(lambda: page.inner_text("#note-history-label").strip() == "Version 2 of 3", "ArrowRight stepped to v2")
    page.keyboard.press("Escape")
    wait_until(lambda: page.locator("#note-history-bar").is_hidden(), "Escape closed Version history")
    expect(page.get_attribute("#note-versions-open", "aria-expanded") == "false", "trigger collapsed after Escape")
    expect("Crafting Interpreters" in page.inner_text("#note-view"), "current page text shown after Escape")

    # Reopen, scrub to v1, and restore; previous current (v3) must remain preserved as Version 3 of 4.
    page.click("#note-versions-open")
    page.wait_for_selector("#note-history-bar:not([hidden])", timeout=WAIT)
    _scrub_to(page, 0)
    wait_until(lambda: page.inner_text("#note-history-label").strip() == "Version 1 of 3", "ready to restore v1")
    page.click("#note-history-restore")
    wait_until(lambda: page.locator("#note-history-bar").is_hidden(), "Version history closed after restore")
    wait_until(
        lambda: "4 versions" in page.inner_text("#note-versions-count"), "restored version appended as 4th version"
    )
    expect("Designing Data-Intensive Applications" in page.inner_text("#note-view"), "v1 text restored to page")
    expect("Crafting Interpreters" not in page.inner_text("#note-view"), "v3 text replaced as current")

    # Confirm previous current (v3) is still preserved in history as Version 3 of 4.
    page.click("#note-versions-open")
    page.wait_for_selector("#note-history-bar:not([hidden])", timeout=WAIT)
    wait_until(lambda: page.inner_text("#note-history-label").strip() == "Version 3 of 4", "opens on preserved v3")
    wait_until(
        lambda: "Crafting Interpreters" in page.inner_text("#note-view"), "preserved previous current text intact"
    )
    page.click("#note-history-done")
    wait_until(lambda: page.locator("#note-history-bar").is_hidden(), "Done closed Version history")


def test_notes_version_history(env) -> None:
    """Edit multiple versions, scrub timeline, toggle diff, use keyboard shortcuts, and restore without loss."""
    page = env.open()
    errs = _attach_error_guard(page)
    _open_reading_list(env, page)
    _save_revision(page, V2_TEXT, "2 versions")
    _save_revision(page, V3_TEXT, "3 versions")

    page.click("#note-versions-open")
    page.wait_for_selector("#note-history-bar:not([hidden])", timeout=WAIT)
    expect(page.get_attribute("#note-versions-open", "aria-expanded") == "true", "trigger expanded")
    _verify_scrubber_and_diff(page, env)
    _verify_keyboard_and_restore(page)
    # Existing global Changes / Journal dialog remains accessible from the tree footer.
    if env.phone and page.locator("#note-back").is_visible():
        page.click("#note-back")
    page.click("#note-history")
    page.wait_for_selector("#note-history-dialog[open]", timeout=WAIT)
    page.click("#note-history-close")
    expect(not errs, f"console/page errors: {errs}")


HISTORY = [test_notes_version_history]
