# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for #1310: leaving a note with unsaved changes asks first, and reload or close warns."""

from __future__ import annotations

from pathlib import Path

from harness import expect, wait_until

WAIT = 15000
DRAFT = "Draft that must survive"


def _open_dirty_note(env) -> object:
    page = env.open()
    if env.phone:
        env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    page.locator("#note-tree >> text=Reading list").click()
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    page.click("#note-edit")
    page.wait_for_selector("#note-editor:not([hidden])", timeout=WAIT)
    page.fill("#note-editor", DRAFT)
    return page


def _leave(page, env) -> str:
    """Leave the notes section the way the viewport does (sidebar tab or phone menu button); returns the section."""
    page.click("#back" if env.phone else "#tab-todos")
    return "chats" if env.phone else "todos"


def _section(page) -> str:
    return page.evaluate("() => document.getElementById('app').dataset.section")


def test_audit1310_sidebar_asks_and_cancel_stays(env) -> None:
    """A dirty note plus a section click shows the dialog; Cancel keeps the note and its text."""
    page = _open_dirty_note(env)
    _leave(page, env)
    page.wait_for_selector("#note-dirty-dialog[open]", timeout=WAIT)
    name = "phone" if env.phone else "desktop"
    Path("work/shots").mkdir(parents=True, exist_ok=True)
    page.screenshot(path=f"work/shots/note-dirty-leave-{name}.png")
    page.click("#note-dirty-cancel")
    wait_until(lambda: not page.locator("#note-dirty-dialog[open]").count(), "dialog closed")
    expect(_section(page) == "notes", f"cancel must stay in notes, got {_section(page)}")
    expect(page.input_value("#note-editor") == DRAFT, "cancel keeps the draft in the editor")


def test_audit1310_sidebar_discard_leaves(env) -> None:
    """Discard leaves for the other section and drops the draft."""
    page = _open_dirty_note(env)
    target = _leave(page, env)
    page.wait_for_selector("#note-dirty-dialog[open]", timeout=WAIT)
    page.click("#note-dirty-discard")
    wait_until(lambda: _section(page) == target, f"section switched to {target}")
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    expect(DRAFT not in page.inner_text("#note-body"), "discarded draft must not reappear")


def test_audit1310_sidebar_save_keeps_text(env) -> None:
    """Save stores the draft, leaves, and the text is there after coming back."""
    page = _open_dirty_note(env)
    target = _leave(page, env)
    page.wait_for_selector("#note-dirty-dialog[open]", timeout=WAIT)
    page.click("#note-dirty-save")
    wait_until(lambda: _section(page) == target, f"section switched to {target}")
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    page.locator("#note-tree >> text=Reading list").click()
    wait_until(lambda: DRAFT in page.inner_text("#note-body"), "saved draft shown after returning")


def test_audit1310_beforeunload_only_while_dirty(env) -> None:
    """The browser leave warning is requested for a dirty note and not for a clean one."""
    page = _open_dirty_note(env)
    probe = (
        "() => { const e = new Event('beforeunload', { cancelable: true });"
        " window.dispatchEvent(e); return e.defaultPrevented; }"
    )
    expect(page.evaluate(probe) is True, "dirty note must request the leave warning")
    page.click("#note-save")
    wait_until(lambda: page.evaluate("() => document.getElementById('note-save').disabled"), "note saved")
    expect(page.evaluate(probe) is False, "clean note must not request the leave warning")


AUDIT_1310 = [
    test_audit1310_sidebar_asks_and_cancel_stays,
    test_audit1310_sidebar_discard_leaves,
    test_audit1310_sidebar_save_keeps_text,
    test_audit1310_beforeunload_only_while_dirty,
]
