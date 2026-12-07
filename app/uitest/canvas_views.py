# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for the chat Canvas: seeded blocks, add, edit, move, history, delete, and restore."""

from __future__ import annotations

from harness import expect, wait_until


def _wait_text(page, selector: str, text: str) -> None:
    wait_until(lambda: text in page.inner_text(selector), f"{text!r} in {selector}")


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def test_canvas_blocks(env) -> None:
    """Canvas displays seeded blocks and supports adding, editing, viewing history, deleting, and restoring blocks."""
    page = env.open()
    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=15000)

    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=15000)
        root = "#canvas-sheet"
        add_btn = "#cv-add-sheet"
        del_btn = "#cv-deleted-sheet"
    else:
        page.click("#canvas-toggle")
        page.wait_for_selector("#canvas-pane .blk", timeout=15000)
        root = "#canvas-pane"
        add_btn = "#cv-add"
        del_btn = "#cv-deleted"

    expect("Borrow checker summary" in page.inner_text(root), "seeded key points block appears")
    expect("Lifetime rules" in page.inner_text(root), "seeded table block appears")
    expect("2 blocks" in page.inner_text(root), "canvas shows block count")
    _no_hscroll(page, "canvas-seeded")

    # Add a new text block
    page.click(add_btn)
    page.wait_for_selector("#blk-dialog[open]", timeout=15000)
    page.fill("#blk-title", "Follow-up notes")
    page.fill("#blk-body", "Check `Pin` and self-referential structs.")
    page.click('#blk-form button[type="submit"]')
    _wait_text(page, root, "Follow-up notes")
    expect("3 blocks" in page.inner_text(root), "block count increments to 3")

    # Edit the newly added block and verify History records versions
    card = page.locator(f"{root} .blk", has_text="Follow-up notes")
    card.locator("button >> text=Edit").click()
    page.wait_for_selector("#blk-dialog[open]", timeout=15000)
    page.fill("#blk-body", "Updated note about `Pin` and `Unpin`.")
    page.click('#blk-form button[type="submit"]')
    _wait_text(page, root, "Updated note about")

    card.locator("button >> text=History").click()
    page.wait_for_selector("#blk-history[open]", timeout=15000)
    expect("current" in page.inner_text("#blk-history-list"), "history shows current version")
    page.click("#blk-history-close")

    # Delete and restore the block via Deleted blocks
    card.locator("button >> text=Delete").click()
    wait_until(lambda: "Follow-up notes" not in page.inner_text(f"{root} .cvblocks"), "deleted block leaves list")
    page.click(del_btn)
    page.wait_for_selector("#blk-history[open]", timeout=15000)
    page.click("#blk-history-list button >> text=Restore")
    _wait_text(page, f"{root} .cvblocks", "Follow-up notes")
    _no_hscroll(page, "canvas-after-restore")


CANVAS = [test_canvas_blocks]
