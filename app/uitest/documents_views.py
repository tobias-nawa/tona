# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for the AI-native Documents workspace: folders, auto-sort, move, attention, reorganize, and chat."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def _wait_text(page, selector: str, part: str) -> None:
    wait_until(lambda: part in page.inner_text(selector), f"{selector} shows {part!r}")


def _phone_back(env, page) -> None:
    if env.phone and page.locator("#doc-back").is_visible():
        page.click("#doc-back")


def test_documents(env) -> None:
    """All documents default, folder tree, read-first detail, move + Undo, attention, Reorganize, and doc chat."""
    page = env.open()
    env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    expect(page.inner_text("#doc-list-title") == "All documents", "All documents is the default active view")
    all_text = page.inner_text("#doc-rows")
    expect("Electricity Invoice March 2025" in all_text, f"seeded invoice in All documents: {all_text!r}")
    expect("Helios-9 Compressor Manual" in all_text, "seeded manual in All documents")
    expect(page.inner_text("#doc-count-all") == "6", f"all count is 6: {page.inner_text('#doc-count-all')!r}")
    expect(page.locator("#doc-nav-attention").is_visible(), "Needs attention is visible when exceptions exist")
    expect(page.inner_text("#doc-count-attention") == "2", "attention counts duplicate + failed scan")
    expect(
        page.locator('#doc-folder-tree [data-folder-path="Cloud/AWS"]').count() == 1,
        "nested Cloud/AWS folder shown",
    )
    _no_hscroll(page, "documents-all")

    # Filter by folder (Manuals/Workshop) and verify read-first Summary with omitted empty Amount/Deadline.
    page.locator('#doc-folder-tree [data-folder-path="Manuals/Workshop"]').click()
    wait_until(lambda: page.inner_text("#doc-list-title") == "Manuals / Workshop", "folder breadcrumb title shown")
    page.locator("#doc-rows .doc-row", has_text="Helios-9 Compressor Manual").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    _wait_text(page, "#doc-detail-title", "Helios-9 Compressor Manual")
    expect(page.locator("#doc-summary-wrap").is_visible(), "manual shows Summary section")
    expect("Amount" not in page.inner_text("#doc-meta-strip"), "manual omits empty Amount from metadata strip")
    _no_hscroll(page, "documents-detail-manual")
    _phone_back(env, page)

    # Return to All documents, open Electricity Invoice, test click-to-edit metadata and folder move popover.
    page.click('[data-doc-view="all"]')
    wait_until(lambda: page.inner_text("#doc-list-title") == "All documents", "returned to All documents")
    page.locator("#doc-rows .doc-row", has_text="Electricity Invoice March 2025").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    _wait_text(page, "#doc-detail-title", "Electricity Invoice March 2025")
    expect("148.50 EUR" in page.inner_text("#doc-pages"), "extracted page text is shown")
    page.locator("#doc-meta-strip .doc-meta-v").first.click()
    page.wait_for_selector("#doc-form:not([hidden])", timeout=WAIT)
    page.fill("#doc-f-sender", "Stadtwerke")
    page.click("#doc-detail-save")
    page.wait_for_selector("#doc-meta-strip:not([hidden])", timeout=WAIT)
    _wait_text(page, "#doc-meta-strip", "Stadtwerke")

    # Move document via clickable folder breadcrumb popover and confirm toast with Undo.
    page.click("#doc-folder-crumb")
    page.wait_for_selector("#doc-folder-popover:not([hidden])", timeout=WAIT)
    page.locator("#doc-folder-popover .doc-pop-item", has_text="Finance / Tax").click()
    _wait_text(page, "#doc-folder-label", "Finance / Tax")
    wait_until(lambda: page.locator("#doc-toast").is_visible(), "move shows calm bottom toast")
    expect(page.locator("#doc-toast-undo").is_visible(), "move toast offers Undo")
    _phone_back(env, page)

    # Needs attention view: resolve duplicate copy and verify attention count decrements.
    page.click('[data-doc-view="attention"]')
    wait_until(lambda: page.inner_text("#doc-list-title") == "Needs attention", "switched to Needs attention")
    page.locator("#doc-rows .doc-row", has_text="AWS Europe Invoice March 2026").first.click()
    page.wait_for_selector("#doc-attention-box:not([hidden])", timeout=WAIT)
    page.click("#doc-dup-keep-existing")
    wait_until(lambda: page.inner_text("#doc-count-attention") == "1", "resolving duplicate decrements attention count")
    _phone_back(env, page)

    # Inline full-pane Reorganize workspace (no modal stacking).
    page.click("#doc-reorg-btn")
    page.wait_for_selector("#doc-reorg-workspace:not([hidden])", timeout=WAIT)
    wait_until(lambda: "Cloud" in page.inner_text("#doc-reorg-tree"), "proposed folder tree rendered")
    _no_hscroll(page, "documents-reorganize")
    page.click("#doc-reorg-apply")
    page.wait_for_selector("#doc-list-main:not([hidden])", timeout=WAIT)
    wait_until(lambda: page.locator("#doc-toast").is_visible(), "reorg apply shows toast")

    # Per-document sticky chat dock: ask a question and continue in Chat view.
    page.locator("#doc-rows .doc-row", has_text="Electricity Invoice March 2025").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    page.fill("#doc-chat-input", "What is the due date?")
    page.click("#doc-chat-send")
    page.wait_for_selector("#doc-chat-thread .doc-chat-continue", timeout=WAIT)
    page.click("#doc-chat-thread .doc-chat-continue")
    wait_until(lambda: page.get_attribute("#app", "data-section") == "chats", "Continue in Chat opens Chat view")


DOCUMENTS = [test_documents]
