# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for the AI-native Documents workspace: folders, Page-1 preview, Document Viewer, extracted text,
move + Undo, attention, Reorganize, and per-document chat."""

from __future__ import annotations

from contrast import assert_wcag_contrast
from harness import expect, settle, wait_until

WAIT = 15000


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def _wait_text(page, selector: str, part: str) -> None:
    wait_until(lambda: part in page.inner_text(selector), f"{selector} shows {part!r}")


def _phone_back(env, page) -> None:
    if env.phone and page.locator("#doc-back").is_visible():
        page.click("#doc-back")


def _check_manual_preview_and_reader(env, page) -> None:
    page.locator('#doc-folder-tree [data-folder-path="Manuals/Workshop"]').click()
    wait_until(lambda: page.inner_text("#doc-list-title") == "Manuals / Workshop", "folder breadcrumb title shown")
    page.locator("#doc-rows .doc-row", has_text="Helios-9 Compressor Manual").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    _wait_text(page, "#doc-detail-title", "Helios-9 Compressor Manual")
    expect(page.locator("#doc-preview-paper").is_visible(), "text manual shows formatted paper preview card")
    expect(not page.locator("#doc-extracted-wrap").is_visible(), "raw extracted text is hidden by default")
    expect(page.locator("#doc-summary-wrap").is_visible(), "manual shows Summary section")
    expect("Amount" not in page.inner_text("#doc-meta-strip"), "manual omits empty Amount from metadata strip")
    page.click("#doc-open-viewer")
    page.wait_for_selector("#doc-viewer-modal:not([hidden])", timeout=WAIT)
    expect(page.locator("#doc-vw-reader").is_visible(), "non-PDF opens formatted document reader")
    expect("Helios-9 Compressor Manual" in page.inner_text("#doc-vw-reader"), "formatted reader renders heading")
    page.keyboard.press("Escape")
    wait_until(lambda: not page.locator("#doc-viewer-modal").is_visible(), "Escape closes formatted viewer")
    _no_hscroll(page, "documents-detail-manual")
    _phone_back(env, page)


def _wait_img_loaded(page, elem_id: str, what: str, suffix: str = "") -> None:
    wait_until(
        lambda: page.evaluate(
            """([id, sfx]) => {
              const i = document.getElementById(id);
              if (!i || !i.complete || i.naturalWidth <= 0) return false;
              return !sfx || i.src.endsWith(sfx);
            }""",
            [elem_id, suffix],
        ),
        what,
    )


def _check_pdf_preview_viewer_and_ocr(env, page) -> None:
    expect(not page.locator("#doc-extracted-wrap").is_visible(), "raw OCR text stays hidden by default on PDF")
    _wait_text(page, "#doc-preview-meta", "Page 1 of 2 · PDF")
    _wait_img_loaded(page, "doc-preview-img", "Page-1 visual preview PNG loaded")
    assert_wcag_contrast(page, f"documents-detail-light-{env.tag}")

    page.click("#doc-preview-card")
    page.wait_for_selector("#doc-viewer-modal:not([hidden])", timeout=WAIT)
    _wait_text(page, "#doc-vw-page-label", "Page 1 of 2")
    _wait_img_loaded(page, "doc-vw-img", "PDF Viewer Page 1 image loaded")
    assert_wcag_contrast(page, f"documents-viewer-light-{env.tag}")
    page.emulate_media(color_scheme="dark")
    settle()
    assert_wcag_contrast(page, f"documents-viewer-dark-{env.tag}")
    page.emulate_media(color_scheme="light")
    settle()

    page.click("#doc-vw-next")
    _wait_text(page, "#doc-vw-page-label", "Page 2 of 2")
    _wait_img_loaded(page, "doc-vw-img", "PDF Viewer Page 2 image loaded", "/page/2")
    page.keyboard.press("ArrowLeft")
    _wait_text(page, "#doc-vw-page-label", "Page 1 of 2")
    page.click("#doc-vw-zoom-in")
    _wait_text(page, "#doc-vw-zoom-label", "125%")
    page.click("#doc-vw-zoom-fit")
    _wait_text(page, "#doc-vw-zoom-label", "100%")

    with page.expect_download(timeout=WAIT) as dl_info:
        page.click("#doc-vw-download")
    expect(dl_info.value.suggested_filename == "electricity-bill-march.pdf", "Download serves original PDF filename")

    page.click("#doc-vw-close")
    wait_until(lambda: not page.locator("#doc-viewer-modal").is_visible(), "Close button closes PDF viewer")

    page.click("#doc-more-btn")
    page.wait_for_selector("#doc-more-menu:not([hidden])", timeout=WAIT)
    page.click("#doc-act-text")
    page.wait_for_selector("#doc-extracted-wrap:not([hidden])", timeout=WAIT)
    expect("148.50 EUR" in page.inner_text("#doc-pages"), "extracted page text appears when requested from menu")
    page.click("#doc-extracted-close")
    wait_until(lambda: not page.locator("#doc-extracted-wrap").is_visible(), "extracted text hides cleanly")


def _check_attention_reorg_and_chat(env, page) -> None:
    page.click('[data-doc-view="attention"]')
    wait_until(lambda: page.inner_text("#doc-list-title") == "Needs attention", "switched to Needs attention")
    page.locator("#doc-rows .doc-row", has_text="AWS Europe Invoice March 2026").first.click()
    page.wait_for_selector("#doc-attention-box:not([hidden])", timeout=WAIT)
    page.click("#doc-dup-keep-existing")
    wait_until(lambda: page.inner_text("#doc-count-attention") == "1", "resolving duplicate decrements attention count")
    _phone_back(env, page)

    page.click("#doc-reorg-btn")
    page.wait_for_selector("#doc-reorg-workspace:not([hidden])", timeout=WAIT)
    wait_until(lambda: "Cloud" in page.inner_text("#doc-reorg-tree"), "proposed folder tree rendered")
    _no_hscroll(page, "documents-reorganize")
    page.click("#doc-reorg-apply")
    page.wait_for_selector("#doc-list-main:not([hidden])", timeout=WAIT)
    wait_until(lambda: page.locator("#doc-toast").is_visible(), "reorg apply shows toast")

    page.locator("#doc-rows .doc-row", has_text="Electricity Invoice March 2025").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    page.fill("#doc-chat-input", "What is the due date?")
    page.click("#doc-chat-send")
    page.wait_for_selector("#doc-chat-thread .doc-chat-continue", timeout=WAIT)
    page.click("#doc-chat-thread .doc-chat-continue")
    wait_until(lambda: page.get_attribute("#app", "data-section") == "chats", "Continue in Chat opens Chat view")


def test_documents(env) -> None:
    """Documents workspace: folders, Page-1 preview, Document Viewer, extracted text, move, attention, Reorganize."""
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

    _check_manual_preview_and_reader(env, page)

    page.click('[data-doc-view="all"]')
    wait_until(lambda: page.inner_text("#doc-list-title") == "All documents", "returned to All documents")
    page.locator("#doc-rows .doc-row", has_text="Electricity Invoice March 2025").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    _wait_text(page, "#doc-detail-title", "Electricity Invoice March 2025")
    _check_pdf_preview_viewer_and_ocr(env, page)

    page.locator("#doc-meta-strip .doc-meta-v").first.click()
    page.wait_for_selector("#doc-form:not([hidden])", timeout=WAIT)
    page.fill("#doc-f-sender", "Stadtwerke")
    page.click("#doc-detail-save")
    page.wait_for_selector("#doc-meta-strip:not([hidden])", timeout=WAIT)
    _wait_text(page, "#doc-meta-strip", "Stadtwerke")

    page.click("#doc-folder-crumb")
    page.wait_for_selector("#doc-folder-popover:not([hidden])", timeout=WAIT)
    page.locator("#doc-folder-popover .doc-pop-item", has_text="Finance / Tax").click()
    _wait_text(page, "#doc-folder-label", "Finance / Tax")
    wait_until(lambda: page.locator("#doc-toast").is_visible(), "move shows calm bottom toast")
    expect(page.locator("#doc-toast-undo").is_visible(), "move toast offers Undo")
    _phone_back(env, page)

    _check_attention_reorg_and_chat(env, page)


DOCUMENTS = [test_documents]
