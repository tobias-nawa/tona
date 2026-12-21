# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for the AI-native Documents workspace: folders, Page-1 preview, Document Viewer, extracted text,
move + Undo, attention, Reorganize, and per-document chat."""

from __future__ import annotations

from contrast import assert_wcag_contrast
from harness import expect, settle, wait_until
from playwright.sync_api import Error as PlaywrightError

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
    # The chat shows the question and the document's title, not the internal field dump (#1455).
    page.wait_for_selector(".user-bubble", timeout=WAIT)
    bubble = page.locator(".user-bubble").first.inner_text()
    expect("What is the due date?" in bubble, f"the user's question is shown: {bubble!r}")
    expect("Electricity Invoice March 2025" in bubble, f"the document's title is referenced: {bubble!r}")
    for internal in ("(id: ", "Excerpt:", "Question:", "Folder:"):
        expect(internal not in bubble, f"{internal!r} stays out of the visible message: {bubble!r}")
    # The chat stays in the recent list and says which document it is about.
    title = "Document: Electricity Invoice March 2025"
    wait_until(lambda: page.inner_text("#chat-title") == title, "chat title names the document")
    env.to_list(page)
    if page.locator("#tab-chats").is_visible():
        page.click("#tab-chats")
    expect(page.locator("#chat-list .item", has_text=title).count() == 1, "the document chat stays in the recent list")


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


def _assert_light_dark_contrast(page, label: str) -> None:
    assert_wcag_contrast(page, f"{label}-light")
    page.emulate_media(color_scheme="dark")
    settle()
    assert_wcag_contrast(page, f"{label}-dark")
    page.emulate_media(color_scheme="light")
    settle()


def _check_auto_attach_and_split(env, page) -> None:
    v5_text = (
        b"# Helios-9 Compressor Manual\n"
        b"Operating and maintenance handbook for the Helios-9 compressor.\n"
        b"Permitted ambient temperature: -20 C to +55 C. Replace air filter every 700 operating hours.\n"
    )
    page.set_input_files(
        "#doc-file-input",
        {"name": "helios-9-manual-v5.txt", "mimeType": "text/plain", "buffer": v5_text},
    )
    _wait_text(page, "#doc-version-label", "v5")
    page.wait_for_selector("#doc-auto-ver-actions:not([hidden])", timeout=WAIT)
    _assert_light_dark_contrast(page, f"documents-auto-version-{env.tag}")
    page.click("#doc-ver-split")
    _wait_text(page, "#doc-version-label", "v1")
    expect("700 operating hours" in page.inner_text("#doc-preview-paper"), "split standalone doc holds v5 text")


def test_document_versions(env) -> None:
    """Inline version switcher: inspect historical v1, download, restore as v3, upload v4, auto-attach & split."""
    page = env.open()
    env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.locator("#doc-rows .doc-row", has_text="Helios-9 Compressor Manual").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)

    _wait_text(page, "#doc-version-label", "v2")
    expect("500 operating hours" in page.inner_text("#doc-preview-paper"), "latest v2 text rendered in preview")
    page.click("#doc-version-btn")
    page.wait_for_selector("#doc-version-bar:not([hidden])", timeout=WAIT)
    expect(page.locator("#doc-version-list .doc-ver-row").count() == 2, "version list shows v2 and v1")
    _no_hscroll(page, "documents-versions-open")
    _assert_light_dark_contrast(page, f"documents-versions-{env.tag}")

    # Switch to historical v1 and inspect preview, viewer, and download.
    page.locator('#doc-version-list .doc-ver-row[data-version-num="1"]').click()
    page.wait_for_selector("#doc-version-hist-bar:not([hidden])", timeout=WAIT)
    _wait_text(page, "#doc-preview-meta", "v1")
    _wait_text(page, "#doc-preview-paper", "400 operating hours")
    _assert_light_dark_contrast(page, f"documents-versions-hist-{env.tag}")

    page.click("#doc-open-viewer")
    page.wait_for_selector("#doc-viewer-modal:not([hidden])", timeout=WAIT)
    expect("400 operating hours" in page.inner_text("#doc-vw-reader"), "viewer displays historical v1 text")
    page.keyboard.press("Escape")
    wait_until(lambda: not page.locator("#doc-viewer-modal").is_visible(), "Escape closes historical viewer")

    with page.expect_download(timeout=WAIT) as dl_info:
        page.click("#doc-ver-download")
    expect(dl_info.value.suggested_filename == "helios-9-manual.txt", "historical v1 download serves original filename")

    # Restore v1 as latest -> creates v3 while preserving v1 and v2.
    page.click("#doc-ver-restore")
    _wait_text(page, "#doc-version-label", "v3")
    wait_until(lambda: page.locator("#doc-version-list .doc-ver-row").count() == 3, "restore preserves all 3 versions")
    _wait_text(page, "#doc-preview-paper", "400 operating hours")

    # Upload an explicit new version v4 via the version file input.
    v4_text = (
        b"# Helios-9 Compressor Manual\n"
        b"Operating and maintenance handbook for the Helios-9 compressor.\n"
        b"Permitted ambient temperature: -15 C to +50 C. Replace air filter every 600 operating hours.\n"
    )
    page.set_input_files(
        "#doc-version-file-input",
        {"name": "helios-9-manual-v4.txt", "mimeType": "text/plain", "buffer": v4_text},
    )
    _wait_text(page, "#doc-version-label", "v4")
    wait_until(lambda: page.locator("#doc-version-list .doc-ver-row").count() == 4, "explicit upload creates v4")
    _wait_text(page, "#doc-preview-paper", "600 operating hours")

    _check_auto_attach_and_split(env, page)
    _no_hscroll(page, "documents-versions-end")


def _reason_of(page, title: str) -> str:
    row = page.locator("#doc-rows .doc-row", has_text=title)
    return row.locator(".doc-row-reason").inner_text()


def _check_reason_fits(page, title: str, label: str) -> None:
    row = page.locator("#doc-rows .doc-row", has_text=title).first
    boxes: dict = {}

    # The list re-renders after an upload and may replace the row between two calls: scroll and measure again until
    # the row and its reason are both laid out
    def _measured() -> bool:
        try:
            row.scroll_into_view_if_needed(timeout=1000)
            boxes["row"], boxes["reason"] = row.bounding_box(), row.locator(".doc-row-reason").bounding_box()
        except PlaywrightError:
            return False
        return boxes["row"] is not None and boxes["reason"] is not None

    wait_until(_measured, f"{label}: the card and its reason are laid out")
    box, reason = boxes["row"], boxes["reason"]
    expect(reason["x"] + reason["width"] <= box["x"] + box["width"] + 1, f"{label}: the reason stays inside its card")
    expect(reason["height"] < 24, f"{label}: the reason is one line, not {reason['height']}px")
    _no_hscroll(page, label)


def test_document_card_reason(env) -> None:
    """A card that needs attention names its reason; the picker offers only indexable types; a refused file says why."""
    page = env.open()
    env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)

    accept = page.get_attribute("#doc-file-input", "accept").split(",")
    for ext in (".pdf", ".docx", ".txt", ".png"):
        expect(ext in accept, f"the picker offers {ext}")
    for ext in (".eml", ".json", ".zip", ".mp3", ".heic", ".svg", ".py"):
        expect(ext not in accept, f"the picker does not offer {ext}, which cannot be indexed")

    # The seeded unreadable PDF is a failed document: the card shows the same reason as the detail banner.
    failed = _reason_of(page, "corrupt scan")
    expect(failed == "The document reader is not running.", f"the failed card names a plain reason: {failed!r}")
    _check_reason_fits(page, "corrupt scan", f"documents-reason-failed-{env.tag}")
    page.locator("#doc-rows .doc-row", has_text="corrupt scan").click()
    page.wait_for_selector("#doc-attention-box:not([hidden])", timeout=WAIT)
    wait_until(lambda: page.inner_text("#doc-attention-text") == failed, "the detail banner uses the card's wording")
    _phone_back(env, page)

    # A scan while no model for scanned documents is installed.
    page.set_input_files(
        "#doc-file-input",
        {"name": "receipt-photo.png", "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\nnot a real image"},
    )
    wait_until(lambda: page.locator("#doc-rows .doc-row", has_text="receipt photo").count() == 1, "scan is listed")
    _phone_back(env, page)
    page.locator("#doc-rows .doc-row", has_text="receipt photo").click()
    page.wait_for_selector("#doc-attention-box:not([hidden])", timeout=WAIT)
    expect(
        page.inner_text("#doc-attention-text") == "Needs the model for scanned documents. Run tona setup to add it.",
        "banner names the reason",
    )
    expect(page.locator("#doc-retry-actions").is_visible(), "banner offers Try again")
    expect(
        not page.locator("#doc-ocr-status").is_visible(), "the reason and the action are not repeated in a second note"
    )
    _phone_back(env, page)
    wait_until(
        lambda: _reason_of(page, "receipt photo") == "Needs the model for scanned documents. Run tona setup to add it.",
        "scan card names the missing model",
    )
    _check_reason_fits(page, "receipt photo", f"documents-reason-scan-{env.tag}")
    assert_wcag_contrast(page, f"documents-reason-light-{env.tag}")
    page.emulate_media(color_scheme="dark")
    settle()
    assert_wcag_contrast(page, f"documents-reason-dark-{env.tag}")
    page.emulate_media(color_scheme="light")
    settle()

    # An unsupported file that is sent anyway is refused with a plain message and no card.
    before = page.locator("#doc-rows .doc-row").count()
    page.set_input_files(
        "#doc-file-input", {"name": "mail.eml", "mimeType": "message/rfc822", "buffer": b"Subject: hi\n\nbody"}
    )
    wait_until(lambda: "Unsupported file type: .eml" in page.inner_text("#doc-notice"), "refusal names the type")
    expect(page.locator("#doc-rows .doc-row").count() == before, "a refused file adds no card")

    # A document stored by an older version keeps its old reason text; the card still shows the plain sentence.
    def old_reason(route):
        res = route.fetch()
        route.fulfill(
            response=res,
            body=res.text().replace(
                "the document reader is not running", "document reader (tona-parse) is not available"
            ),
        )

    page.route("**/api/documents?*", old_reason)
    page.click('[data-doc-view="deadlines"]')
    page.click('[data-doc-view="all"]')
    wait_until(
        lambda: _reason_of(page, "corrupt scan") == "The document reader is not running.",
        "the old reason reads plainly",
    )


def test_document_search_limit(env) -> None:
    """A file longer than the search index holds says how much of its text search covers; a normal file says nothing."""
    page = env.open()
    env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.locator("#doc-rows .doc-row", has_text="Helios-9 Compressor Manual").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    expect(not page.locator("#doc-search-limit").is_visible(), "a normal document shows no search limit")
    _phone_back(env, page)

    big = b"lorem ipsum dolor sit amet " * 150_000  # 4 MB on one line
    page.set_input_files("#doc-file-input", {"name": "huge-log.txt", "mimeType": "text/plain", "buffer": big})
    wait_until(lambda: page.locator("#doc-rows .doc-row", has_text="huge log").count() == 1, "huge file is listed")
    _phone_back(env, page)
    page.locator("#doc-rows .doc-row", has_text="huge log").click()
    page.wait_for_selector("#doc-search-limit:not([hidden])", timeout=WAIT)
    text = page.inner_text("#doc-search-limit")
    expect(
        text.startswith("Search covers the first ") and text.endswith(" MB of this file's text."),
        f"the limit is named with a figure: {text!r}",
    )
    _no_hscroll(page, f"documents-search-limit-{env.tag}")
    assert_wcag_contrast(page, f"documents-search-limit-{env.tag}")


DOCUMENTS = [test_documents, test_document_versions, test_document_card_reason, test_document_search_limit]
