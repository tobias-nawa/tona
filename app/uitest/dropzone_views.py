# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for unified dropzone overlays, direct PDF/archive drop in Chat, and Note source chips (#612)."""

from __future__ import annotations

import re

from harness import expect, wait_until

WAIT = 15000

DISPATCH_FILE_EVENT_JS = """
({ sel, eventName, fileName, mimeType, content }) => {
  const el = document.querySelector(sel);
  if (!el) throw new Error('Missing element: ' + sel);
  const dt = new DataTransfer();
  dt.items.add(new File([content], fileName, { type: mimeType }));
  const ev = new DragEvent(eventName, { bubbles: true, cancelable: true, dataTransfer: dt });
  el.dispatchEvent(ev);
}
"""


def _check_no_hscroll(page, label: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{label}: horizontal scroll {wide}px")


def _open_tab(env, page, tab_id: str) -> None:
    if env.phone:
        env.to_list(page)
    page.click(tab_id)


def _overlay_visible(page, target_sel: str) -> bool:
    return bool(
        page.evaluate(
            """(sel) => {
                const target = document.querySelector(sel);
                const ov = target && target.querySelector(':scope > .drop-overlay');
                if (!target || !ov) return false;
                const cs = getComputedStyle(ov);
                return (
                    target.classList.contains('is-dropping')
                    && cs.visibility === 'visible'
                    && parseFloat(cs.opacity) > 0.5
                );
            }""",
            target_sel,
        )
    )


def _dispatch_drag(page, sel: str, event_name: str, name: str, mime: str, content: str) -> None:
    page.evaluate(
        DISPATCH_FILE_EVENT_JS,
        {"sel": sel, "eventName": event_name, "fileName": name, "mimeType": mime, "content": content},
    )


def test_dropzone_overlay_and_chat_pdf(env) -> None:
    """Chat dropzone shows flicker-free on dragenter, accepts PDFs & archives directly, and sends cleanly."""
    console_errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: console_errors.append(str(err)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    pdf_bytes = "%PDF-1.4\nQuarterly revenue reached 124,500 EUR."
    # Nested dragenter/dragleave verifies dragDepth ref-counting prevents flicker.
    _dispatch_drag(page, ".chat", "dragenter", "quarterly-report.pdf", "application/pdf", pdf_bytes)
    wait_until(lambda: _overlay_visible(page, ".chat"), "Chat dropzone overlay appears on dragenter")
    title = page.locator(".chat > .drop-overlay .drop-title").text_content() or ""
    expect("Drop files to attach to this chat" in title, f"chat overlay title: {title!r}")
    _dispatch_drag(page, "#messages", "dragenter", "quarterly-report.pdf", "application/pdf", pdf_bytes)
    _dispatch_drag(page, "#messages", "dragleave", "quarterly-report.pdf", "application/pdf", pdf_bytes)
    expect(_overlay_visible(page, ".chat"), "nested child dragleave must not flicker overlay off")
    _check_no_hscroll(page, "chat-drop-overlay")

    # Dropping a PDF attaches it directly via Sources with zero rejection error; lock it to "This chat only".
    _dispatch_drag(page, ".chat", "drop", "quarterly-report.pdf", "application/pdf", pdf_bytes)
    wait_until(lambda: not _overlay_visible(page, ".chat"), "Chat dropzone overlay hides after drop")
    wait_until(lambda: "quarterly-report.pdf" in page.inner_text("#attach-chips"), "PDF attachment chip renders")
    expect(page.locator("#notice").is_hidden(), "no error notice when dropping PDF in chat")
    page.locator("#attach-chips .attach-scope").first.click()
    wait_until(lambda: page.locator("#attach-chips .attach-chip.is-local").count() == 1, "PDF chip locked local")

    # Dropping a ZIP archive also attaches cleanly without error.
    _dispatch_drag(page, ".chat", "drop", "records.zip", "application/zip", "PK\x03\x04archive")
    wait_until(lambda: "records.zip" in page.inner_text("#attach-chips"), "archive attachment chip renders")
    expect(page.locator("#notice").is_hidden(), "no error notice when dropping archive in chat")

    # Send message with attached locked PDF + archive.
    page.fill("#input", "Summarize the quarterly report.")
    page.click("#send")
    wait_until(
        lambda: page.locator("li.msg.user .attach-chip.sent.attach-link").count() >= 2,
        "sent attachment chips render",
    )
    wait_until(
        lambda: page.locator("li.msg.user .attach-chip.sent.is-local").count() == 1,
        "sent locked PDF chip preserves local scope",
    )
    wait_until(lambda: page.locator("li.msg.assistant[aria-busy='true']").count() == 0, "assistant reply finished")
    with page.expect_download(timeout=WAIT) as dl_info:
        page.locator("li.msg.user .attach-chip.sent .attach-dl-btn").first.click()
    expect(dl_info.value.suggested_filename == "quarterly-report.pdf", "sent PDF chip downloads original")
    _check_no_hscroll(page, "chat-pdf-sent")
    expect(not console_errors, f"console/page errors: {console_errors}")


def test_note_drop_and_source_attachment_chip(env) -> None:
    """Dropping a PDF onto a Note links a downloadable chip; Documents and Sources overlays appear and hide."""
    console_errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: console_errors.append(str(err)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    _open_tab(env, page, "#tab-notes")
    page.wait_for_selector("#note-tree .pgname", timeout=WAIT)
    page.locator("#note-tree .pgname").first.click()
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)

    pdf_bytes = "%PDF-1.4\nAcme Invoice #104 total 482.50 EUR"
    _dispatch_drag(page, "#note-main", "dragenter", "acme-invoice-q1.pdf", "application/pdf", pdf_bytes)
    wait_until(lambda: _overlay_visible(page, "#note-main"), "Notes dropzone overlay appears on dragenter")
    title = page.locator("#note-main > .drop-overlay .drop-title").text_content() or ""
    expect("Drop files to attach to this note" in title, f"notes overlay title: {title!r}")
    _check_no_hscroll(page, "notes-drop-overlay")

    _dispatch_drag(page, "#note-main", "drop", "acme-invoice-q1.pdf", "application/pdf", pdf_bytes)
    wait_until(lambda: not _overlay_visible(page, "#note-main"), "Notes dropzone hides after drop")
    chip = page.locator("#note-view button.source-chip").first
    chip.wait_for(state="visible", timeout=WAIT)
    expect("acme-invoice-q1.pdf" in (chip.text_content() or ""), "attached source chip shows filename")
    _check_no_hscroll(page, "notes-with-chip")

    # Clicking the attachment chip downloads the original file with X-Tona-App authentication.
    with page.expect_download(timeout=WAIT) as dl_info:
        chip.click()
    dl = dl_info.value
    expect(dl.suggested_filename == "acme-invoice-q1.pdf", f"downloaded filename: {dl.suggested_filename!r}")

    # Verify raw Markdown remains plain portable Markdown.
    page.click("#note-edit")
    raw_md = page.input_value("#note-editor")
    expect(
        bool(re.search(r"- \[acme-invoice-q1\.pdf\]\(/api/sources/[0-9a-f]{32}/original\)", raw_md)),
        f"portable markdown link missing in editor: {raw_md!r}",
    )
    page.click("#note-done")

    # Verify Documents & Sources unified dropzone overlays appear and disappear cleanly.
    if not env.phone:
        _open_tab(env, page, "#tab-documents")
        page.wait_for_selector("#doc-list-main", state="visible", timeout=WAIT)
        _dispatch_drag(page, "#doc-list-main", "dragenter", "bill.pdf", "application/pdf", pdf_bytes)
        wait_until(lambda: _overlay_visible(page, "#doc-list-main"), "Documents dropzone overlay appears")
        _dispatch_drag(page, "#doc-list-main", "dragleave", "bill.pdf", "application/pdf", pdf_bytes)
        wait_until(lambda: not _overlay_visible(page, "#doc-list-main"), "Documents dropzone overlay hides")

        _open_tab(env, page, "#tab-sources")
        page.wait_for_selector("#src-main", state="visible", timeout=WAIT)
        _dispatch_drag(page, "#src-main", "dragenter", "spec.pdf", "application/pdf", pdf_bytes)
        wait_until(lambda: _overlay_visible(page, "#src-main"), "Sources dropzone overlay appears")
        _dispatch_drag(page, "#src-main", "dragleave", "spec.pdf", "application/pdf", pdf_bytes)
        wait_until(lambda: not _overlay_visible(page, "#src-main"), "Sources dropzone overlay hides")

    expect(not console_errors, f"console/page errors: {console_errors}")


DROPZONE = [
    test_dropzone_overlay_and_chat_pdf,
    test_note_drop_and_source_attachment_chip,
]
