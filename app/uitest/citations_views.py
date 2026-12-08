# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for Issue #639: clickable document & note citation chips and inline deep-links in chat."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000


def _open_chat_by_title(env, page, title: str) -> None:
    if env.phone:
        if page.locator("#doc-back").is_visible():
            page.click("#doc-back")
        if page.locator("#note-back").is_visible():
            page.click("#note-back")
        if page.locator("#back").is_visible():
            page.click("#back")
        page.click("#tab-chats")
    page.wait_for_selector(f"#chat-list .item >> text={title}", timeout=WAIT)
    page.click(f"#chat-list .item >> text={title}")
    page.wait_for_selector("#messages li.msg.assistant", timeout=WAIT)


def _check_no_overflow(page, label: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{label}: page scrolls sideways by {wide}px")


def _assert_doc_page_open(page, title: str, page_num: int, snippet: str) -> None:
    wait_until(lambda: page.get_attribute("#app", "data-section") == "documents", "switched to Documents tab")
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    wait_until(lambda: title in page.inner_text("#doc-detail-title"), f"opened document {title!r}")
    cited_sel = f'#doc-pages .doc-page.is-cited[data-page="{page_num}"]'
    page.wait_for_selector(cited_sel, timeout=WAIT)
    expect(snippet in page.inner_text(cited_sel), f"page {page_num} text mismatch")


def _assert_note_open(page, heading: str, snippet: str) -> None:
    wait_until(lambda: page.get_attribute("#app", "data-section") == "notes", "switched to Notes tab")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    wait_until(lambda: page.inner_text("#note-title").strip() == heading, f"opened note {heading!r}")
    expect(snippet in page.inner_text("#note-main"), f"note content missing {snippet!r}")


def _attach_error_guard(page) -> list[str]:
    errs: list[str] = []
    page.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
    page.on("console", lambda m: errs.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
    return errs


def test_citations_stream_persist_and_safety(env) -> None:
    """Live query_documents emits citations immediately, persists across reload, and ignores unsafe links."""
    page = env.open()
    errs = _attach_error_guard(page)
    page.fill("#input", "Please cite my invoices")
    page.click("#send")
    wait_until(lambda: page.locator("li.msg.assistant[aria-busy='true']").count() == 0, "stream completed")
    page.wait_for_selector("li.msg.assistant .chat-citations .cite-chip.cite-doc", timeout=WAIT)

    doc_chips = page.locator("li.msg.assistant .chat-citations .cite-chip.cite-doc")
    expect(doc_chips.count() >= 1, "deterministic document citation chip rendered right after stream")
    expect(page.locator("li.msg.assistant .md .doc-link-chip").count() == 1, "inline document link chip rendered")
    expect(page.locator("li.msg.assistant .md .note-link-chip").count() == 2, "inline note link chips rendered")
    _check_no_overflow(page, f"citations-stream-{env.tag}")

    # Reload and reopen chat to confirm persisted citations survive reload.
    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    _open_chat_by_title(env, page, "Please cite my invoices")
    page.wait_for_selector("li.msg.assistant .chat-citations .cite-chip.cite-doc", timeout=WAIT)
    expect(page.locator("li.msg.assistant .chat-citations .cite-chip.cite-doc").count() >= 1, "citations persisted")

    # Unsafe links must remain inert text with zero clickable link chips or javascript: hrefs.
    page.fill("#input", "Please test unsafe citation links")
    page.click("#send")
    wait_until(lambda: "Checking unsafe links:" in page.inner_text("#messages"), "unsafe reply rendered")
    wait_until(lambda: page.locator("li.msg.assistant[aria-busy='true']").count() == 0, "unsafe turn ended")
    last_msg = page.locator("li.msg.assistant").last
    expect(last_msg.locator(".doc-link-chip").count() == 0, "unsafe doc traversal must not render button")
    expect(last_msg.locator(".note-link-chip").count() == 0, "unsafe note traversal must not render button")
    expect(last_msg.locator('a[href^="javascript:"]').count() == 0, "javascript: href must never render")
    expect(not errs, f"console/page errors: {errs}")


def test_citations_deep_links_and_themes(env) -> None:
    """Clicking document/note citation chips and inline Markdown links deep-links cleanly in Light and Dark."""
    seeded = env.fx.seed_cited_chat()
    page = env.open()
    errs = _attach_error_guard(page)
    _open_chat_by_title(env, page, "Lease renewal and garden notes")
    page.wait_for_selector("li.msg.assistant .chat-citations .cite-chip", timeout=WAIT)

    # Confirm strip order: .md -> .chat-citations -> .msg-acts.
    order_ok = page.evaluate(
        """() => {
          const msg = document.querySelector("li.msg.assistant");
          const kids = [...msg.children];
          const md = kids.findIndex((n) => n.classList.contains("md"));
          const cites = kids.findIndex((n) => n.classList.contains("chat-citations"));
          const acts = kids.findIndex((n) => n.classList.contains("msg-acts"));
          return md >= 0 && cites > md && acts > cites;
        }"""
    )
    expect(order_ok, "citation chip strip must sit below message body and above action row")
    expect(page.locator(".chat-citations .cite-doc").count() == 2, "two document citation chips")
    expect(page.locator(".chat-citations .cite-note").count() == 2, "two note citation chips")

    # Check Light & Dark themes and responsive widths with zero horizontal overflow.
    for theme in ("light", "dark"):
        page.evaluate("(t) => { document.documentElement.dataset.theme = t; }", theme)
        _check_no_overflow(page, f"citations-{theme}-{env.tag}")
    if not env.phone:
        page.set_viewport_size({"width": 900, "height": 720})
        _check_no_overflow(page, "citations-compact-900")
        page.set_viewport_size({"width": 1280, "height": 800})
    page.evaluate("() => { document.documentElement.dataset.theme = 'light'; }")

    # 1. Click document citation chip -> opens exact filed document and highlights Page 2.
    page.locator(f'.chat-citations .cite-doc[data-doc-id="{seeded["lease_doc_id"]}"]').click()
    _assert_doc_page_open(page, "Annual Office Lease 2025", 2, "60 days written notice")

    # 2. Return to chat and click inline Markdown document link (/api/documents/<id>#page=2).
    _open_chat_by_title(env, page, "Lease renewal and garden notes")
    page.locator(f'.md .doc-link-chip[data-doc-id="{seeded["lease_doc_id"]}"]').click()
    _assert_doc_page_open(page, "Annual Office Lease 2025", 2, "60 days written notice")

    # 3. Return to chat and click note citation chip -> opens Notes tab on Home/Garden.
    _open_chat_by_title(env, page, "Lease renewal and garden notes")
    page.locator('.chat-citations .cite-note[data-note-path="Home/Garden"]').click()
    _assert_note_open(page, "Garden", "Plant the zucchini in May")

    # 4. Return to chat and click inline note: scheme Markdown link -> opens Reading list.
    _open_chat_by_title(env, page, "Lease renewal and garden notes")
    page.locator('.md .note-link-chip[data-note-path="Reading list"]').click()
    _assert_note_open(page, "Reading list", "Designing Data-Intensive Applications")

    # 5. Return to chat and click inline /api/notes/page?path=... Markdown link -> opens Garden.
    _open_chat_by_title(env, page, "Lease renewal and garden notes")
    page.locator('.md .note-link-chip[data-note-path="Home/Garden"]').click()
    _assert_note_open(page, "Garden", "Plant the zucchini in May")
    expect(not errs, f"console/page errors: {errs}")


CITATIONS = [
    test_citations_stream_persist_and_safety,
    test_citations_deep_links_and_themes,
]
