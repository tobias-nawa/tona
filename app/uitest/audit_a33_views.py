# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright regressions of audit attempt 33 for the WebUI: the scheduled edit dialog keeps its edits and blocks an
unparsable schedule, a multi-file document upload goes on after a failed file, and the canvas edit dialog retries a
409 with the refreshed rev."""

from __future__ import annotations

import json
import re

from harness import expect, wait_until

WAIT = 15000


def _open_scheduled(env, page) -> None:
    if env.phone:
        env.to_list(page)
        if page.locator("#tab-chats").is_visible():
            page.click("#tab-chats")
        page.click("#scheduled-open-phone")
    else:
        page.click("#scheduled-open")
    page.wait_for_selector("#scheduled-main", state="visible", timeout=WAIT)
    page.wait_for_selector("#sched-list li", timeout=WAIT)


def test_a33_scheduled_edit_keeps_dialog_on_error_and_blocks_bad_when(env) -> None:
    """A failed save leaves the dialog open with the typed title and the error; a bad schedule disables Save."""
    page = env.open()
    _open_scheduled(env, page)
    page.locator("#sched-list li button", has_text="Edit").first.click()
    page.wait_for_selector("#sched-edit-dialog[open]", timeout=WAIT)
    expect(not page.is_disabled("#sched-edit-save"), "Save is enabled while the schedule field is blank")
    page.fill("#sched-edit-when", "zzz qqq blah never")
    wait_until(lambda: page.is_disabled("#sched-edit-save"), "Save disabled for an unparsable schedule")
    page.fill("#sched-edit-when", "")
    wait_until(lambda: not page.is_disabled("#sched-edit-save"), "Save enabled again when the field is cleared")

    page.route(
        "**/api/scheduled/*",
        lambda route: (
            route.fulfill(status=500, content_type="application/json", body='{"error":"x","message":"disk full a33"}')
            if route.request.method == "PATCH"
            else route.continue_()
        ),
    )
    page.fill("#sched-edit-name", "Edited title a33")
    page.click("#sched-edit-save")
    page.wait_for_selector("#sched-edit-error:not([hidden])", timeout=WAIT)
    expect("disk full a33" in page.inner_text("#sched-edit-error"), "the error shows inside the dialog")
    expect(page.is_visible("#sched-edit-dialog"), "the dialog stays open after a failed save")
    expect(page.input_value("#sched-edit-name") == "Edited title a33", "the typed title survives the failure")


def test_a33_multi_upload_names_failed_file_and_continues(env) -> None:
    """One failing file is named in the notice; the other files upload and the list shows them."""
    page = env.open()
    env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)

    def maybe_fail(route) -> None:
        if route.request.method == "POST" and "bad-a33.txt" in route.request.url:
            route.fulfill(status=500, content_type="application/json", body='{"error":"x","message":"parser crashed"}')
        else:
            route.continue_()

    page.route("**/api/documents?*", maybe_fail)
    files = [
        {"name": "bad-a33.txt", "mimeType": "text/plain", "buffer": b"broken"},
        {"name": "good-a33.txt", "mimeType": "text/plain", "buffer": b"Quarterly summary a33\nTotal: 10 EUR\n"},
    ]
    page.set_input_files("#doc-file-input", files)
    wait_until(lambda: "bad-a33.txt" in page.inner_text("#doc-notice"), "the failed file is named in the notice")
    expect("parser crashed" in page.inner_text("#doc-notice"), "the server message is kept")
    wait_until(
        lambda: page.locator("#doc-rows .doc-row", has_text=re.compile("good-a33|Quarterly summary")).count() > 0,
        "the good file is listed",
    )


def test_a33_canvas_edit_retries_409_with_fresh_rev(env) -> None:
    """After a 409 the edit dialog keeps the typed text, and the next Save carries the refreshed rev."""
    page = env.open()
    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=WAIT)
    else:
        page.click("#canvas-toggle")
        page.wait_for_selector("#canvas-pane .widget", timeout=WAIT)
    root = "#canvas-sheet" if env.phone else "#canvas-pane"
    card = page.locator(f"{root} .widget").first
    card.locator('button[aria-label="Edit"]').click()
    page.wait_for_selector("#wgt-dialog[open]", timeout=WAIT)
    page.fill("#wgt-body", "typed text a33")
    puts: list[dict] = []
    origin = "/".join(page.url.split("/")[:3])

    def conflict_once(route) -> None:
        if route.request.method != "PUT":
            route.continue_()
            return
        puts.append(json.loads(route.request.post_data or "{}"))
        if len(puts) == 1:
            # Another writer gets in first: a real edit bumps the rev, then this stale one is answered with 409.
            other = dict(puts[0], title="Other writer a33")
            res = page.request.put(route.request.url, data=other, headers={"X-Tona-App": "1", "Origin": origin})
            expect(res.ok, f"the competing edit succeeded: {res.status}")
            route.fulfill(status=409, content_type="application/json", body='{"error":"conflict","message":"changed"}')
        else:
            route.continue_()

    page.route("**/api/chats/*/canvas/*", conflict_once)
    page.click('#wgt-form button[type="submit"]')
    wait_until(lambda: len(puts) >= 1 and not page.is_hidden("#wgt-error"), "the conflict is shown")
    expect(page.input_value("#wgt-body") == "typed text a33", "the dialog keeps the typed text after the conflict")
    page.click('#wgt-form button[type="submit"]')
    wait_until(lambda: len(puts) >= 2, "the retry reached the server")
    wait_until(lambda: not page.locator("#wgt-dialog[open]").count(), "the retry saved and closed the dialog")
    expect(puts[1]["rev"] > puts[0]["rev"], f"the retry carries the reloaded rev: {puts}")


AUDIT_A33 = [
    test_a33_scheduled_edit_keeps_dialog_on_error_and_blocks_bad_when,
    test_a33_multi_upload_names_failed_file_and_continues,
    test_a33_canvas_edit_retries_409_with_fresh_rev,
]
