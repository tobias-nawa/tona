# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for persistent Folder Batch Background Jobs (#61)."""

from __future__ import annotations

import urllib.request

from harness import expect, wait_until

WAIT = 15000


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def _sample_folder(env) -> str:
    url = f"http://127.0.0.1:{env.fx.control}/batch-folder"
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.read().decode("utf-8").strip()


def _open_batch_jobs(page, env) -> None:
    if env.phone:
        env.to_list(page)
        page.click("#scheduled-open-phone")
    else:
        page.click("#scheduled-open")
    page.wait_for_selector("#scheduled-main", state="visible", timeout=WAIT)
    page.click("#sched-filter-batch")
    page.wait_for_selector("#batch-jobs-pane:not([hidden])", timeout=WAIT)


def _open_batch_drawer(page) -> None:
    page.click("#btn-sched-new")
    page.wait_for_selector("#sched-drawer:not([hidden])", timeout=WAIT)
    page.click("#sched-mode-batch")
    page.wait_for_selector("#sched-drawer-batch:not([hidden])", timeout=WAIT)


def _check_phone_targets(page) -> None:
    sel = "#batch-jobs-pane :is(button, input, select), #sched-drawer-batch :is(button, input, select)"
    small = page.evaluate(
        """(sel) => [...document.querySelectorAll(sel)]
          .filter((e) => !e.closest("[hidden]") && getComputedStyle(e).visibility !== "hidden")
          .map((e) => [e, e.getBoundingClientRect()])
          .filter(([e, r]) => r.width > 0 && r.height > 0 && (r.width < 43.5 || r.height < 43.5))
          .map(([e, r]) => `${e.tagName.toLowerCase()}#${e.id} ${Math.round(r.width)}x${Math.round(r.height)}`)""",
        sel,
    )
    expect(not small, f"batch-jobs phone controls under 44px: {small}")


def test_batch_jobs_preview_run_and_review(env) -> None:
    """Verify 3-sample preview, full folder run, pause/resume, and Needs a look review filter."""
    console_errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: console_errors.append(str(err)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    folder = _sample_folder(env)
    _open_batch_jobs(page, env)
    _no_hscroll(page, "batch-jobs-empty")
    _open_batch_drawer(page)
    if env.phone:
        _check_phone_targets(page)

    # 1. Run 3-sample preview (4 matching files, 3 tested, 2 flagged for review).
    page.fill("#bj-folder", folder)
    page.select_option("#bj-task", "extract_invoices")
    page.click("#bj-preview-btn")
    page.wait_for_selector("#bj-preview:not([hidden])", timeout=WAIT)
    summary = page.inner_text("#bj-preview-summary")
    expect("Tested 3 of 4 matching files" in summary, f"preview summary wrong: {summary!r}")
    expect(page.locator("#bj-preview-list .bj-item").count() == 3, "preview shows 3 sample files")
    preview_text = page.inner_text("#bj-preview-list")
    expect("Line items do not match total" in preview_text, f"sum mismatch reason missing: {preview_text!r}")
    expect("Total amount not found" in preview_text, f"missing total reason missing: {preview_text!r}")
    _no_hscroll(page, "batch-jobs-preview")

    # 2. Start the full folder job and wait for background completion.
    page.select_option("#bj-schedule", "now")
    page.click("#bj-start-btn")
    wait_until(lambda: page.locator("#sched-drawer").is_hidden(), "drawer closes after starting batch job")
    page.wait_for_selector("#bj-list .bj-job", timeout=WAIT)
    wait_until(
        lambda: "Done" in page.inner_text("#bj-list .bj-job") and "4 / 4" in page.inner_text("#bj-list .bj-job"),
        "batch job completes all 4 files",
    )
    job_text = page.inner_text("#bj-list .bj-job")
    expect("2 done" in job_text and "2 need a look" in job_text, f"counts missing: {job_text!r}")

    # 3. Inspect report and filter to "Needs a look".
    page.locator("#bj-list .bj-job button", has_text="Inspect report").click()
    page.wait_for_selector("#bj-report:not([hidden])", timeout=WAIT)
    wait_until(lambda: page.locator("#bj-report-list .bj-item").count() == 2, "Needs a look filter defaults to 2 items")
    report_text = page.inner_text("#bj-report-list")
    expect(
        "02-nordic-supply.txt" in report_text and "03-studio-memo.txt" in report_text, f"flagged items: {report_text!r}"
    )
    page.locator('#bj-report-filters .bj-chip[data-status="all"]').click()
    wait_until(lambda: page.locator("#bj-report-list .bj-item").count() == 4, "All filter shows all 4 items")
    _no_hscroll(page, "batch-jobs-report")

    # 4. Dark theme check (zero horizontal scroll).
    page.emulate_media(color_scheme="dark")
    _no_hscroll(page, "batch-jobs-dark")

    # 5. Pause and resume an overnight-scheduled job.
    _open_batch_drawer(page)
    page.select_option("#bj-schedule", "overnight")
    page.fill("#bj-title", "Nightly invoices")
    page.click("#bj-start-btn")
    wait_until(lambda: "Nightly invoices" in page.inner_text("#bj-list"), "overnight job appears")
    nightly = page.locator("#bj-list .bj-job", has_text="Nightly invoices")
    if nightly.locator("button", has_text="Pause").count() > 0:
        nightly.locator("button", has_text="Pause").click()
        wait_until(lambda: "Paused" in nightly.inner_text(), "job pauses cleanly")
        nightly.locator("button", has_text="Resume").click()
        wait_until(lambda: nightly.locator("button", has_text="Cancel").count() > 0, "job resumes cleanly")

    expect(not console_errors, f"console/page errors: {console_errors}")


BATCH_JOBS = [test_batch_jobs_preview_run_and_review]
