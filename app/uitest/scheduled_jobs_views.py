# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for schedule agent tool, Schedule these? approval card, Run now, History, and 1-click Undo."""

from __future__ import annotations

from harness import expect, settle, wait_until

WAIT = 15000


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def _wait_text(page, selector: str, text: str) -> None:
    wait_until(lambda: text in page.inner_text(selector), f"{text!r} in {selector}")


def _touch_targets(page, selector: str, view: str) -> None:
    small = page.evaluate(
        """(sel) => [...document.querySelectorAll(sel)]
        .map((e) => [e, e.getBoundingClientRect()])
        .filter(([, r]) => r.width > 0 && r.height > 0 && (r.width < 43.5 || r.height < 43.5))
        .map(([e, r]) => `${e.tagName.toLowerCase()}.${e.className} ${Math.round(r.width)}x${Math.round(r.height)}`)""",
        selector,
    )
    expect(not small, f"{view}: controls under 44 px: {small}")


def _open_scheduled(page, env) -> None:
    if env.phone:
        env.to_list(page)
        page.click("#scheduled-open-phone")
    else:
        page.click("#scheduled-open")
    page.wait_for_selector("#scheduled-main", state="visible", timeout=WAIT)
    page.wait_for_selector("#sched-list li", timeout=WAIT)


def test_schedule_agent_tool_and_approval_card(env) -> None:
    """One-off reminder sets directly; recurring agent job shows Schedule these? approval card."""
    errors: list[str] = []
    page = env.open()
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.on("pageerror", lambda err: errors.append(str(err)))

    # 1. One-off user reminder sets directly without an approval card.
    page.fill("#input", "Remind me to call dentist")
    page.click("#send")
    _wait_text(page, "#messages", "Call dentist")
    expect(page.locator(".sched-card").count() == 0, "one-off reminder sets directly without approval card")

    # 2. Recurring agent job shows "Schedule these?" card; declining leaves nothing scheduled.
    page.fill("#input", "Set up a weekly job for invoices")
    page.click("#send")
    page.wait_for_selector(".sched-card", timeout=WAIT)
    card = page.locator(".sched-card").first
    card_text = card.inner_text()
    expect("Schedule these?" in card_text, f"card title missing: {card_text!r}")
    expect("Weekly invoice audit" in card_text, "proposed job title shown")
    expect("Documents only" in card_text and "Notes" in card_text, "reads and writes shown")
    expect("Coder small" in card_text and "~45 s" in card_text, "model and expected duration shown")
    _no_hscroll(page, "sched-approval-card")
    if env.phone:
        _touch_targets(page, ".sched-card button", "sched-approval-card")
    card.locator(".sched-card-acts .ghost").click()
    _wait_text(page, "#messages", "nothing was scheduled")

    # 3. Approving saves the job into the unified Scheduled list.
    page.fill("#input", "Set up a weekly job for invoices")
    page.click("#send")
    page.wait_for_selector(".sched-card:not(.resolved)", timeout=WAIT)
    page.locator(".sched-card:not(.resolved) .sched-card-acts .send").click()
    _wait_text(page, "#messages", "Scheduled Weekly invoice audit")

    _open_scheduled(page, env)
    list_text = page.inner_text("#sched-list")
    expect("Call dentist" in list_text, "direct one-off reminder is in Scheduled")
    expect("Weekly invoice audit" in list_text, "approved agent job is in Scheduled")
    expect("Electricity direct debit" in list_text, "document deadline stays in unified list")
    _no_hscroll(page, "scheduled-after-agent")
    expect(not errors, f"console/page errors: {errors}")


def test_scheduled_run_now_history_and_undo(env) -> None:
    """Run now executes an agent job, records run history, and 1-click Undo reverts its note edit."""
    page = env.open()
    _open_scheduled(page, env)

    row = page.locator("#sched-list .sched-job", has_text="Weekly deadlines").first
    row.locator("button", has_text="Run now").click()
    wait_until(
        lambda: "Audited 2 unpaid deadlines" in row.inner_text(),
        "Run now updates Weekly deadlines with new run summary",
    )

    row.locator("button", has_text="History").click()
    page.wait_for_selector("#sched-history-dialog[open]", timeout=WAIT)
    _wait_text(page, "#sched-history-meta", "1 / 20")
    _wait_text(page, "#sched-history-list", "Audited 2 unpaid deadlines")
    _no_hscroll(page, "sched-history-dialog")
    if env.phone:
        _touch_targets(page, "#sched-history-dialog .sched-run-acts button", "sched-history-dialog")

    page.locator("#sched-history-list .sched-run-row").first.locator("button", has_text="Undo").click()
    wait_until(
        lambda: "Undone" in page.locator("#sched-history-list .sched-run-row").first.inner_text(),
        "1-click Undo marks run as Undone",
    )
    page.click("#sched-history-close")
    wait_until(lambda: not page.locator("#sched-history-dialog").is_visible(), "history dialog closes")

    # Confirm the Home note was reverted cleanly.
    if env.phone:
        page.click("#sched-back")
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Home", timeout=WAIT)
    page.click("#note-tree >> text=Home")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    settle()
    expect("Audited invoices" not in page.inner_text("#note-main"), "1-click Undo reverted note edit")


SCHEDULED_JOBS = [
    test_schedule_agent_tool_and_approval_card,
    test_scheduled_run_now_history_and_undo,
]
