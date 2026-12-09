# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Views that only the screenshot recipe (`just app-shots`) takes: the views that have no baseline in CI yet. A view
that is built gets a content test in views.py and a baseline; a view that is only "coming" shows up here."""

from __future__ import annotations

from harness import expect, settle, wait_until
from views import WAIT, Env, wait_text


def test_sources(env: Env) -> None:
    page = env.open()
    env.to_list(page)
    page.click("#tab-sources")
    page.wait_for_selector("#src-list .src", timeout=WAIT)
    expect("borrowing-notes.md" in page.inner_text("#src-list"), "Sources lists uploaded files")
    if not env.phone:
        page.click("#src-list .src >> text=borrowing-notes.md")
        page.wait_for_selector("#src-body:not([hidden])", timeout=WAIT)
    env.shot(page, "sources")


def test_canvas(env: Env) -> None:
    page = env.open()
    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=WAIT)
    else:
        page.click("#canvas-toggle")
        expect(page.locator(".canvas").is_visible(), "the canvas column opens on click at 1280 px")
    env.shot(page, "canvas")


def test_engine_loading(env: Env) -> None:
    env.fx.engine("loading")
    page = env.open()
    page.wait_for_selector("#engine-banner:not([hidden])", timeout=WAIT)
    expect("loading" in page.inner_text("#engine-banner-text").lower(), "the banner says the model is loading")
    env.shot(page, "banner-loading")


def open_reading_list(env: Env):
    page = env.open()
    env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    page.click("#note-tree >> text=Reading list")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    return page


def test_note_edit(env: Env) -> None:
    page = open_reading_list(env)
    page.click("#note-edit")
    page.wait_for_selector("#note-editor:not([hidden])", timeout=WAIT)
    env.shot(page, "note-edit")


def test_note_history(env: Env) -> None:
    page = open_reading_list(env)
    page.click("#note-versions-open")
    page.wait_for_selector("#note-history-bar:not([hidden])", timeout=WAIT)
    settle()
    env.shot(page, "note-history")


def test_note_new(env: Env) -> None:
    page = env.open()
    env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    page.click("#note-new")
    page.wait_for_selector("#note-name-dialog[open]", timeout=WAIT)
    env.shot(page, "note-new")


def test_notes_chat(env: Env) -> None:
    page = open_reading_list(env)
    if env.phone:
        page.click("#note-ask")
    page.wait_for_selector("#note-chat-input", state="visible", timeout=WAIT)
    page.fill("#note-chat-input", "Summarize this page.")
    page.click("#note-chat-send")  # a phone shows Send once there is text
    wait_text(page, "#note-chat-msgs", "Western Australia")
    wait_until(lambda: page.locator("#note-chat-stop").is_hidden(), "the answer has ended")
    env.shot(page, "notes-chat")


def test_canvas_charts_shots(env: Env) -> None:
    page = env.open()
    env.to_list(page)
    page.click("#chat-list .item >> text=Month-end close")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=WAIT)
    else:
        page.click("#canvas-toggle")
        page.wait_for_selector("#canvas-pane .chart-svg", timeout=WAIT)
    settle()
    env.shot(page, "canvas-charts-light")
    page.emulate_media(color_scheme="dark")
    settle()
    env.shot(page, "canvas-charts-dark")


def test_web_search_shots(env: Env) -> None:
    """Capture Light and Dark screenshots of search approval, privacy guard, URL fetch approval, and citations."""
    page = env.open()
    page.fill("#input", "Run a web search about quokkas")
    page.click("#send")
    page.wait_for_selector('.web-card[data-approval-kind="search"]', timeout=WAIT)
    settle()
    env.shot(page, "web-search-approval")
    page.emulate_media(color_scheme="dark")
    settle()
    env.shot(page, "web-search-approval-dark")
    page.emulate_media(color_scheme="light")

    page.locator('.web-card[data-approval-kind="search"] .web-actions .send').first.click()
    wait_text(page, "#messages", "Rottnest Island")
    page.wait_for_selector(".web-sources .web-src-chip", timeout=WAIT)
    settle()
    env.shot(page, "web-search-cited")
    page.emulate_media(color_scheme="dark")
    settle()
    env.shot(page, "web-search-cited-dark")
    page.emulate_media(color_scheme="light")

    page.fill("#input", "Please fetch pdf report")
    page.click("#send")
    page.wait_for_selector('.web-card[data-approval-kind="fetch"]', timeout=WAIT)
    settle()
    env.shot(page, "web-fetch-approval")
    page.emulate_media(color_scheme="dark")
    settle()
    env.shot(page, "web-fetch-approval-dark")
    page.emulate_media(color_scheme="light")
    page.locator('.web-card[data-approval-kind="fetch"] .web-actions .ghost').first.click()
    wait_text(page, "#messages", "did not open that external link")

    page.fill("#input", "Run leak check on my invoice")
    page.click("#send")
    page.wait_for_selector(".web-card.has-guard", timeout=WAIT)
    settle()
    env.shot(page, "web-search-guard")
    page.emulate_media(color_scheme="dark")
    settle()
    env.shot(page, "web-search-guard-dark")
    page.emulate_media(color_scheme="light")


def test_scheduled_jobs_shots(env: Env) -> None:
    """Capture Light and Dark screenshots of Schedule these? approval card, Scheduled list, and Run History."""
    page = env.open()
    page.fill("#input", "Set up a weekly job for invoices")
    page.click("#send")
    page.wait_for_selector(".sched-card", timeout=WAIT)
    settle()
    env.shot(page, "sched-approval")
    page.emulate_media(color_scheme="dark")
    settle()
    env.shot(page, "sched-approval-dark")
    page.emulate_media(color_scheme="light")

    page.locator(".sched-card .sched-card-acts .send").click()
    wait_text(page, "#messages", "Scheduled Weekly invoice audit")
    if env.phone:
        env.to_list(page)
        page.click("#scheduled-open-phone")
    else:
        page.click("#scheduled-open")
    page.wait_for_selector("#sched-list li", timeout=WAIT)
    settle()
    env.shot(page, "sched-list")
    page.emulate_media(color_scheme="dark")
    settle()
    env.shot(page, "sched-list-dark")
    page.emulate_media(color_scheme="light")

    row = page.locator("#sched-list .sched-job", has_text="Weekly deadlines").first
    row.locator("button", has_text="History").click()
    page.wait_for_selector("#sched-history-dialog[open]", timeout=WAIT)
    wait_text(page, "#sched-history-list", "3 deadlines found")
    settle()
    env.shot(page, "sched-history")
    page.emulate_media(color_scheme="dark")
    settle()
    env.shot(page, "sched-history-dark")
    page.emulate_media(color_scheme="light")


def test_thinking_effort_shots(env: Env) -> None:
    """Capture Light and Dark screenshots of the 4-level thinking effort selector (menu open and High active)."""
    page = env.open()
    page.click("#think-btn")
    page.wait_for_selector("#think-menu:not([hidden])", timeout=WAIT)
    settle()
    env.shot(page, "thinking-menu")
    page.emulate_media(color_scheme="dark")
    settle()
    env.shot(page, "thinking-menu-dark")
    page.emulate_media(color_scheme="light")

    page.click('#think-menu .think-opt[data-effort="high"]')
    page.fill("#input", "Run effort check high")
    page.click("#send")
    wait_text(page, "#messages", "Effort received: high.")
    wait_until(lambda: page.locator("#stop").is_hidden(), "stream finished")
    settle()
    env.shot(page, "thinking-high")
    page.emulate_media(color_scheme="dark")
    settle()
    env.shot(page, "thinking-high-dark")
    page.emulate_media(color_scheme="light")


def test_ux_polish_shots(env: Env) -> None:
    """Capture Light and Dark screenshots of syntax-highlighted code, inline line chart with tooltip, and key points."""
    page = env.open()
    page.fill("#input", "Show a short Python snippet to fetch a 5-day forecast from Open-Meteo.")
    page.click("#send")
    page.wait_for_selector("#messages .code-block .tok-kw", timeout=WAIT)
    wait_until(lambda: page.locator("li.msg.assistant[aria-busy='true']").count() == 0, "python snippet finished")

    page.fill("#input", "How is the weather looking over the next 5 days? Plot highs and lows.")
    page.click("#send")
    wait_text(page, "#messages", "5-day line chart")
    wait_until(lambda: page.locator("li.msg.assistant[aria-busy='true']").count() == 0, "forecast turn finished")
    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=WAIT)
        root = "#canvas-sheet"
    else:
        page.wait_for_selector("#canvas-pane .chart-svg .chart-point", timeout=WAIT)
        root = "#canvas-pane"
    page.locator(f"{root} .chart-svg .chart-point").nth(3).hover()
    page.wait_for_selector(f"{root} .chart-tip:not([hidden])", timeout=WAIT)
    settle()
    env.shot(page, "ux-polish-light")
    page.emulate_media(color_scheme="dark")
    settle()
    env.shot(page, "ux-polish-dark")
    page.emulate_media(color_scheme="light")


ALL = [
    test_sources,
    test_canvas,
    test_canvas_charts_shots,
    test_engine_loading,
    test_note_edit,
    test_note_history,
    test_note_new,
    test_notes_chat,
    test_web_search_shots,
    test_scheduled_jobs_shots,
    test_thinking_effort_shots,
    test_ux_polish_shots,
]
