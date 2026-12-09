# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for spreadsheet charts in Canvas (#105): bar, line, horizontal bar, versioning, export, note."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def _open_canvas(page, env) -> str:
    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=WAIT)
        return "#canvas-sheet"
    if page.get_attribute("#app", "data-canvas") != "open":
        page.click("#canvas-toggle")
    page.wait_for_selector("#canvas-pane .widget", timeout=WAIT)
    return "#canvas-pane"


def _verify_seeded_charts(page, env) -> tuple[str, object]:
    env.to_list(page)
    page.click("#chat-list .item >> text=Month-end close")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    root = _open_canvas(page, env)

    text = page.inner_text(root)
    expect("Regional revenue vs. cost" in text, "bar chart renders")
    expect("Monthly revenue trend" in text, "line chart renders")
    expect("North & South revenue" in text, "horizontal bar chart renders")
    expect("regional-sales.xlsx · Q1 Revenue" in text, "source file and sheet attribution shown")
    expect("regional-sales.xlsx · Monthly Trend" in text, "second sheet attribution shown")
    expect("Region: North, South" in text, "filter attribution shown")
    expect(page.locator(f"{root} .chart-svg").count() == 3, "three chart SVGs rendered")
    _no_hscroll(page, "charts-seeded-light")
    return root, page.locator(f"{root} .widget", has_text="Regional revenue vs. cost")


def _verify_exports_and_note(page, bar_card) -> None:
    bar_card.hover()
    bar_card.locator('.wact button[aria-label="History"]').click()
    page.wait_for_selector("#wgt-history[open]", timeout=WAIT)
    expect(page.locator("#wgt-history-list li").count() >= 2, "chart history records versions")
    page.click("#wgt-history-close")

    with page.expect_download(timeout=WAIT) as dl_svg:
        bar_card.locator(".chart-acts button >> text=SVG").click()
    expect(dl_svg.value.suggested_filename.endswith(".svg"), f"SVG download: {dl_svg.value.suggested_filename}")

    with page.expect_download(timeout=WAIT) as dl_png:
        bar_card.locator(".chart-acts button >> text=PNG").click()
    expect(dl_png.value.suggested_filename.endswith(".png"), f"PNG download: {dl_png.value.suggested_filename}")

    bar_card.locator(".chart-acts button >> text=Insert into note").click()
    page.wait_for_selector("#chart-note-dialog[open]", timeout=WAIT)
    page.fill("#chart-note-name", "Q1 Revenue Chart")
    page.click("#chart-note-submit")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    wait_until(lambda: "Q1 Revenue Chart" in page.inner_text("#note-title"), "chart note opens")
    expect(page.get_attribute("#app", "data-canvas") is None, "switching to Notes clears data-canvas")
    expect(page.locator("#note-view img.note-img").count() == 1, "note renders chart PNG image")
    expect("regional-sales.xlsx" in page.inner_text("#note-view"), "note includes source attribution")
    expect("31,000 EUR" in page.inner_text("#note-view"), "note includes exact computed table values")
    _no_hscroll(page, "charts-note-view")


def _verify_chat_csv_flow(page, env) -> None:
    if env.phone:
        page.click("#note-back")
        page.click("#tab-chats")
    page.click("#new-chat")
    page.wait_for_selector("#input", state="visible", timeout=WAIT)
    csv_bytes = b"Region,Revenue\nNorth,1500\nNorth,2500\nSouth,3200\nEast,1100\n"
    page.set_input_files(
        "#attach-input",
        [{"name": "team-sales.csv", "mimeType": "text/csv", "buffer": csv_bytes}],
    )
    page.wait_for_selector("#attach-chips .attach-chip", timeout=WAIT)
    expect("team-sales.csv" in page.inner_text("#attach-chips"), "CSV attachment chip appears")

    page.fill("#input", "Chart revenue by region from this spreadsheet")
    page.click("#send")
    wait_until(lambda: "Updated the chart on your canvas." in page.inner_text("#messages"), "create_chart finishes")
    root = _open_canvas(page, env)
    wait_until(lambda: "Uploaded regional revenue" in page.inner_text(root), "uploaded CSV chart appears")
    expect("team-sales.csv" in page.inner_text(root), "CSV source attribution shown")

    if env.phone:
        page.click("#canvas-sheet [data-close]")
    page.fill("#input", "Switch to bars, only North and South")
    page.click("#send")
    wait_until(lambda: page.locator("#messages .ran-line").count() >= 2, "update_chart finishes")
    root = _open_canvas(page, env)
    wait_until(lambda: "Region: North, South" in page.inner_text(root), "filtered follow-up chart version shown")


def test_charts_from_spreadsheets(env) -> None:
    """Verify bar, line, horizontal bar charts, attribution, history, SVG/PNG export, note insert, and CSV flow."""
    console_errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: console_errors.append(str(err)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    _, bar_card = _verify_seeded_charts(page, env)
    _verify_exports_and_note(page, bar_card)
    _verify_chat_csv_flow(page, env)

    page.emulate_media(color_scheme="dark")
    _no_hscroll(page, "charts-dark")
    expect(not console_errors, f"console/page errors: {console_errors}")


CHARTS = [test_charts_from_spreadsheets]
