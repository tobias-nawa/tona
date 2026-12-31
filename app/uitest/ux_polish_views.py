# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for Issue #578 UX polish: OCR/Lookback status, Escape guard, Search source hits, and mobile."""

from __future__ import annotations

import base64
import json

from harness import expect, wait_until

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _open_tab(env, page, tab_id: str) -> None:
    if env.phone:
        env.to_list(page)
    page.click(tab_id)


def test_ux_ocr_status_and_lookback_label(env) -> None:
    """Documents detail names the scan reason once, and Settings shows Lookback active."""
    page = env.open()

    def _inject_lookback(route) -> None:
        resp = route.fetch()
        body = json.loads(resp.text())
        body.setdefault("status", {})["lookback_enabled"] = True
        route.fulfill(response=resp, body=json.dumps(body))

    page.route("**/api/status", _inject_lookback)
    if env.phone:
        env.to_list(page)
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=15000)
    wait_until(lambda: "Lookback active" in page.inner_text("#engine-state"), "Settings shows Lookback active")
    if env.phone:
        page.click("#settings-close")
    else:
        page.click("#new-chat")
    page.unroute("**/api/status", _inject_lookback)

    _open_tab(env, page, "#tab-documents")
    if env.phone:
        expect(page.locator("#scheduled-open-documents").is_visible(), "phone Documents header has Scheduled link")
    page.set_input_files(
        "#doc-file-input",
        {"name": "scan-receipt.png", "mimeType": "image/png", "buffer": TINY_PNG},
    )
    wait_until(lambda: "scan receipt" in page.inner_text("#doc-rows").lower(), "uploaded scan appears in document list")
    if env.phone:
        page.locator("#doc-rows .doc-row", has_text="scan receipt").first.click()
    # The scan reason shows once, in the attention banner with Try again (#1477), not again in the OCR note
    page.wait_for_selector("#doc-attention-box:not([hidden])", timeout=15000)
    reason = page.inner_text("#doc-attention-text")
    expect(
        reason == "Needs the model for scanned documents. Run tona setup to add it.",
        f"unexpected scan reason: {reason!r}",
    )
    expect(page.locator("#doc-retry-actions").is_visible(), "the banner offers Try again")
    expect(page.locator("#doc-ocr-status").is_hidden(), "the OCR note does not repeat the banner")


def test_ux_escape_menu_thinking_bound_and_source_search(env) -> None:
    """Escape closes open model menu without aborting stream; thinking is bounded; Search opens source hits."""
    env.fx.engine("slow")
    env.fx.slow_hold(prefill=False, tail=True)
    page = env.open()
    if env.phone:
        expect(page.locator("#more").is_hidden(), "disabled #more hides on empty phone chat")

    page.fill("#input", "Tell me about quokkas")
    page.click("#send")
    page.wait_for_selector("li.msg.assistant[aria-busy='true']", timeout=15000)

    # Opening the model popover and pressing Escape closes the menu without stopping the active stream.
    wait_until(lambda: page.locator("#model-btn").is_enabled(), "model button enabled")
    page.click("#model-btn")
    page.wait_for_selector("#model-menu:not([hidden])", timeout=15000)
    page.keyboard.press("Escape")
    wait_until(lambda: page.locator("#model-menu").is_hidden(), "Escape closed model menu")
    expect(page.locator("li.msg.assistant[aria-busy='true']").count() == 1, "Escape did not abort active stream")

    env.fx.slow_release("tail")
    wait_until(lambda: "Western Australia" in page.inner_text("#messages"), "stream finished after Escape on menu")
    wait_until(lambda: page.locator("li.msg.assistant[aria-busy='true']").count() == 0, "busy cleared")

    # Switch to default engine (which emits reasoning) to verify bounded .thinking div viewport and phone touch targets.
    env.fx.engine("ok")
    page.click("#think-btn")  # reasoning shows only with thinking on (Off is the default)
    page.click('#think-menu .think-opt[data-effort="low"]')
    page.fill("#input", "Where does the quokka live?")
    page.click("#send")
    page.wait_for_selector("#messages details.thinking summary", timeout=15000)
    wait_until(lambda: page.locator("li.msg.assistant[aria-busy='true']").count() == 0, "reasoning turn finished")

    page.click("#messages details.thinking summary")
    style = page.evaluate(
        """() => {
            const d = document.querySelector('#messages details.thinking div');
            const cs = getComputedStyle(d);
            return { maxHeight: cs.maxHeight, overflowY: cs.overflowY };
        }"""
    )
    expect(style["maxHeight"] == "220px" and style["overflowY"] == "auto", f".thinking div style: {style}")
    if env.phone:
        box = page.locator("#messages .msg-act").first.bounding_box()
        expect(box is not None and box["width"] >= 44 and box["height"] >= 44, f"phone .msg-act box: {box}")

    # Upload a source and verify Global Search opens a `source` hit directly in Sources.
    _open_tab(env, page, "#tab-sources")
    if env.phone:
        expect(page.locator("#scheduled-open-sources").is_visible(), "phone Sources header has Scheduled link")
    page.set_input_files(
        "#src-file",
        {"name": "solar-handbook.md", "mimeType": "text/markdown", "buffer": b"# Solar\nInverter sizing notes.\n"},
    )
    wait_until(lambda: "solar-handbook.md" in page.inner_text("#src-list"), "uploaded source appears in list")
    src_id = page.evaluate(
        "async () => (await (await fetch('/api/sources', {headers:{'X-Tona-App':'1'}})).json()).sources[0].id"
    )

    def _source_search(route) -> None:
        body = {
            "hits": [
                {"kind": "source", "src": src_id, "title": "solar-handbook.md", "snippet": "Inverter sizing notes."}
            ]
        }
        route.fulfill(status=200, content_type="application/json", body=json.dumps(body))

    page.route("**/api/search**", _source_search)
    page.keyboard.press("Control+k")
    page.wait_for_selector("#view-search", state="visible", timeout=15000)
    page.fill("#search-input", "inverter")
    page.wait_for_selector("#search-results button.hit", timeout=15000)
    page.click("#search-results button.hit")
    wait_until(lambda: "solar-handbook.md" in page.inner_text("#src-title"), "Search source hit opens source detail")
    page.unroute("**/api/search**", _source_search)


def test_ux_code_highlight_tooltip_canvas_send_and_rtl(env) -> None:
    """Verify syntax highlighting, floating chart tooltip + crosshair, Send-to-canvas, and RTL dir=auto (#599)."""
    console_errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: console_errors.append(str(err)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    # 1. RTL dir="auto" on composer and note views.
    expect(page.get_attribute("#input", "dir") == "auto", "#input has dir=auto")
    expect(page.get_attribute("#note-view", "dir") == "auto", "#note-view has dir=auto")
    expect(page.get_attribute("#note-editor", "dir") == "auto", "#note-editor has dir=auto")

    # 2. Code syntax highlighting via Open-Meteo Python snippet.
    page.fill("#input", "Show a short Python snippet to fetch a 5-day forecast from Open-Meteo.")
    page.click("#send")
    page.wait_for_selector("#messages .code-block .tok-kw", timeout=15000)
    wait_until(lambda: page.locator("li.msg.assistant[aria-busy='true']").count() == 0, "python snippet finished")
    expect(page.locator("#messages .code-block .tok-str").count() >= 1, "code highlighter marks strings")
    expect(page.locator("#messages .code-block .tok-com").count() >= 1, "code highlighter marks comments")
    expect(page.locator("#messages .code-block .tok-fn").count() >= 1, "code highlighter marks functions")
    expect(page.locator("#messages .code-block .tok-num").count() >= 1, "code highlighter marks numbers")
    expect(page.get_attribute("#messages li.msg.assistant .md", "dir") == "auto", "assistant body has dir=auto")
    expect(page.get_attribute("#messages li.msg.user .user-bubble", "dir") == "auto", "user bubble has dir=auto")

    # 3. Inline create_chart + floating SVG tooltip + vertical crosshair.
    page.fill("#input", "How is the weather looking over the next 5 days? Plot highs and lows.")
    page.click("#send")
    wait_until(lambda: "5-day line chart" in page.inner_text("#messages"), "inline forecast chart turn finished")
    wait_until(lambda: page.locator("li.msg.assistant[aria-busy='true']").count() == 0, "chart turn idle")
    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=15000)
        root = "#canvas-sheet"
    else:
        page.wait_for_selector("#canvas-pane .chart-svg", timeout=15000)
        root = "#canvas-pane"
    pt = page.locator(f"{root} .chart-svg .chart-point").nth(2)
    pt.hover()
    page.wait_for_selector(f"{root} .chart-tip:not([hidden])", timeout=5000)
    page.wait_for_selector(f"{root} .chart-crosshair:not([hidden])", state="attached", timeout=5000)
    xhair_ok = page.evaluate(
        f"""() => {{
            const l = document.querySelector('{root} .chart-crosshair');
            if (!l || l.hasAttribute('hidden') || getComputedStyle(l).display === 'none') return false;
            return l.getAttribute('x1') === l.getAttribute('x2');
        }}"""
    )
    expect(xhair_ok, "vertical crosshair guide line is visible on hover")
    tip_text = page.locator(f"{root} .chart-tip").text_content() or ""
    expect("Wed" in tip_text and "21" in tip_text and "12" in tip_text, f"chart tooltip content: {tip_text!r}")
    if env.phone:
        page.click("#canvas-sheet [data-close]")

    # 4. One-click Send-to-canvas button on assistant message creates a text widget with dir="auto".
    asst = page.locator("#messages li.msg.assistant").first
    asst.hover()
    btn = asst.locator('button[aria-label="Send to canvas"]')
    btn.click()
    wait_until(lambda: "Sent to canvas" in btn.inner_text(), "Send-to-canvas button flashes feedback")
    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=15000)
    wait_until(
        lambda: page.locator(f"{root} .widget .md[dir='auto']").count() >= 1,
        "canvas text widget added with dir=auto",
    )
    expect(not console_errors, f"console/page errors: {console_errors}")


def test_ux_notes_tree_overflow_search_padding_and_canvas_clear(env) -> None:
    """Verify notes tree truncation, single-line phone + New page, Ctrl+K padding, and read-only model label."""
    console_errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: console_errors.append(str(err)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    # 1. Create a very long note title and confirm zero horizontal overflow in #note-tree and viewport.
    long_path = "Very Long Project Roadmap And Quarterly Operating Review Specification 2026"
    page.evaluate(
        """async (name) => {
            await fetch('/api/notes/pages', {
                method: 'POST',
                headers: {'Content-Type': 'application/json', 'X-Tona-App': '1'},
                body: JSON.stringify({parent: '', name, text: '# Long Roadmap\\nDetails here.'}),
            });
        }""",
        long_path,
    )
    _open_tab(env, page, "#tab-notes")
    wait_until(lambda: "Very Long Project" in page.inner_text("#note-tree"), "long note appears in tree")
    tree_metrics = page.evaluate(
        """() => {
            const nav = document.getElementById('note-tree');
            const btn = document.getElementById('note-new');
            const plus = btn.querySelector('.tw');
            const br = btn.getBoundingClientRect();
            const pr = plus.getBoundingClientRect();
            return {
                treeOverflow: nav.scrollWidth - nav.clientWidth,
                docOverflow: document.documentElement.scrollWidth - window.innerWidth,
                newBtnHeight: br.height,
                plusLeftOffset: pr.left - br.left,
                plusVerticalDelta: Math.abs((pr.top + pr.height / 2) - (br.top + br.height / 2)),
            };
        }"""
    )
    expect(tree_metrics["treeOverflow"] <= 1, f"#note-tree overflows horizontally: {tree_metrics}")
    expect(tree_metrics["docOverflow"] <= 1, f"viewport overflows horizontally: {tree_metrics}")
    expect(tree_metrics["newBtnHeight"] <= 52, f"+ New page wrapped vertically: {tree_metrics}")
    expect(tree_metrics["plusLeftOffset"] <= 20, f"+ New page has excessive left indent: {tree_metrics}")
    expect(tree_metrics["plusVerticalDelta"] <= 6, f"+ and New page misaligned vertically: {tree_metrics}")

    # 2. Ctrl+K search results list keeps bottom padding so the final hit is never clipped by the footer.
    page.keyboard.press("Control+k")
    page.wait_for_selector("#view-search", state="visible", timeout=15000)
    res_pad = page.evaluate(
        "() => parseFloat(getComputedStyle(document.getElementById('search-results')).paddingBottom)"
    )
    expect(res_pad >= 10, f"#search-results padding-bottom too small: {res_pad}")
    page.keyboard.press("Escape")

    # 3. With control=false, composer displays active engine model name read-only (never "Local").
    def _models_readonly(route) -> None:
        route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(
                {
                    "control": False,
                    "models": [{"id": "ornith-1.5-35b", "name": "Ornith 1.5 35B", "state": "loaded"}],
                }
            ),
        )

    page.route("**/api/models*", _models_readonly)
    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector("#model-name", state="attached", timeout=15000)
    wait_until(lambda: page.inner_text("#model-name") == "Ornith 1.5 35B", "read-only composer shows model name")
    expect(page.locator("#model-btn").is_disabled(), "model button stays disabled when control=false")
    page.unroute("**/api/models*", _models_readonly)

    expect(not console_errors, f"console/page errors: {console_errors}")


UX_POLISH = [
    test_ux_ocr_status_and_lookback_label,
    test_ux_escape_menu_thinking_bound_and_source_search,
    test_ux_code_highlight_tooltip_canvas_send_and_rtl,
    test_ux_notes_tree_overflow_search_padding_and_canvas_clear,
]
