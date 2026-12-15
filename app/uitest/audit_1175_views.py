# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright regression tests for #1175: .ods charts, search modal guards, detached polling, doc version highlight."""

from __future__ import annotations

import base64
import io
import time
import zipfile

from harness import expect, wait_until

WAIT = 15000

_ODS_CONTENT_XML = (
    '<?xml version="1.0"?>'
    '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"'
    ' xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"'
    ' xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
    "<office:body><office:spreadsheet>"
    '<table:table table:name="Budget">'
    "<table:table-row>"
    '<table:table-cell office:value-type="string"><text:p>Team</text:p></table:table-cell>'
    '<table:table-cell office:value-type="string"><text:p>Cost</text:p></table:table-cell>'
    "</table:table-row>"
    "<table:table-row>"
    '<table:table-cell office:value-type="string"><text:p>Core</text:p></table:table-cell>'
    '<table:table-cell office:value-type="float" office:value="500"><text:p>500</text:p></table:table-cell>'
    "</table:table-row>"
    "<table:table-row>"
    '<table:table-cell office:value-type="string"><text:p>App</text:p></table:table-cell>'
    '<table:table-cell office:value-type="float" office:value="320"><text:p>320</text:p></table:table-cell>'
    "</table:table-row>"
    "</table:table>"
    "</office:spreadsheet></office:body></office:document-content>"
)


def _minimal_ods_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("content.xml", _ODS_CONTENT_XML)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _open_canvas(page, env) -> str:
    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=WAIT)
        return "#canvas-sheet"
    if page.get_attribute("#app", "data-canvas") != "open":
        page.click("#canvas-toggle")
    page.wait_for_selector("#canvas-pane", state="visible", timeout=WAIT)
    return "#canvas-pane"


def _open_canvas_add(page, env) -> None:
    if env.phone:
        page.click("#cv-add-sheet")
    else:
        page.click("#chat-more-btn")
        page.click("#cv-add")
    page.wait_for_selector("#wgt-dialog[open]", timeout=WAIT)


def _upload_ods_source(page, name: str, ods_b64: str) -> str:
    return page.evaluate(
        """async ([fileName, b64]) => {
          const bin = atob(b64);
          const bytes = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
          const r = await fetch(`/api/sources?name=${encodeURIComponent(fileName)}`, {
            method: "POST",
            headers: { "X-Tona-App": "1", "Content-Type": "application/octet-stream" },
            body: bytes,
          });
          if (!r.ok) throw new Error(`upload ${fileName} failed: ${r.status} ${await r.text()}`);
          const src = await r.json();
          return src.id;
        }""",
        [name, ods_b64],
    )


def _verify_search_modal_guards(page, env) -> None:
    if env.phone:
        env.to_list(page)
        page.click("#scheduled-open-phone")
    else:
        page.click("#scheduled-open")
    page.wait_for_selector("#scheduled-main", state="visible", timeout=WAIT)
    page.click("#btn-sched-new")
    page.wait_for_selector("#sched-drawer:not([hidden])", timeout=WAIT)
    page.keyboard.press("Control+k")
    expect(page.get_attribute("#app", "data-section") == "scheduled", "Ctrl+K blocked while sched-drawer modal open")
    expect(page.locator("#sched-drawer").is_visible(), "sched-drawer stays open on Ctrl+K")
    page.click("#btn-sched-drawer-close")
    page.wait_for_selector("#sched-drawer", state="hidden", timeout=WAIT)

    page.keyboard.press("Control+k")
    wait_until(
        lambda: page.get_attribute("#app", "data-section") == "search",
        "Ctrl+K opens Search when no modal active",
    )

    page.evaluate('() => document.getElementById("rename-dialog").showModal()')
    page.keyboard.press("Escape")
    expect(page.get_attribute("#app", "data-section") == "search", "Escape with open dialog must not close Search")
    page.evaluate('() => { const d = document.getElementById("rename-dialog"); if (d.open) d.close(); }')

    page.evaluate('() => { document.getElementById("app").inert = true; }')
    page.keyboard.press("Escape")
    expect(page.get_attribute("#app", "data-section") == "search", "Escape with inert #app must not close Search")
    page.evaluate('() => { document.getElementById("app").inert = false; }')

    page.keyboard.press("Escape")
    wait_until(lambda: page.get_attribute("#app", "data-section") != "search", "Escape closes Search once modal clears")


def test_audit1175_ods_chart_and_search_modal_guard(env) -> None:
    """Canvas chart dialog lists and parses .ods spreadsheets, and Search shortcuts respect active modals."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    ods_id = _upload_ods_source(page, "budget-a18.ods", _minimal_ods_b64())
    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)

    root = _open_canvas(page, env)
    _open_canvas_add(page, env)
    page.select_option("#wgt-type", "chart")
    wait_until(
        lambda: page.evaluate(
            "() => [...document.getElementById('wgt-source').options].some((o) => o.text === 'budget-a18.ods')"
        ),
        ".ods spreadsheet appears in chart source picker",
    )

    # Native <dialog open> blocks Ctrl+K from hijacking into Search.
    page.keyboard.press("Control+k")
    expect(page.get_attribute("#app", "data-section") != "search", "Ctrl+K blocked while #wgt-dialog is open")
    expect(page.locator("#wgt-dialog[open]").is_visible(), "#wgt-dialog stays open on Ctrl+K")

    page.select_option("#wgt-source", ods_id)
    wait_until(
        lambda: page.evaluate("() => document.getElementById('wgt-chart-sheet').value") == "Budget",
        ".ods sheet name populated",
    )
    expect(page.evaluate("() => document.getElementById('wgt-chart-x').value") == "Team", ".ods X header populated")
    expect(page.evaluate("() => document.getElementById('wgt-chart-y').value") == "Cost", ".ods Y header populated")
    expect(page.locator("#wgt-error").is_hidden(), "no error loading .ods sheets")

    page.fill("#wgt-title", "ODS Budget Chart")
    page.click('#wgt-form button[type="submit"]')
    wait_until(lambda: page.locator("#wgt-dialog").is_hidden(), ".ods chart widget created")
    wait_until(lambda: "ODS Budget Chart" in page.inner_text(root), ".ods chart rendered in canvas")
    if env.phone:
        page.evaluate('() => { const d = document.getElementById("canvas-sheet"); if (d.open) d.close(); }')

    _verify_search_modal_guards(page, env)
    expect(not errors, f"unexpected pageerrors: {errors}")


def _verify_doc_version_highlight(page, env) -> None:
    env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.locator("#doc-rows .doc-row", has_text="Helios-9 Compressor Manual").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)

    page.click("#doc-version-btn")
    page.wait_for_selector("#doc-version-bar:not([hidden])", timeout=WAIT)
    page.locator('#doc-version-list .doc-ver-row[data-version-num="1"]').click()
    page.wait_for_selector("#doc-version-hist-bar:not([hidden])", timeout=WAIT)

    page.click("#doc-more-btn")
    page.click("#doc-act-text")
    page.wait_for_selector("#doc-extracted-wrap:not([hidden])", timeout=WAIT)
    wait_until(lambda: "400 operating hours" in page.inner_text("#doc-pages"), "historical v1 extracted text shown")
    expect("500 operating hours" not in page.inner_text("#doc-pages"), "latest v2 text not shown on v1")

    page.click("#doc-more-btn")
    page.click("#doc-act-edit")
    page.wait_for_selector("#doc-form:not([hidden])", timeout=WAIT)
    page.focus("#doc-f-title")
    page.focus("#doc-f-sender")
    expect("400 operating hours" in page.inner_text("#doc-pages"), "focusing metadata field keeps historical v1 text")
    expect("500 operating hours" not in page.inner_text("#doc-pages"), "focusing metadata field must not revert to v2")

    page.evaluate('() => document.getElementById("doc-f-sender").blur()')
    expect("400 operating hours" in page.inner_text("#doc-pages"), "blurring metadata field keeps historical v1 text")
    expect("500 operating hours" not in page.inner_text("#doc-pages"), "blurring metadata field must not revert to v2")


def test_audit1175_detached_model_card_and_doc_version_highlight(env) -> None:
    """Detached model card stops 150 ms job polling, and metadata focus keeps historical document version text."""
    env.fx.models("missing")
    env.fx.engine("down")
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    page.evaluate(
        """() => {
          window.__mcJobPolls1175 = 0;
          window.__mcModelId1175 = "";
          const orig = window.fetch.bind(window);
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            const method = (init?.method || "GET").toUpperCase();
            if (url.endsWith("/api/models/install") && method === "POST") {
              try { window.__mcModelId1175 = JSON.parse(init?.body || "{}").id || ""; } catch {}
              return new Response(JSON.stringify({ ok: true }), {
                status: 200,
                headers: { "Content-Type": "application/json" },
              });
            }
            if (url.endsWith("/api/models/install") && method === "GET") {
              window.__mcJobPolls1175 += 1;
              return new Response(
                JSON.stringify({ job: { id: window.__mcModelId1175, state: "running", line: "Checking..." } }),
                { status: 200, headers: { "Content-Type": "application/json" } },
              );
            }
            return orig(input, init);
          };
        }"""
    )

    page.fill("#input", "Write a Rust parser")
    page.click("#send")
    page.wait_for_selector(".model-card", timeout=WAIT)
    wait_until(lambda: page.evaluate("() => window.__mcJobPolls1175") >= 2, "connected model card polls job endpoint")

    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    wait_until(lambda: page.locator(".model-card").count() == 0, "switching chat detaches model card")
    polls_after_switch = page.evaluate("() => window.__mcJobPolls1175")
    time.sleep(0.6)
    polls_later = page.evaluate("() => window.__mcJobPolls1175")
    expect(
        polls_later == polls_after_switch,
        f"detached model card kept polling after chat switch: {polls_later - polls_after_switch} extra poll(s)",
    )

    _verify_doc_version_highlight(page, env)
    expect(not errors, f"unexpected pageerrors: {errors}")


AUDIT_1175 = [
    test_audit1175_ods_chart_and_search_modal_guard,
    test_audit1175_detached_model_card_and_doc_version_highlight,
]
