# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright regression tests for #1153: Canvas chart sources, batch drawer errors, todos weekdays, phone back."""

from __future__ import annotations

import time

from harness import expect, wait_until

WAIT = 15000


def _open_canvas(page, env) -> str:
    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=WAIT)
        return "#canvas-sheet"
    if page.get_attribute("#app", "data-canvas") != "open":
        page.click("#canvas-toggle")
    page.wait_for_selector("#canvas-pane", state="visible", timeout=WAIT)
    return "#canvas-pane"


def _seed_canvas_sources_and_doc_chart(page) -> dict[str, str]:
    return page.evaluate(
        """async () => {
          const jsonHeaders = { "X-Tona-App": "1", "Content-Type": "application/json" };
          const post = async (url, body) => {
            const r = await fetch(url, { method: "POST", headers: jsonHeaders, body: JSON.stringify(body) });
            if (!r.ok) throw new Error(`${url} failed: ${r.status} ${await r.text()}`);
            return r.json();
          };
          const chatA = await post("/api/chats", { title: "Audit1153 Chat A" });
          const chatB = await post("/api/chats", { title: "Audit1153 Chat B" });
          const uploadSrc = async (name, text, owner) => {
            const r = await fetch(`/api/sources?name=${encodeURIComponent(name)}`, {
              method: "POST",
              headers: { "X-Tona-App": "1", "Content-Type": "application/octet-stream" },
              body: text,
            });
            if (!r.ok) throw new Error(`upload ${name} failed: ${r.status}`);
            const src = await r.json();
            const sc = await fetch(`/api/sources/${encodeURIComponent(src.id)}/scope`, {
              method: "PATCH",
              headers: jsonHeaders,
              body: JSON.stringify({ scope: "local", scope_owner: owner }),
            });
            if (!sc.ok) throw new Error(`scope ${name} failed: ${sc.status}`);
            return src.id;
          };
          const srcA = await uploadSrc("chat-a-local.csv", "Region,Revenue\\nNorth,120\\nSouth,240\\n", chatA.id);
          const srcB = await uploadSrc("chat-b-secret.csv", "Region,Revenue\\nWest,999\\n", chatB.id);

          const docRes = await fetch("/api/documents?name=doc-budget.csv", {
            method: "POST",
            headers: { "X-Tona-App": "1", "Content-Type": "application/octet-stream" },
            body: "Dept,Spend\\nOps,450\\nR&D,780\\n",
          });
          if (!docRes.ok) throw new Error(`doc upload failed: ${docRes.status} ${await docRes.text()}`);
          const docData = await docRes.json();
          const docId = docData.document?.id || docData.id;

          const widget = await post(`/api/chats/${encodeURIComponent(chatA.id)}/canvas/chart`, {
            title: "Doc Spend Chart",
            after: "",
            spec: { source: `doc:${docId}`, sheet: "", kind: "bar", x: "Dept", y: ["Spend"], agg: "sum" },
          });
          return { chatA: chatA.id, chatB: chatB.id, srcA, srcB, docId, widgetId: widget.id };
        }"""
    )


def test_audit1153_canvas_local_and_doc_chart_editor(env) -> None:
    """Chat-local CSV loads in owner chart dialog, other chat local CSV stays hidden, and doc: chart edits save."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    seeded = _seed_canvas_sources_and_doc_chart(page)
    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    env.to_list(page)
    page.click("#chat-list .item >> text=Audit1153 Chat A")
    root = _open_canvas(page, env)
    page.wait_for_selector(f'{root} .widget[data-id="{seeded["widgetId"]}"]', timeout=WAIT)

    # 1. Add widget dialog (chart): chat-a-local.csv appears and loads sheets; chat-b-secret.csv does not leak.
    if env.phone:
        page.click("#cv-add-sheet")
    else:
        page.click("#chat-more-btn")
        page.click("#cv-add")
    page.wait_for_selector("#wgt-dialog[open]", timeout=WAIT)
    page.select_option("#wgt-type", "chart")
    wait_until(
        lambda: page.evaluate(
            "() => [...document.getElementById('wgt-source').options].some((o) => o.text === 'chat-a-local.csv')"
        ),
        "owner chat local CSV appears in chart source picker",
    )
    opt_texts = page.evaluate("() => [...document.getElementById('wgt-source').options].map((o) => o.text)")
    expect("chat-b-secret.csv" not in opt_texts, f"other chat local CSV leaked: {opt_texts}")

    page.select_option("#wgt-source", seeded["srcA"])
    wait_until(
        lambda: page.evaluate(
            "() => [...document.getElementById('wgt-chart-x').options].map((o) => o.value).includes('Region')"
        ),
        "local CSV sheets and columns loaded with chat_id",
    )
    expect(page.locator("#wgt-error").is_hidden(), "no error loading owner local CSV sheets")
    page.click("#wgt-cancel")

    # 2. Edit doc:<docID> chart widget: option is selected, columns populate, and Save succeeds.
    card = page.locator(f'{root} .widget[data-id="{seeded["widgetId"]}"]')
    card.hover()
    card.locator('.wact button[aria-label="Edit"]').click()
    page.wait_for_selector("#wgt-dialog[open]", timeout=WAIT)
    expected_ref = f"doc:{seeded['docId']}"
    wait_until(
        lambda: page.evaluate("() => document.getElementById('wgt-source').value") == expected_ref,
        "doc: chart source option added and selected",
    )
    wait_until(
        lambda: page.evaluate("() => document.getElementById('wgt-chart-x').value") == "Dept",
        "doc: chart columns loaded into editor",
    )
    page.fill("#wgt-title", "Doc Spend Updated")
    page.click('#wgt-form button[type="submit"]')
    wait_until(lambda: page.locator("#wgt-dialog").is_hidden(), "editing doc: chart saved and closed dialog")
    wait_until(lambda: "Doc Spend Updated" in page.inner_text(root), "updated doc: chart title rendered")
    expect(not errors, f"unexpected pageerrors: {errors}")


def test_audit1153_batch_drawer_errors_and_todos_weekdays(env) -> None:
    """Batch drawer errors render in #sched-drawer-error and Todos Today quick-add preserves weekday due dates."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    # 3. Folder batch drawer errors render inside #sched-drawer-error (not hidden #bj-notice) and clear on switch/close.
    if env.phone:
        env.to_list(page)
        page.click("#scheduled-open-phone")
    else:
        page.click("#scheduled-open")
    page.wait_for_selector("#scheduled-main", state="visible", timeout=WAIT)
    page.click("#btn-sched-new")
    page.wait_for_selector("#sched-drawer:not([hidden])", timeout=WAIT)
    page.click("#sched-mode-batch")
    page.wait_for_selector("#sched-drawer-batch:not([hidden])", timeout=WAIT)

    page.fill("#bj-folder", "")
    page.click("#bj-preview-btn")
    page.wait_for_selector("#sched-drawer-error:not([hidden])", timeout=WAIT)
    expect(page.locator("#bj-notice").is_hidden(), "#bj-notice stays hidden on drawer preview validation")

    page.click("#sched-mode-reminders")
    expect(page.locator("#sched-drawer-error").is_hidden(), "switching drawer tab clears #sched-drawer-error")

    page.click("#sched-mode-batch")
    page.fill("#bj-folder", "/nonexistent-audit-1153-folder")
    page.click("#bj-start-btn")
    page.wait_for_selector("#sched-drawer-error:not([hidden])", timeout=WAIT)
    expect(page.locator("#bj-notice").is_hidden(), "#bj-notice stays hidden on drawer start error")

    page.click("#btn-sched-drawer-close")
    expect(page.locator("#sched-drawer-error").is_hidden(), "closing drawer clears #sched-drawer-error")

    # 4. Todos quick-add from Today view does not overwrite weekday due dates with Today.
    if env.phone:
        env.to_list(page)
    page.click("#tab-todos")
    page.wait_for_selector("#view-todos", state="visible", timeout=WAIT)
    wait_until(lambda: page.locator("#todo-scroll .todo-row").count() >= 1, "today todos loaded")

    for raw_text, expected_title in [
        ("Call dentist friday", "Call dentist"),
        ("Review invoice Montag", "Review invoice"),
    ]:
        page.fill("#todo-quick-add-input", raw_text)
        wait_until(lambda: "Next week" in page.inner_text("#todo-quick-add-hint"), f"hint for {raw_text}")
        page.press("#todo-quick-add-input", "Enter")
        wait_until(lambda: page.locator("#todo-toast").is_visible(), f"toast for {raw_text}")
        # Must NOT land in Today view.
        expect(expected_title not in page.inner_text("#todo-scroll"), f"{raw_text} overwritten to Today")

    if env.phone:
        page.click("#todo-phone-views")
        page.wait_for_selector("#panel-todos", state="visible", timeout=WAIT)
    page.click("[data-todo-view='upcoming']")
    wait_until(
        lambda: (
            "Call dentist" in page.inner_text("#todo-scroll") and "Review invoice" in page.inner_text("#todo-scroll")
        ),
        "weekday quick-add tasks appear in Upcoming",
    )
    expect(not errors, f"unexpected pageerrors: {errors}")


def test_audit1153_phone_back_syncs_section_and_stops_batch_polling(env) -> None:
    """Phone #back switches data-section to chats, updates tab aria-selected, and stops batchJobs polling."""
    if not env.phone:
        return
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    env.to_list(page)
    page.click("#scheduled-open-phone")
    page.wait_for_selector("#scheduled-main", state="visible", timeout=WAIT)
    page.click("#sched-filter-batch")
    page.wait_for_selector("#batch-jobs-pane:not([hidden])", timeout=WAIT)
    expect(page.get_attribute("#app", "data-section") == "scheduled", "section is scheduled")

    page.evaluate(
        """() => {
          window.__batchPolls1153 = 0;
          const orig = window.fetch.bind(window);
          window.fetch = (input, init) => {
            const u = typeof input === "string" ? input : (input?.url || "");
            if (u.includes("/api/batch-jobs")) window.__batchPolls1153 += 1;
            return orig(input, init);
          };
        }"""
    )
    page.click("#back")
    expect(page.get_attribute("#app", "data-section") == "chats", "#back sets data-section=chats")
    expect(page.get_attribute("#app", "data-screen") == "list", "#back sets data-screen=list")
    expect(page.get_attribute("#tab-chats", "aria-selected") == "true", "#tab-chats aria-selected=true")
    expect(page.get_attribute("#tab-notes", "aria-selected") == "false", "#tab-notes aria-selected=false")

    # Wait longer than the 2s batchJobs poll interval and verify zero polls fired.
    time.sleep(2.4)
    polls = page.evaluate("() => window.__batchPolls1153")
    expect(polls == 0, f"batchJobs continued polling after #back: {polls} request(s)")

    # Tapping #back from Notes also syncs data-section and aria-selected back to Chats.
    page.click("#tab-notes")
    page.wait_for_selector("#view-notes", state="visible", timeout=WAIT)
    expect(page.get_attribute("#tab-notes", "aria-selected") == "true", "notes tab selected")
    page.click("#back")
    expect(page.get_attribute("#app", "data-section") == "chats", "#back from notes sets data-section=chats")
    expect(page.get_attribute("#app", "data-screen") == "list", "#back from notes sets data-screen=list")
    expect(page.get_attribute("#tab-chats", "aria-selected") == "true", "#tab-chats re-selected")
    expect(page.get_attribute("#tab-notes", "aria-selected") == "false", "#tab-notes deselected")
    expect(not errors, f"unexpected pageerrors: {errors}")


AUDIT_1153 = [
    test_audit1153_canvas_local_and_doc_chart_editor,
    test_audit1153_batch_drawer_errors_and_todos_weekdays,
    test_audit1153_phone_back_syncs_section_and_stops_batch_polling,
]
