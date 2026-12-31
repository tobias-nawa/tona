# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for #987: WebUI document/chat/graph/sources/batch-jobs races and German i18n."""

from __future__ import annotations

import urllib.request

from harness import expect, wait_until

WAIT = 15000

_INSTALL_FETCH_GATE_JS = """
([pattern, methodFilter]) => {
  if (!window.__origFetch987) window.__origFetch987 = window.fetch.bind(window);
  window.__gate987 = { armed: true, held: false, done: false, release: null };
  window.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : (input?.url || "");
    const method = (init?.method || (typeof input === "object" ? input?.method : "") || "GET").toUpperCase();
    const g = window.__gate987;
    if (g.armed && url.includes(pattern) && (!methodFilter || method === methodFilter)) {
      g.armed = false;
      g.held = true;
      const resp = await window.__origFetch987(input, init);
      await new Promise((resolve) => { g.release = resolve; });
      g.done = true;
      return resp;
    }
    return window.__origFetch987(input, init);
  };
}
"""

_RELEASE_FETCH_GATE_JS = """
async () => {
  const g = window.__gate987;
  if (g && g.release) g.release();
  await new Promise((r) => setTimeout(r, 80));
  if (window.__origFetch987) window.fetch = window.__origFetch987;
}
"""


def _wait_gate_held(page) -> None:
    wait_until(lambda: page.evaluate("() => Boolean(window.__gate987?.held)"), "gated fetch started")


def _release_and_settle(page) -> None:
    wait_until(lambda: page.evaluate("() => Boolean(window.__gate987?.release)"), "gated fetch response ready")
    page.evaluate(_RELEASE_FETCH_GATE_JS)
    wait_until(lambda: page.evaluate("() => Boolean(window.__gate987?.done)"), "gated fetch finished")


def _switch_to_german(page, env) -> None:
    if env.phone:
        env.to_list(page)
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)
    page.select_option("#lang-select", "de")
    wait_until(lambda: page.get_attribute("html", "lang") == "de", "locale switches to German")
    if env.phone:
        page.click("#settings-close")
    else:
        page.click("#new-chat")


def _open_chat_action(page, env, desktop_sel: str, phone_sel: str) -> None:
    if env.phone:
        page.click("#more")
        page.click(phone_sel)
    else:
        page.click("#chat-more-btn")
        page.click(desktop_sel)


def test_audit987_chat_rename_and_delete_races(env) -> None:
    """Switching chats while rename or delete is in flight never corrupts the newly selected chat."""
    page = env.open()
    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    expect(page.inner_text("#chat-title") == "Rust lifetimes", "opened first chat")

    _open_chat_action(page, env, "#rename", "#sheet-rename")
    page.wait_for_selector("#rename-dialog[open]", timeout=WAIT)
    page.fill("#rename-input", "Renamed Rust Thread")
    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/chats/", "PATCH"])
    page.click('#rename-form button[type="submit"]')
    _wait_gate_held(page)

    env.to_list(page)
    other_item = page.locator("#chat-list .item", has_not_text="Rust lifetimes").first
    other_title = other_item.inner_text().strip().splitlines()[0]
    other_item.click()
    wait_until(lambda: page.inner_text("#chat-title") == other_title, "switched to second chat")

    _release_and_settle(page)
    expect(
        page.inner_text("#chat-title") == other_title,
        f"stale rename overwrote active chat title: {page.inner_text('#chat-title')!r}",
    )

    _open_chat_action(page, env, "#delete", "#sheet-delete")
    page.wait_for_selector("#delete-dialog[open]", timeout=WAIT)
    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/chats/", "DELETE"])
    page.click("#delete-confirm")
    _wait_gate_held(page)

    env.to_list(page)
    page.click("#chat-list .item >> text=Renamed Rust Thread")
    wait_until(lambda: page.inner_text("#chat-title") == "Renamed Rust Thread", "switched back before delete finished")

    _release_and_settle(page)
    expect(
        page.inner_text("#chat-title") == "Renamed Rust Thread",
        f"stale delete cleared newly selected chat: {page.inner_text('#chat-title')!r}",
    )
    expect(page.locator("#chat-list .item", has_text="Renamed Rust Thread").count() == 1, "kept target chat in list")


def test_audit987_documents_detail_scope_race(env) -> None:
    """Switching documents while toggleScope is in flight keeps the newly selected document."""
    page = env.open()
    env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)

    page.locator("#doc-rows .doc-row", has_text="AWS Europe Invoice March 2026").first.click()
    wait_until(
        lambda: (
            page.locator("#doc-detail-body").is_visible()
            and "AWS Europe Invoice March 2026" in page.inner_text("#doc-detail-title")
        ),
        "opened first document",
    )

    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/scope", ""])
    page.click("#doc-scope")
    _wait_gate_held(page)

    if env.phone and page.locator("#doc-back").is_visible():
        page.click("#doc-back")
        page.wait_for_selector("#doc-rows .doc-row", state="visible", timeout=WAIT)
    page.locator("#doc-rows .doc-row", has_text="Electricity Invoice March 2025").first.click()
    wait_until(
        lambda: "Electricity Invoice March 2025" in page.inner_text("#doc-detail-title"),
        "switched to second document",
    )
    second_title = page.inner_text("#doc-detail-title").strip()

    _release_and_settle(page)
    got_title = page.inner_text("#doc-detail-title").strip()
    expect(got_title == second_title, f"stale doc toggleScope overwrote detail view: {got_title!r} != {second_title!r}")


def test_audit987_graph_pin_and_sources_scope_races(env) -> None:
    """Switching graph entity during pin or source during toggleScope never clobbers the active inspector."""
    page = env.open()
    if env.phone:
        env.to_list(page)
    page.click("#knowledge-open")
    page.wait_for_selector("#knowledge-main", state="visible", timeout=WAIT)
    if not env.phone:
        page.wait_for_selector("#kg-svg .kg-node", state="attached", timeout=WAIT)
        page.click("#kg-mode-index")
    page.wait_for_selector("#kg-index-inner .kg-index-row", timeout=WAIT)
    items = page.locator("#kg-index-inner .kg-index-row")
    expect(items.count() >= 2, "expected at least two knowledge entities")

    items.nth(0).click()
    page.wait_for_selector("#kg-inspector:not([hidden])", timeout=WAIT)
    first_entity = page.inner_text("#kg-insp-title").strip()

    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/pin", "POST"])
    page.click("#kg-insp-pin")
    _wait_gate_held(page)

    if env.phone:
        page.click("#kg-insp-close")
    items.nth(1).click()
    wait_until(lambda: page.inner_text("#kg-insp-title").strip() != first_entity, "switched knowledge entity")
    second_entity = page.inner_text("#kg-insp-title").strip()

    _release_and_settle(page)
    expect(
        page.inner_text("#kg-insp-title").strip() == second_entity,
        f"stale togglePin overwrote inspector: {page.inner_text('#kg-insp-title')!r}",
    )

    if env.phone:
        page.click("#kg-insp-close")
        page.click("#kg-back")
    env.to_list(page)
    page.click("#tab-sources")
    page.wait_for_selector("#src-list .src", timeout=WAIT)
    srcs = page.locator("#src-list .src")
    expect(srcs.count() >= 2, "expected at least two seeded sources")

    srcs.nth(0).click()
    page.wait_for_selector("#src-body:not([hidden])", timeout=WAIT)
    first_src = page.inner_text("#src-title").strip()

    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/sources/", ""])
    page.click("#src-scope")
    _wait_gate_held(page)

    if env.phone and page.locator("#src-back").is_visible():
        page.click("#src-back")
    srcs.nth(1).click()
    wait_until(lambda: page.inner_text("#src-title").strip() != first_src, "switched to second source")
    second_src = page.inner_text("#src-title").strip()

    _release_and_settle(page)
    expect(
        page.inner_text("#src-title").strip() == second_src,
        f"stale source toggleScope overwrote active source: {page.inner_text('#src-title')!r}",
    )


def test_audit987_batch_jobs_report_close_race(env) -> None:
    """Closing the batch-job report while loadReport() is in flight keeps the report closed."""
    page = env.open()
    with urllib.request.urlopen(f"http://127.0.0.1:{env.fx.control}/batch-folder", timeout=5) as resp:
        folder = resp.read().decode("utf-8").strip()

    if env.phone:
        env.to_list(page)
        page.click("#scheduled-open-phone")
    else:
        page.click("#scheduled-open")
    page.wait_for_selector("#scheduled-main", state="visible", timeout=WAIT)
    page.click("#sched-filter-batch")
    page.wait_for_selector("#batch-jobs-pane:not([hidden])", timeout=WAIT)

    page.click("#btn-sched-new")
    page.wait_for_selector("#sched-drawer:not([hidden])", timeout=WAIT)
    page.click("#sched-mode-batch")
    page.fill("#bj-folder", folder)
    page.select_option("#bj-schedule", "now")
    page.click("#bj-start-btn")
    page.wait_for_selector("#bj-list .bj-job", timeout=WAIT)
    wait_until(lambda: "4 / 4" in page.inner_text("#bj-list .bj-job"), "batch job completed")

    page.locator("#bj-list .bj-job button", has_text="Inspect report").first.click()
    page.wait_for_selector("#bj-report:not([hidden])", timeout=WAIT)

    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/batch-jobs/", "GET"])
    page.click('#bj-report-filters .bj-chip[data-status="done"]')
    _wait_gate_held(page)

    page.click("#bj-report-close")
    wait_until(lambda: page.locator("#bj-report").is_hidden(), "report closed before stale response")

    _release_and_settle(page)
    expect(page.locator("#bj-report").is_hidden(), "stale loadReport must not reopen a closed batch report")


def test_audit987_german_compact_queue_and_chart_dialog_i18n(env) -> None:
    """chat-compact, chat-queue, and canvas-chart-dialog render localized German strings with zero English leaks."""
    page = env.open()
    _switch_to_german(page, env)

    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)

    env.fx.engine("overflow")
    page.fill("#input", "Kontext zusammenfassen")
    page.click("#send")
    page.wait_for_selector("#compact-recovery:not([hidden])", timeout=WAIT)
    expect(
        "Fr\u00fchere Nachrichten werden zusammengefasst" in page.inner_text("#recovery-text"),
        f"compact summarizing text not German: {page.inner_text('#recovery-text')!r}",
    )
    page.wait_for_selector(".compact-divider", timeout=WAIT)
    divider_text = page.locator(".compact-divider").inner_text()
    expect("Fr\u00fchere Nachrichten zusammengefasst" in divider_text, f"divider label not German: {divider_text!r}")

    env.fx.engine("overflow-hard")
    page.fill("#input", "Zu lange Nachricht")
    page.click("#send")
    page.wait_for_selector("#compact-new:visible", timeout=WAIT)
    too_long = page.inner_text("#recovery-text")
    expect("Diese Nachricht ist zu lang" in too_long, f"too-long alert not German: {too_long!r}")

    env.fx.engine("slow")
    env.fx.slow_hold(prefill=False, tail=True)
    page.fill("#input", "Erste Streaming-Frage")
    page.click("#send")
    page.wait_for_selector("#stop:visible", timeout=WAIT)
    page.fill("#input", "Erste Warteschlange")
    page.click("#send")
    page.fill("#input", "Zweite Warteschlange")
    page.click("#send")
    page.wait_for_selector("#queue-more:not([hidden])", timeout=WAIT)
    more_text = page.inner_text("#queue-more")
    expect("(+1 weitere)" in more_text, f"queue-more counter not German: {more_text!r}")
    page.click("#stop")

    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=WAIT)
        page.click("#cv-add-sheet")
    else:
        page.click("#chat-more-btn")
        page.click("#cv-add")
    page.wait_for_selector("#wgt-dialog[open]", timeout=WAIT)
    page.select_option("#wgt-type", "chart")
    wait_until(lambda: page.locator("#wgt-source option").count() >= 1, "chart source selector populated")
    first_opt = page.locator("#wgt-source option").first.inner_text()
    expect(first_opt == "Tabelle w\u00e4hlen", f"chart source placeholder not German: {first_opt!r}")
    page.fill("#wgt-title", "Umsatz")
    page.select_option("#wgt-source", "")
    page.click('#wgt-form button[type="submit"]')
    wait_until(lambda: not page.locator("#wgt-error").is_hidden(), "chart error shown")
    err_text = page.inner_text("#wgt-error")
    expect("W\u00e4hle eine Tabelle aus Quellen" in err_text, f"chart error not German: {err_text!r}")


AUDIT_987 = [
    test_audit987_chat_rename_and_delete_races,
    test_audit987_documents_detail_scope_race,
    test_audit987_graph_pin_and_sources_scope_races,
    test_audit987_batch_jobs_report_close_race,
    test_audit987_german_compact_queue_and_chart_dialog_i18n,
]
