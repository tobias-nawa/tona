# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for issue #965: Notes.save() concurrent typing and WebUI async sequence guards."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000

_INSTALL_FETCH_GATE_JS = """
([pattern, methodFilter]) => {
  if (!window.__origFetch965) window.__origFetch965 = window.fetch.bind(window);
  window.__gate965 = { armed: true, held: false, done: false, release: null };
  window.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : (input?.url || "");
    const method = (init?.method || (typeof input === "object" ? input?.method : "") || "GET").toUpperCase();
    const g = window.__gate965;
    if (g.armed && url.includes(pattern) && (!methodFilter || method === methodFilter)) {
      g.armed = false;
      g.held = true;
      const resp = await window.__origFetch965(input, init);
      await new Promise((resolve) => { g.release = resolve; });
      g.done = true;
      return resp;
    }
    return window.__origFetch965(input, init);
  };
}
"""

_RELEASE_FETCH_GATE_JS = """
async () => {
  const g = window.__gate965;
  if (g && g.release) g.release();
  await new Promise((r) => setTimeout(r, 60));
  if (window.__origFetch965) window.fetch = window.__origFetch965;
}
"""


def _wait_gate_held(page) -> None:
    wait_until(lambda: page.evaluate("() => Boolean(window.__gate965?.held)"), "gated fetch started")


def _release_and_settle(page) -> None:
    wait_until(lambda: page.evaluate("() => Boolean(window.__gate965?.release)"), "gated fetch response ready")
    page.evaluate(_RELEASE_FETCH_GATE_JS)
    wait_until(lambda: page.evaluate("() => Boolean(window.__gate965?.done)"), "gated fetch finished")


def _phone_nav_back(env, page, selector: str) -> None:
    if env.phone and page.locator(selector).is_visible():
        page.click(selector)


def test_audit965_notes_save_preserves_concurrent_typing(env) -> None:
    """Typing while Notes.save() is in flight preserves edits, updates rev, and keeps Save enabled."""
    page = env.open()
    env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    page.locator("#note-tree >> text=Reading list").click()
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    page.click("#note-edit")
    page.wait_for_selector("#note-editor:not([hidden])", timeout=WAIT)

    page.fill("#note-editor", "First draft before save")
    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/notes/page", "PUT"])
    page.click("#note-save")
    _wait_gate_held(page)

    page.fill("#note-editor", "First draft before save + concurrent typing")
    _release_and_settle(page)

    editor_val = page.input_value("#note-editor")
    expect(
        editor_val == "First draft before save + concurrent typing",
        f"concurrent typing lost after save completed: {editor_val!r}",
    )
    expect(not page.locator("#note-save").is_disabled(), "Save button must stay enabled while newer edits are unsaved")

    # A second save must succeed cleanly with the refreshed rev and clear dirty state.
    page.click("#note-save")
    wait_until(lambda: page.locator("#note-save").is_disabled(), "second save clears dirty state")
    expect(page.locator("#note-notice").is_hidden(), "second save must not show a rev conflict error")
    expect(
        page.input_value("#note-editor") == "First draft before save + concurrent typing",
        "editor retains final saved text",
    )


def _verify_documents_open_race(env, page) -> None:
    env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    rows = page.locator("#doc-rows .doc-row")
    expect(rows.count() >= 2, "expected at least 2 seeded documents")
    second_title = rows.nth(1).locator(".doc-row-title").inner_text().strip()

    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/documents/", "GET"])
    rows.nth(0).click()
    _wait_gate_held(page)
    _phone_nav_back(env, page, "#doc-back")
    rows.nth(1).click()
    wait_until(lambda: second_title in page.inner_text("#doc-detail-title"), "second document loaded")

    _release_and_settle(page)
    got = page.inner_text("#doc-detail-title").strip()
    expect(second_title in got, f"stale Documents.open overwrote selection: got {got!r}, want {second_title!r}")
    _phone_nav_back(env, page, "#doc-back")
    _phone_nav_back(env, page, "#doc-list-back")


def _verify_sources_pick_race(env, page) -> None:
    env.to_list(page)
    page.click("#tab-sources")
    page.wait_for_selector("#src-list .src", timeout=WAIT)
    items = page.locator("#src-list .src")
    expect(items.count() >= 2, "expected at least 2 seeded sources")
    second_name = items.nth(1).inner_text().splitlines()[0].strip()

    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/sources/", "GET"])
    items.nth(0).click()
    _wait_gate_held(page)
    _phone_nav_back(env, page, "#src-back")
    items.nth(1).click()
    wait_until(lambda: second_name in page.inner_text("#src-title"), "second source loaded")

    _release_and_settle(page)
    got = page.inner_text("#src-title").strip()
    expect(second_name in got, f"stale Sources.pick overwrote selection: got {got!r}, want {second_name!r}")
    _phone_nav_back(env, page, "#src-back")


def _verify_todos_refresh_race(env, page) -> None:
    env.to_list(page)
    page.click("#tab-todos")
    page.wait_for_selector("#view-todos", state="visible", timeout=WAIT)
    wait_until(lambda: page.locator("#todo-scroll .todo-row").count() >= 1, "seeded todos rendered")

    if env.phone:
        page.click("#todo-phone-views")
        page.wait_for_selector("#panel-todos", state="visible", timeout=WAIT)
    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/todos", "GET"])
    page.click("[data-todo-view='completed']")
    _wait_gate_held(page)
    if env.phone:
        page.click("#todo-phone-views")
        page.wait_for_selector("#panel-todos", state="visible", timeout=WAIT)
    page.click("[data-todo-view='today']")
    wait_until(lambda: "Today" in page.inner_text("#todo-list-title"), "Today view loaded")

    _release_and_settle(page)
    title = page.inner_text("#todo-list-title")
    expect("Today" in title, f"stale Todos.refresh overwrote Today view: {title!r}")
    expect(page.locator("#todo-scroll .todo-row").count() >= 1, "stale empty Completed list overwrote Today rows")


def _verify_graph_select_race(env, page) -> None:
    if env.phone:
        page.click("#todo-phone-views")
        page.wait_for_selector("#panel-todos", state="visible", timeout=WAIT)
        page.click("#tab-chats")
    page.click("#knowledge-open")
    page.wait_for_selector("#knowledge-main", state="visible", timeout=WAIT)
    row_sel = "#kg-index-inner .kg-index-row" if env.phone else "#kg-entity-list .kg-ent-row"
    page.wait_for_selector(row_sel, state="visible", timeout=WAIT)
    rows = page.locator(row_sel)
    expect(rows.count() >= 2, "expected at least 2 seeded knowledge entities")
    name_sel = ".kg-index-name" if env.phone else ".kg-ent-name"
    second_name = rows.nth(1).locator(name_sel).inner_text().strip()

    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/knowledge/entities/", "GET"])
    rows.nth(0).click()
    _wait_gate_held(page)
    _phone_nav_back(env, page, "#kg-insp-close")
    rows.nth(1).click()
    wait_until(lambda: second_name in page.inner_text("#kg-insp-title"), "second entity inspector loaded")

    _release_and_settle(page)
    got = page.inner_text("#kg-insp-title").strip()
    expect(second_name in got, f"stale KnowledgeGraph.select overwrote inspector: got {got!r}, want {second_name!r}")


def test_audit965_stale_async_response_races(env) -> None:
    """Out-of-order responses never overwrite newer Documents, Sources, Todos, or Knowledge Graph selections."""
    page = env.open()
    _verify_documents_open_race(env, page)
    _verify_sources_pick_race(env, page)
    _verify_todos_refresh_race(env, page)
    _verify_graph_select_race(env, page)


AUDIT_965 = [
    test_audit965_notes_save_preserves_concurrent_typing,
    test_audit965_stale_async_response_races,
]
