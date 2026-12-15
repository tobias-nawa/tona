# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright regression tests for #1233: phone detail screen resets in Todos, Documents, and Notes."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000

NOTES_1233_MOCK_JS = """() => {
  const orig = window.fetch.bind(window);
  window.__origFetch1233Notes = orig;
  window.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : (input?.url || "");
    const method = (init?.method || "GET").toUpperCase();
    if (method === "GET" && url.includes("/api/notes/page") && url.includes("Undo+Target")) {
      const res = await orig(input, init);
      if (!res.ok) return res;
      const data = await res.json();
      data.edit = { task: "task-1233", label: "Created page" };
      return new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } });
    }
    if (method === "POST" && url === "/api/notes/undo-task") {
      await orig("/api/notes/delete", {
        method: "POST",
        headers: { "X-Tona-App": "1", "Content-Type": "application/json" },
        body: JSON.stringify({ path: "Undo Target", children: false }),
      });
      return new Response(
        JSON.stringify({ ok: true }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    if (method === "POST" && url === "/api/notes/chat") {
      await orig("/api/notes/delete", {
        method: "POST",
        headers: { "X-Tona-App": "1", "Content-Type": "application/json" },
        body: JSON.stringify({ path: "Chat Delete Me", children: false }),
      });
      const sse = 'event: delta\\ndata: {"text":"Deleted Chat Delete Me."}\\n\\n'
        + 'event: done\\ndata: {"changes":1,"task":"task-del"}\\n\\n';
      window.__chat1233Done = true;
      return new Response(sse, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
    return orig(input, init);
  };
}"""


def _open_tab(page, env, tab_id: str) -> None:
    if env.phone:
        env.to_list(page)
    page.click(tab_id)


def _select_todo_view(page, env, selector: str) -> None:
    if env.phone:
        page.click("#todo-phone-views")
        page.wait_for_selector("#panel-todos", state="visible", timeout=WAIT)
    page.click(selector)


def _assert_todo_back_to_list(page, env, reason: str) -> None:
    wait_until(lambda: page.locator("#todo-detail").is_hidden(), f"{reason}: detail hides")
    if env.phone:
        wait_until(
            lambda: page.get_attribute("#view-todos", "data-phone-screen") == "list",
            f"{reason}: phone screen resets to list",
        )
        expect(page.locator("#todo-list-pane").is_visible(), f"{reason}: list pane visible on phone")


def test_audit1233_todos_phone_detail_resets(env) -> None:
    """Completing, reopening, rescheduling, or moving an open task out of view returns phone to the task list."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    _open_tab(page, env, "#tab-todos")
    page.wait_for_selector("#view-todos", state="visible", timeout=WAIT)
    wait_until(lambda: page.locator("#todo-scroll .todo-row").count() >= 2, "seeded today todos loaded")

    # 1. Complete from detail pane while in Today view.
    page.locator("#todo-scroll .todo-row", has_text="Confirm Q2 handover slot with client").click()
    page.wait_for_selector("#todo-detail:not([hidden])", timeout=WAIT)
    page.click("#todo-detail-chk")
    _assert_todo_back_to_list(page, env, "complete in Today")

    # 2. Reopen from detail pane while in Completed view.
    _select_todo_view(page, env, '[data-todo-view="completed"]')
    wait_until(
        lambda: "Confirm Q2 handover slot with client" in page.inner_text("#todo-scroll"), "completed row listed"
    )
    page.locator("#todo-scroll .todo-row", has_text="Confirm Q2 handover slot with client").click()
    page.wait_for_selector("#todo-detail:not([hidden])", timeout=WAIT)
    page.click("#todo-detail-chk")
    _assert_todo_back_to_list(page, env, "reopen in Completed")

    # 3. Reschedule from detail pane out of Today view.
    _select_todo_view(page, env, '[data-todo-view="today"]')
    wait_until(lambda: "Review quarterly cloud invoice" in page.inner_text("#todo-scroll"), "today invoice task listed")
    page.locator("#todo-scroll .todo-row", has_text="Review quarterly cloud invoice").click()
    page.wait_for_selector("#todo-detail:not([hidden])", timeout=WAIT)
    page.click("#todo-due-trigger")
    page.wait_for_selector("#todo-due-popover:not([hidden])", timeout=WAIT)
    page.locator("#todo-due-popover .todo-pop-item", has_text="Next week").click()
    _assert_todo_back_to_list(page, env, "reschedule out of Today")

    # 4. Move from detail pane out of a project list view.
    _select_todo_view(page, env, '#todo-project-list button:has-text("Work")')
    wait_until(lambda: "Confirm Q2 handover slot with client" in page.inner_text("#todo-scroll"), "Work task listed")
    page.locator("#todo-scroll .todo-row", has_text="Confirm Q2 handover slot with client").click()
    page.wait_for_selector("#todo-detail:not([hidden])", timeout=WAIT)
    page.click("#todo-list-trigger")
    page.wait_for_selector("#todo-list-popover:not([hidden])", timeout=WAIT)
    page.locator("#todo-list-popover .todo-pop-item", has_text="Personal").click()
    _assert_todo_back_to_list(page, env, "move out of Work list")
    expect(not errors, f"unexpected pageerrors: {errors}")


def _assert_doc_returned_to_list(page, env, reason: str, expect_empty_desktop: bool = False) -> None:
    if env.phone:
        wait_until(
            lambda: page.get_attribute("#app", "data-screen") == "documents",
            f"{reason}: phone screen returns to documents list",
        )
        expect(page.locator("#doc-list-main").is_visible(), f"{reason}: list visible on phone")
        expect(page.locator("#doc-detail-body").is_hidden(), f"{reason}: stale detail body cleared")
    elif expect_empty_desktop:
        wait_until(lambda: page.locator("#doc-detail-empty").is_visible(), f"{reason}: empty detail shown on desktop")


def test_audit1233_documents_phone_detail_resets(env) -> None:
    """Moving out of folder, clearing deadline, and keep_existing duplicate reset phone to Documents list."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    _open_tab(page, env, "#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)

    # 1. Move sole document out of Manuals/Workshop -> Finance/Tax (folder becomes empty).
    page.locator('#doc-folder-tree [data-folder-path="Manuals/Workshop"]').click()
    wait_until(lambda: page.inner_text("#doc-list-title") == "Manuals / Workshop", "Manuals/Workshop selected")
    page.locator("#doc-rows .doc-row", has_text="Helios-9 Compressor Manual").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    page.click("#doc-folder-crumb")
    page.wait_for_selector("#doc-folder-popover:not([hidden])", timeout=WAIT)
    page.locator("#doc-folder-popover .doc-pop-item", has_text="Finance / Tax").click()
    _assert_doc_returned_to_list(page, env, "move last doc out of folder", expect_empty_desktop=True)

    # 2. Move one of multiple documents out of Finance/Tax (folder stays non-empty).
    page.locator('#doc-folder-tree [data-folder-path="Finance/Tax"]').click()
    wait_until(lambda: page.locator("#doc-rows .doc-row").count() >= 2, "Finance/Tax has >= 2 docs")
    page.locator("#doc-rows .doc-row", has_text="Helios-9 Compressor Manual").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    page.click("#doc-folder-crumb")
    page.wait_for_selector("#doc-folder-popover:not([hidden])", timeout=WAIT)
    page.locator("#doc-folder-popover .doc-pop-item", has_text="Cloud / AWS").click()
    _assert_doc_returned_to_list(page, env, "move doc out of non-empty folder")
    if not env.phone:
        wait_until(
            lambda: "Helios-9" not in page.inner_text("#doc-detail-title"),
            "desktop selects next remaining document in folder",
        )

    # 3. Clear deadline while in Deadlines view.
    page.click('[data-doc-view="deadlines"]')
    wait_until(lambda: page.inner_text("#doc-list-title") == "Deadlines", "Deadlines view selected")
    page.locator("#doc-rows .doc-row").first.click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    page.click("#doc-more-btn")
    page.wait_for_selector("#doc-more-menu:not([hidden])", timeout=WAIT)
    page.click("#doc-act-edit")
    page.wait_for_selector("#doc-form:not([hidden])", timeout=WAIT)
    page.fill("#doc-f-deadline", "")
    page.click("#doc-detail-save")
    _assert_doc_returned_to_list(page, env, "clear deadline in Deadlines")

    # 4. Resolve duplicate with keep_existing in Needs attention (other attention item still remains).
    page.click('[data-doc-view="attention"]')
    wait_until(lambda: page.inner_text("#doc-list-title") == "Needs attention", "Needs attention selected")
    page.locator("#doc-rows .doc-row", has_text="AWS Europe Invoice March 2026").first.click()
    page.wait_for_selector("#doc-attention-box:not([hidden])", timeout=WAIT)
    page.click("#doc-dup-keep-existing")
    wait_until(lambda: page.inner_text("#doc-count-attention") == "1", "duplicate removed from attention count")
    _assert_doc_returned_to_list(page, env, "resolveDuplicate keep_existing")
    expect(not errors, f"unexpected pageerrors: {errors}")


def test_audit1233_notes_phone_detail_resets(env) -> None:
    """Phone Notes returns to tree when open page disappears via afterModel() or when backing out of note chat."""
    if not env.phone:
        return
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    page.evaluate(
        """async () => {
          const h = { "X-Tona-App": "1", "Content-Type": "application/json" };
          await fetch("/api/notes/pages", {
            method: "POST", headers: h,
            body: JSON.stringify({ parent: "", name: "Undo Target", text: "# Undo Target\\nAI draft" }),
          });
          await fetch("/api/notes/pages", {
            method: "POST", headers: h,
            body: JSON.stringify({ parent: "", name: "Chat Delete Me", text: "# Chat Delete Me\\nTemp note" }),
          });
        }"""
    )
    page.evaluate(NOTES_1233_MOCK_JS)

    _open_tab(page, env, "#tab-notes")
    page.wait_for_selector("#note-tree >> text=Undo Target", timeout=WAIT)

    # 1. Undoing AI edit from note screen removes open page and returns phone to notes tree.
    page.click("#note-tree >> text=Undo Target")
    page.wait_for_selector("#note-mark:not([hidden])", timeout=WAIT)
    expect(page.get_attribute("#app", "data-screen") == "note", "opened Undo Target on note screen")
    page.click("#note-mark-undo")
    wait_until(lambda: page.get_attribute("#app", "data-screen") == "notes", "afterModel resets note screen to notes")
    expect(page.locator("#panel-notes").is_visible(), "notes tree visible after AI undo removes open page")

    # 2. Model deletes open page during note chat -> stays on notechat -> #note-chat-back returns to notes tree.
    page.click("#note-tree >> text=Chat Delete Me")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    page.click("#note-ask")
    wait_until(lambda: page.get_attribute("#app", "data-screen") == "notechat", "entered note chat")
    page.fill("#note-chat-input", "Delete this note")
    page.click("#note-chat-send")
    wait_until(
        lambda: (
            page.evaluate("() => Boolean(window.__chat1233Done)")
            and page.locator("#note-chat-stop").is_hidden()
            and page.locator("#note-tree >> text=Chat Delete Me").count() == 0
        ),
        "chat stream finished and afterModel cleared deleted page",
    )
    expect(page.get_attribute("#app", "data-screen") == "notechat", "chat stays on screen until user taps Back")
    page.click("#note-chat-back")
    wait_until(lambda: page.get_attribute("#app", "data-screen") == "notes", "#note-chat-back returns to notes tree")
    expect(page.locator("#panel-notes").is_visible(), "notes tree visible after backing out of chat for deleted page")

    # 3. When open page still exists, #note-chat-back still returns to the note screen.
    page.click("#note-tree >> text=Reading list")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    page.click("#note-ask")
    wait_until(lambda: page.get_attribute("#app", "data-screen") == "notechat", "entered note chat for Reading list")
    page.click("#note-chat-back")
    wait_until(lambda: page.get_attribute("#app", "data-screen") == "note", "#note-chat-back returns to existing note")
    expect(page.locator("#note-body").is_visible(), "Reading list note body visible")

    page.evaluate("() => { window.fetch = window.__origFetch1233Notes; }")
    expect(not errors, f"unexpected pageerrors: {errors}")


AUDIT_1233 = [
    test_audit1233_todos_phone_detail_resets,
    test_audit1233_documents_phone_detail_resets,
    test_audit1233_notes_phone_detail_resets,
]
