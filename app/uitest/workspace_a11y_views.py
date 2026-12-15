# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright regression tests for workspace error notices and keyboard navigation in Notes, Documents, and Todos."""

from __future__ import annotations

from contrast import assert_wcag_contrast
from harness import expect, settle, wait_until

WAIT = 15000


def _no_hscroll(page, label: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{label}: page scrolls sideways by {wide}px")


def _open_tab(page, env, tab_sel: str) -> None:
    if env.phone:
        env.to_list(page)
    page.click(tab_sel)


def _assert_notice_visible(page, sel: str, expected: str, label: str) -> None:
    wait_until(
        lambda: page.evaluate(
            """([s, needle]) => {
              const el = document.querySelector(s);
              if (!el || el.hidden) return false;
              const r = el.getBoundingClientRect();
              return r.width > 0 && r.height > 0 && el.textContent.includes(needle);
            }""",
            [sel, expected],
        ),
        f"{label}: {sel} visible with {expected!r}",
    )
    _no_hscroll(page, label)
    assert_wcag_contrast(page, f"{label}-light")
    page.emulate_media(color_scheme="dark")
    settle()
    assert_wcag_contrast(page, f"{label}-dark")
    page.emulate_media(color_scheme="light")
    settle()


def _check_notes_notice(page, env) -> None:
    _open_tab(page, env, "#tab-notes")
    page.wait_for_selector("#view-notes", state="visible", timeout=WAIT)
    expect(page.locator("#note-body").is_hidden(), "notes starts with #note-body hidden")
    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__origFetchA11yNoteUndo = orig;
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            if (url.includes("/api/notes/undo") && (init?.method || "").toUpperCase() === "POST") {
              return new Response(JSON.stringify({ error: "not_found", message: "nothing to undo" }), {
                status: 404, headers: { "Content-Type": "application/json" },
              });
            }
            return orig(input, init);
          };
        }"""
    )
    page.click("#note-undo")
    _assert_notice_visible(page, "#note-notice", "Nothing to undo", f"notes-empty-undo-{env.tag}")
    page.evaluate("() => { window.fetch = window.__origFetchA11yNoteUndo; }")

    # Open a page and confirm save error notice stays visible on editor screen.
    page.locator("#note-tree .pgname").first.click()
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    wait_until(lambda: page.locator("#note-notice").is_hidden(), "opening a note clears prior notice")
    page.click("#note-edit")
    page.fill("#note-editor", "Temporary unsaved edit for failure check")
    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__origFetchA11yNote = orig;
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            if (url.includes("/api/notes/page") && (init?.method || "").toUpperCase() === "PUT") {
              return new Response(JSON.stringify({ error: "save_failed", message: "Simulated note save failure" }), {
                status: 500, headers: { "Content-Type": "application/json" },
              });
            }
            return orig(input, init);
          };
        }"""
    )
    page.click("#note-save")
    _assert_notice_visible(page, "#note-notice", "Simulated note save failure", f"notes-save-fail-{env.tag}")
    page.evaluate("() => { window.fetch = window.__origFetchA11yNote; }")
    page.click("#note-save")
    wait_until(lambda: page.locator("#note-notice").is_hidden(), "saving note again clears error")


def _check_documents_notice(page, env) -> None:
    _open_tab(page, env, "#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__origFetchA11yDoc = orig;
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            const method = (init?.method || "GET").toUpperCase();
            if (url.includes("/api/documents/reorganize/propose") && method === "POST") {
              const docs = [{ title: "Invoice", moved: true, from: "Finance" }];
              const tree = [{ path: "Archive", is_new: false, count: 1, docs }];
              return new Response(JSON.stringify({
                explanation: "Proposed test layout",
                preferences: "",
                moves: [{ doc_id: "d1", from: "Finance", to: "Archive" }],
                proposed_tree: tree,
              }), { status: 200, headers: { "Content-Type": "application/json" } });
            }
            if (url.includes("/api/documents/reorganize/apply") && method === "POST") {
              return new Response(JSON.stringify({ error: "apply_failed", message: "Simulated reorg apply failure" }), {
                status: 500, headers: { "Content-Type": "application/json" },
              });
            }
            if (url.endsWith("/undo") && url.includes("/api/documents/") && method === "POST") {
              const body = JSON.stringify({ error: "undo_failed", message: "Simulated document detail failure" });
              return new Response(body, { status: 500, headers: { "Content-Type": "application/json" } });
            }
            return orig(input, init);
          };
        }"""
    )
    page.click("#doc-reorg-btn")
    page.wait_for_selector("#doc-reorg-workspace:not([hidden])", timeout=WAIT)
    wait_until(lambda: not page.locator("#doc-reorg-apply").is_disabled(), "reorg apply button enabled")
    page.click("#doc-reorg-apply")
    expect(page.locator("#doc-list-main").is_hidden(), "document list pane stays hidden in reorganize mode")
    _assert_notice_visible(page, "#doc-notice", "Simulated reorg apply failure", f"docs-reorg-fail-{env.tag}")

    page.click("#doc-reorg-cancel")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.locator("#doc-rows .doc-row", has_text="Helios-9 Compressor Manual").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    page.click("#doc-more-btn")
    page.wait_for_selector("#doc-more-menu:not([hidden])", timeout=WAIT)
    page.click("#doc-act-undo")
    _assert_notice_visible(page, "#doc-notice", "Simulated document detail failure", f"docs-detail-fail-{env.tag}")
    page.evaluate("() => { window.fetch = window.__origFetchA11yDoc; }")


def _check_todos_notice(page, env) -> None:
    _open_tab(page, env, "#tab-todos")
    page.wait_for_selector("#view-todos", state="visible", timeout=WAIT)
    wait_until(lambda: page.locator("#todo-scroll .todo-row").count() >= 1, "seeded todos rendered")
    page.locator("#todo-scroll .todo-row .todo-main").first.click()
    page.wait_for_selector("#todo-detail:not([hidden])", timeout=WAIT)
    if env.phone:
        expect(
            page.get_attribute("#view-todos", "data-phone-screen") == "detail", "phone switched to todo detail screen"
        )
        expect(page.locator("#todo-list-pane").is_hidden(), "phone hides todo list pane on detail screen")
    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__origFetchA11yTodo = orig;
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            if (url.includes("/api/todos/") && url.endsWith("/toggle")) {
              const body = JSON.stringify({ error: "toggle_failed", message: "Simulated todo toggle failure" });
              return new Response(body, { status: 500, headers: { "Content-Type": "application/json" } });
            }
            return orig(input, init);
          };
        }"""
    )
    page.click("#todo-detail-chk")
    _assert_notice_visible(page, "#todo-notice", "Simulated todo toggle failure", f"todos-detail-fail-{env.tag}")
    page.evaluate("() => { window.fetch = window.__origFetchA11yTodo; }")


def test_workspace_notices_visible_across_hidden_views(env) -> None:
    """Error notices in Notes, Documents, and Todos stay visible when inner/list panes are hidden."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))
    _check_notes_notice(page, env)
    _check_documents_notice(page, env)
    _check_todos_notice(page, env)
    expect(not errors, f"unexpected pageerrors: {errors}")


def _check_docs_keyboard(page, env) -> None:
    _open_tab(page, env, "#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)

    # Folder chevrons are sibling <button> elements reachable and toggleable by keyboard.
    chev_info = page.evaluate(
        """() => {
          const chev = document.querySelector('#doc-folder-tree .doc-chev-btn');
          if (!chev) return null;
          return {
            tag: chev.tagName,
            type: chev.getAttribute('type'),
            nestedInBtn: Boolean(chev.closest('.doc-tree-btn')),
            expanded: chev.getAttribute('aria-expanded'),
            label: chev.getAttribute('aria-label') || '',
            path: chev.dataset.folderToggle || '',
          };
        }"""
    )
    expect(chev_info is not None, "folder tree renders at least one expandable folder chevron")
    expect(chev_info["tag"] == "BUTTON" and chev_info["type"] == "button", f"chevron must be <button>: {chev_info}")
    expect(not chev_info["nestedInBtn"], f"chevron must be sibling, not nested in .doc-tree-btn: {chev_info}")
    expect(len(chev_info["label"]) > 0, f"chevron needs non-empty aria-label: {chev_info}")
    toggle_path = chev_info["path"]
    chev_sel = f'#doc-folder-tree [data-folder-toggle="{toggle_path}"]'
    page.locator(chev_sel).focus()
    page.keyboard.press("Enter")
    wait_until(lambda: page.get_attribute(chev_sel, "aria-expanded") == "false", "Enter collapses folder subtree")
    focused_after = page.evaluate("document.activeElement?.dataset?.folderToggle || ''")
    expect(focused_after == toggle_path, f"focus stays on chevron after collapse: got {focused_after!r}")
    page.keyboard.press("Space")
    wait_until(lambda: page.get_attribute(chev_sel, "aria-expanded") == "true", "Space re-expands folder subtree")

    # Document rows are keyboard-focusable and activate with Enter and Space.
    row_manual = page.locator("#doc-rows .doc-row", has_text="Helios-9 Compressor Manual").first
    expect(row_manual.get_attribute("tabindex") == "0", "doc row has tabindex=0")
    expect(row_manual.get_attribute("role") == "button", "doc row has role=button")
    row_manual.focus()
    page.keyboard.press("Enter")
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    wait_until(
        lambda: "Helios-9 Compressor Manual" in page.inner_text("#doc-detail-title"), "Enter opens document detail"
    )
    if env.phone and page.locator("#doc-back").is_visible():
        page.click("#doc-back")
        page.wait_for_selector("#doc-rows .doc-row", state="visible", timeout=WAIT)
    row_elec = page.locator("#doc-rows .doc-row", has_text="Electricity Invoice March 2025").first
    row_elec.focus()
    page.keyboard.press("Space")
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    wait_until(
        lambda: "Electricity Invoice March 2025" in page.inner_text("#doc-detail-title"), "Space opens document detail"
    )
    _no_hscroll(page, f"docs-kbd-{env.tag}")


def _check_todos_keyboard(page, env) -> None:
    _open_tab(page, env, "#tab-todos")
    page.wait_for_selector("#view-todos", state="visible", timeout=WAIT)
    wait_until(lambda: page.locator("#todo-scroll .todo-row").count() >= 1, "todos rendered")

    btn_info = page.evaluate(
        """() => {
          const btn = document.querySelector('#todo-scroll .todo-row .todo-main');
          if (!btn) return null;
          return { tag: btn.tagName, type: btn.getAttribute('type'), expanded: btn.getAttribute('aria-expanded') };
        }"""
    )
    expect(
        btn_info is not None and btn_info["tag"] == "BUTTON" and btn_info["type"] == "button",
        f".todo-main is button: {btn_info}",
    )
    first_main = page.locator("#todo-scroll .todo-row .todo-main").first
    first_title = first_main.locator(".todo-title").inner_text().strip()
    first_main.focus()
    page.keyboard.press("Enter")
    page.wait_for_selector("#todo-detail:not([hidden])", timeout=WAIT)
    wait_until(lambda: page.input_value("#todo-detail-title").strip() == first_title, "Enter opens todo detail")
    if env.phone:
        page.click("#todo-detail-close")
        wait_until(lambda: page.locator("#todo-detail").is_hidden(), "phone closes todo detail")
        first_main = page.locator("#todo-scroll .todo-row .todo-main").first
        first_main.focus()
        page.keyboard.press("Space")
        page.wait_for_selector("#todo-detail:not([hidden])", timeout=WAIT)
    else:
        expect(
            page.locator("#todo-scroll .todo-row .todo-main").first.get_attribute("aria-expanded") == "true",
            "aria-expanded reflects open detail",
        )
        page.keyboard.press("Space")
        wait_until(lambda: page.locator("#todo-detail").is_hidden(), "Space toggles todo detail closed on desktop")
    _no_hscroll(page, f"todos-kbd-{env.tag}")
    assert_wcag_contrast(page, f"todos-kbd-light-{env.tag}")
    page.emulate_media(color_scheme="dark")
    settle()
    assert_wcag_contrast(page, f"todos-kbd-dark-{env.tag}")
    page.emulate_media(color_scheme="light")
    settle()


def test_workspace_keyboard_navigation_docs_and_todos(env) -> None:
    """Documents rows, nested folder chevrons, and Todos rows are reachable and activatable by keyboard."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))
    _check_docs_keyboard(page, env)
    _check_todos_keyboard(page, env)
    expect(not errors, f"unexpected pageerrors: {errors}")


WORKSPACE_A11Y = [
    test_workspace_notices_visible_across_hidden_views,
    test_workspace_keyboard_navigation_docs_and_todos,
]
