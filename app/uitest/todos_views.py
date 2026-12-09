# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for Issue #637: Unified Ultra-Calm Workspace Todos."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000

# Checks WCAG 2.2 AA contrast (>= 4.5:1) for visible text and ::placeholder inside #view-todos.
WCAG_TODOS_JS = """
() => {
  const parseRgb = (str) => {
    const m = str.match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([\\d.]+))?\\)/);
    return m ? [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])] : null;
  };
  const blend = (fg, bg) => {
    const a = fg[3];
    return [
      fg[0] * a + bg[0] * (1 - a),
      fg[1] * a + bg[1] * (1 - a),
      fg[2] * a + bg[2] * (1 - a),
      1,
    ];
  };
  const lum = (rgb) => {
    const f = (c) => {
      const s = c / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * f(rgb[0]) + 0.7152 * f(rgb[1]) + 0.0722 * f(rgb[2]);
  };
  const ratio = (a, b) => {
    const l1 = Math.max(lum(a), lum(b));
    const l2 = Math.min(lum(a), lum(b));
    return (l1 + 0.05) / (l2 + 0.05);
  };
  const effectiveBg = (el) => {
    let cur = el;
    const layers = [];
    while (cur && cur.nodeType === 1) {
      const c = parseRgb(getComputedStyle(cur).backgroundColor);
      if (c && c[3] > 0) layers.push(c);
      if (c && c[3] === 1) break;
      cur = cur.parentElement;
    }
    let out = [255, 255, 255, 1];
    for (let i = layers.length - 1; i >= 0; i--) out = blend(layers[i], out);
    return out;
  };
  const fails = [];
  const root = document.getElementById("view-todos");
  for (const el of root.querySelectorAll("*")) {
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0 || el.closest("[hidden], .sr")) continue;
    const st = getComputedStyle(el);
    if (st.visibility === "hidden" || Number(st.opacity) === 0) continue;
    const bg = effectiveBg(el);
    const hasText = [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim().length > 0);
    if (hasText) {
      const fg = parseRgb(st.color);
      if (fg) {
        const cr = ratio(blend(fg, bg), bg);
        if (cr < 4.5) fails.push(`${el.tagName.toLowerCase()}#${el.id}.${el.className} text=${cr.toFixed(2)}`);
      }
    }
    if ((el.tagName === "INPUT" || el.tagName === "TEXTAREA") && el.placeholder) {
      const pFg = parseRgb(getComputedStyle(el, "::placeholder").color);
      if (pFg) {
        const cr = ratio(blend(pFg, bg), bg);
        if (cr < 4.5) fails.push(`${el.tagName.toLowerCase()}#${el.id} placeholder=${cr.toFixed(2)}`);
      }
    }
  }
  return fails;
}
"""


def _open_todos(env, page) -> None:
    if env.phone:
        env.to_list(page)
    page.click("#tab-todos")
    page.wait_for_selector("#view-todos", state="visible", timeout=WAIT)
    wait_until(lambda: page.locator("#todo-scroll .todo-row").count() >= 2, "seeded today todos rendered")


def _select_view(env, page, view: str) -> None:
    if env.phone:
        page.click("#todo-phone-views")
        page.wait_for_selector("#panel-todos", state="visible", timeout=WAIT)
    page.click(f"[data-todo-view='{view}']")


def _visible_chat_inputs(page) -> list[str]:
    return page.evaluate(
        """() => ["todo-list-chat-input", "todo-chat-input", "todo-plan-input"].filter((id) => {
            const el = document.getElementById(id);
            if (!el) return false;
            const r = el.getBoundingClientRect();
            return r.width > 0 && r.height > 0 && !el.closest("[hidden]");
        })"""
    )


def _check_no_overflow(page, label: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{label}: horizontal overflow {wide}px")


def _seed_sync_notes(page) -> None:
    page.evaluate(
        """async () => {
          const h = {"X-Tona-App": "1", "Content-Type": "application/json"};
          await fetch("/api/notes/pages", {
            method: "POST", headers: h,
            body: JSON.stringify({
              parent: "", name: "Release Checklist",
              text: "# Release Checklist\\n\\n- [ ] Ship unified todos\\n",
            }),
          });
          await fetch("/api/notes/pages", {
            method: "POST", headers: h,
            body: JSON.stringify({
              parent: "", name: "Secret Private",
              text: "# Secret\\n\\n- [ ] Hidden private checkbox\\n",
            }),
          });
          await fetch("/api/notes/scope?path=Secret+Private", {
            method: "PATCH", headers: h,
            body: JSON.stringify({scope: "local"}),
          });
        }"""
    )


def _verify_note_sync(env, page) -> None:
    _seed_sync_notes(page)
    _select_view(env, page, "all")
    wait_until(lambda: "Ship unified todos" in page.inner_text("#todo-scroll"), "shared note checkbox aggregated")
    expect("Hidden private checkbox" not in page.inner_text("#todo-scroll"), "local note checkbox must never leak")
    note_row = page.locator("#todo-scroll .todo-row", has_text="Ship unified todos").first
    note_row.locator(".todo-chk").click()
    wait_until(lambda: "synced to note" in page.inner_text("#todo-toast").lower(), "toast confirms 2-way note sync")
    note_text = page.evaluate(
        "async () => {"
        "  const r = await fetch('/api/notes/page?path=Release+Checklist', {headers:{'X-Tona-App':'1'}});"
        "  return (await r.json()).text;"
        "}"
    )
    expect("- [x] Ship unified todos" in note_text, f"note markdown not updated: {note_text!r}")
    _select_view(env, page, "completed")
    wait_until(lambda: "Ship unified todos" in page.inner_text("#todo-scroll"), "completed note todo appears")


def _verify_detail_pane(page) -> None:
    page.locator("#todo-scroll .todo-row", has_text="Confirm Q2 handover slot").first.click()
    page.wait_for_selector("#todo-detail:not([hidden])", timeout=WAIT)
    expect(_visible_chat_inputs(page) == ["todo-chat-input"], f"only detail chat box: {_visible_chat_inputs(page)}")
    _check_no_overflow(page, "todos-detail")
    page.click("#todo-due-trigger")
    page.wait_for_selector("#todo-due-popover:not([hidden])", timeout=WAIT)
    page.locator("#todo-due-popover .todo-pop-item", has_text="Today").click()
    page.click("#todo-list-trigger")
    page.wait_for_selector("#todo-list-popover:not([hidden])", timeout=WAIT)
    page.locator("#todo-list-popover .todo-pop-item", has_text="Finance").click()
    wait_until(lambda: "Finance" in page.inner_text("#todo-list-trigger-text"), "list updated via popover")
    page.fill("#todo-subtask-input", "Double-check slides")
    page.press("#todo-subtask-input", "Enter")
    wait_until(lambda: "Double-check slides" in page.inner_text("#todo-subtask-list"), "subtask added")
    page.fill("#todo-chat-input", "Draft a short reply")
    page.click("#todo-chat-send")
    wait_until(lambda: "Western Australia" in page.inner_text("#todo-chat-thread"), "task AI streams answer")
    page.click("#todo-detail-close")
    wait_until(lambda: page.locator("#todo-detail").is_hidden(), "detail pane closed")
    expect(_visible_chat_inputs(page) == ["todo-list-chat-input"], "list chat box restored on detail close")


def test_todos_views_sync_and_detail(env) -> None:
    """Todos shows serene 2-column default, syncs Note checkboxes 2-way, and enforces single chat box."""
    page = env.open()
    console_errors: list[str] = []
    page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: console_errors.append(str(e)))

    _open_todos(env, page)
    _check_no_overflow(page, "todos-today")
    expect(page.locator("#todo-detail").is_hidden(), "detail pane starts hidden in serene 2-column mode")
    expect(_visible_chat_inputs(page) == ["todo-list-chat-input"], f"only list chat: {_visible_chat_inputs(page)}")
    expect(page.locator("#todo-detail select").count() == 0, "no native select dropdowns in detail pane")
    expect(page.locator("#panel-todos .btn-primary").count() == 0, "no duplicate dark primary button in left nav")
    if not env.phone:
        wait_until(lambda: page.locator("#rail-todo-count").is_visible(), "rail Today count badge visible")

    page.fill("#todo-quick-add-input", "Book train ticket tomorrow #Personal")
    wait_until(lambda: "Tomorrow" in page.inner_text("#todo-quick-add-hint"), "live quick-add hint shows Tomorrow")
    page.press("#todo-quick-add-input", "Enter")
    wait_until(lambda: page.locator("#todo-toast").is_visible(), "quick-add toast shown")
    _select_view(env, page, "upcoming")
    wait_until(lambda: "Book train ticket" in page.inner_text("#todo-scroll"), "new task appears in Upcoming")

    _verify_note_sync(env, page)
    _select_view(env, page, "today")
    page.fill("#todo-list-chat-input", "Which task should I start first?")
    page.click("#todo-list-chat-send")
    wait_until(lambda: "Western Australia" in page.inner_text("#todo-list-chat-thread"), "list chat streams answer")
    _verify_detail_pane(page)
    expect(not console_errors, f"console/page errors: {console_errors}")


def test_todos_plan_and_wcag_contrast(env) -> None:
    """Plan my day opens inline full-pane, refines and applies cleanly; Light and Dark pass WCAG 2.2 AA >= 4.5:1."""
    page = env.open()
    console_errors: list[str] = []
    page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: console_errors.append(str(e)))

    _open_todos(env, page)

    # Light mode WCAG contrast check on 2-column list.
    light_fails = page.evaluate(WCAG_TODOS_JS)
    expect(not light_fails, f"Light mode WCAG contrast < 4.5:1: {light_fails}")

    # Dark mode WCAG contrast check on 2-column list.
    page.evaluate("document.documentElement.dataset.theme = 'dark'")
    page.wait_for_timeout(50)
    dark_fails = page.evaluate(WCAG_TODOS_JS)
    expect(not dark_fails, f"Dark mode WCAG contrast < 4.5:1: {dark_fails}")

    # Open Plan my day full-pane workspace.
    if env.phone:
        page.click("#todo-phone-plan")
    else:
        page.click("#todo-plan-open")
    page.wait_for_selector("#todo-plan-workspace:not([hidden])", timeout=WAIT)
    wait_until(lambda: page.locator("#todo-plan-focus .todo-plan-item").count() >= 1, "plan focus items rendered")
    expect(
        _visible_chat_inputs(page) == ["todo-plan-input"], f"expected only plan input, got {_visible_chat_inputs(page)}"
    )
    _check_no_overflow(page, "todos-plan")

    # Dark mode WCAG check inside Plan my day.
    plan_dark_fails = page.evaluate(WCAG_TODOS_JS)
    expect(not plan_dark_fails, f"Plan dark mode WCAG contrast < 4.5:1: {plan_dark_fails}")

    # Refine plan & apply to Today.
    page.fill("#todo-plan-input", "focus on Finance")
    page.click("#todo-plan-send")
    wait_until(lambda: "focus on Finance" in page.inner_text("#todo-plan-hist"), "refinement turn displayed")
    page.click("#todo-plan-apply")
    wait_until(lambda: page.locator("#todo-plan-workspace").is_hidden(), "plan workspace closes after apply")
    wait_until(lambda: "applied" in page.inner_text("#todo-toast").lower(), "apply toast shown")

    expect(not console_errors, f"console/page errors: {console_errors}")


TODOS = [
    test_todos_views_sync_and_detail,
    test_todos_plan_and_wcag_contrast,
]
