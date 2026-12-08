# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for the Canvas Calculator widget: live preview, Enter commit, ans chaining, reload, and copy."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def _open_chat_canvas(env, page) -> tuple[str, str]:
    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=WAIT)
        return "#canvas-sheet", "#cv-add-calc-sheet"
    page.click("#canvas-toggle")
    page.wait_for_selector("#canvas-pane .widget", timeout=WAIT)
    return "#canvas-pane", "#cv-add-calc"


def _commit_formula(page, root: str, expr: str, want: str, rows_after: int) -> None:
    inp = page.locator(f"{root} .calc-input")
    inp.fill(expr)
    wait_until(lambda: page.inner_text(f"{root} .calc-result").strip() == want, f"live preview {expr!r} -> {want!r}")
    inp.press("Enter")
    wait_until(lambda: page.locator(f"{root} .calc-row").count() == rows_after, f"history row count -> {rows_after}")


def _check_phone_calc_targets(page, root: str) -> None:
    small = page.evaluate(
        """(rootSel) => [...document.querySelectorAll(`${rootSel} .calc-widget button, ${rootSel} .calc-input`)]
        .filter((e) => !e.closest("[hidden]") && getComputedStyle(e).visibility !== "hidden")
        .map((e) => [e.className, e.getBoundingClientRect()])
        .filter(([, r]) => r.width > 0 && r.height > 0 && (r.width < 43.5 || r.height < 43.5))
        .map(([cls, r]) => `${cls} ${Math.round(r.width)}x${Math.round(r.height)}`)""",
        root,
    )
    expect(not small, f"phone calculator targets under 44px: {small}")


def _click_add_calc(env, page, add_calc: str) -> None:
    if not env.phone:
        page.click("#chat-more-btn")
    page.click(add_calc)


def test_canvas_calculator(env) -> None:
    """Calculator supports live preview, ans chaining, history reuse, copy, reload persistence, and zero duplicates."""
    page = env.open()
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)

    root, add_calc = _open_chat_canvas(env, page)
    _click_add_calc(env, page, add_calc)
    page.wait_for_selector(f"{root} .calc-widget", timeout=WAIT)
    expect(page.locator(f"{root} .calc-widget").count() == 1, "one calculator created")

    # Clicking Calculator again reuses the existing calculator without duplicates.
    _click_add_calc(env, page, add_calc)
    expect(page.locator(f"{root} .calc-widget").count() == 1, "no duplicate calculator created")

    _commit_formula(page, root, "2450 + 19%", "2915.5", 1)
    _commit_formula(page, root, "ans - 10%", "2623.95", 2)
    _commit_formula(page, root, "2.450,50 * 1,19", "2916.095", 3)

    # Clean IEEE-754 preview and clean error hint on division by zero.
    inp = page.locator(f"{root} .calc-input")
    inp.fill("0.1 + 0.2")
    wait_until(lambda: page.inner_text(f"{root} .calc-result").strip() == "0.3", "0.1 + 0.2 previews cleanly as 0.3")
    page.click(f"{root} .calc-copy")
    wait_until(lambda: page.inner_text(f"{root} .calc-copy").strip() == "Copied", "copy button confirms copy")

    inp.fill("10 / 0")
    inp.press("Enter")
    wait_until(lambda: "Division by zero" in page.inner_text(f"{root} .calc-hint"), "division by zero shows error hint")
    expect(page.locator(f"{root} .calc-row").count() == 3, "invalid submit does not append history")

    # Click oldest history expression (bottom row) to reload it, then insert newest result.
    page.locator(f"{root} .calc-row-expr").last.click()
    expect(inp.input_value() == "2450 + 19%", "clicking history expression loads it into input")
    wait_until(lambda: page.inner_text(f"{root} .calc-result").strip() == "2915.5", "reused expression evaluates live")
    page.locator(f"{root} .calc-row-res").first.click()
    expect(inp.input_value() == "2916.095", "clicking history result loads result")

    _no_hscroll(page, "canvas-calculator")
    hist_overflow = page.evaluate(
        """(rootSel) => {
            const ul = document.querySelector(`${rootSel} ul.calc-history`);
            return ul ? ul.scrollWidth - ul.clientWidth : 0;
        }""",
        root,
    )
    expect(hist_overflow <= 0, f"ul.calc-history overflows horizontally by {hist_overflow}px")
    if env.phone:
        _check_phone_calc_targets(page, root)

    # Reload page and confirm persistent history survives reload.
    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector("#chat-list li", state="attached", timeout=WAIT)
    root, _ = _open_chat_canvas(env, page)
    page.wait_for_selector(f"{root} .calc-row", timeout=WAIT)
    expect(page.locator(f"{root} .calc-row").count() == 3, "3 history entries persist across reload")
    expect("2915.5" in page.inner_text(f"{root} .calc-history"), "persisted result visible after reload")

    # Clear history and confirm empty state persists.
    page.click(f"{root} .calc-clear")
    wait_until(lambda: page.locator(f"{root} .calc-row").count() == 0, "Clear history empties rows")
    expect(not errors, f"console/page errors: {errors}")


CALC = [test_canvas_calculator]
