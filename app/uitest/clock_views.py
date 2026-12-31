# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for the Canvas Clock widget: timer, stopwatch with laps, alarm, and reload persistence (#634)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from harness import expect, wait_until

WAIT = 15000


def _open_canvas(page, env) -> tuple[str, str]:
    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=WAIT)
        return "#canvas-sheet", "#cv-add-clock-sheet"
    if page.get_attribute("#app", "data-canvas") != "open":
        page.click("#canvas-toggle")
    page.wait_for_selector("#canvas-pane .widget", timeout=WAIT)
    return "#canvas-pane", "#cv-add-clock"


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def _check_phone_targets(page, env, view: str) -> None:
    if not env.phone:
        return
    sel = "#canvas-sheet .clk-widget button, #canvas-sheet .clk-widget input, #cv-add-clock-sheet"
    small = page.evaluate(
        """(sel) => [...document.querySelectorAll(sel)]
  .filter((e) => !e.closest("[hidden]") && getComputedStyle(e).visibility !== "hidden")
  .map((e) => [e, e.getBoundingClientRect()])
  .filter(([e, r]) => r.width > 0 && r.height > 0 && (r.width < 43.5 || r.height < 43.5))
  .map(([e, r]) => `${e.tagName.toLowerCase()}.${e.className} ${Math.round(r.width)}x${Math.round(r.height)}`)
""",
        sel,
    )
    expect(not small, f"{view}: controls under 44 px: {small}")


def _verify_timer_mode(page, env, root: str) -> None:
    widget = page.locator(f"{root} .clk-widget").last
    expect("05:00" in widget.inner_text(), "default timer shows 05:00")
    widget.locator('.clk-preset[data-seconds="900"]').click()
    wait_until(lambda: "15:00" in widget.inner_text(), "15m preset updates readout")

    widget.locator('input[aria-label="Minutes"]').fill("0")
    widget.locator('input[aria-label="Seconds"]').fill("1")
    widget.locator('input[aria-label="Notification message"]').fill("Pasta ready")
    widget.locator('button:has-text("Start")').click()
    wait_until(lambda: widget.get_attribute("data-running") == "true", "timer starts running")
    expect(widget.locator("progress.clk-progress").is_visible(), "progress bar visible")
    _no_hscroll(page, "clock-timer-running")

    # Wait for 1-second timer to reach 00:00 and trigger fired state.
    wait_until(lambda: widget.get_attribute("data-fired") == "true", "timer fires at 00:00")
    fired_text = widget.inner_text()
    expect("Done" in fired_text and "Pasta ready" in fired_text, f"fired banner missing text: {fired_text!r}")

    # Reload page and confirm fired state persists cleanly.
    page.reload()
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    root, _ = _open_canvas(page, env)
    widget = page.locator(f"{root} .clk-widget").last
    wait_until(lambda: widget.get_attribute("data-fired") == "true", "fired state persists after reload")
    expect("Pasta ready" in widget.inner_text(), "fired message persists after reload")
    widget.locator('button:has-text("Dismiss")').click()
    wait_until(lambda: widget.get_attribute("data-fired") == "false", "dismiss clears fired banner")


def _verify_stopwatch_mode(page, env, root: str) -> None:
    widget = page.locator(f"{root} .clk-widget").last
    widget.locator('.clk-tab[data-mode="stopwatch"]').click()
    wait_until(lambda: widget.get_attribute("data-mode") == "stopwatch", "switches to stopwatch")
    expect("00:00" in widget.inner_text(), "stopwatch starts at 00:00.0")

    widget.locator('button:has-text("Start")').click()
    wait_until(lambda: widget.get_attribute("data-running") == "true", "stopwatch starts")
    page.wait_for_timeout(250)
    widget.locator('button:has-text("Lap")').click()
    wait_until(lambda: widget.locator(".clk-lap").count() == 1, "first lap recorded")
    page.wait_for_timeout(200)
    widget.locator('button:has-text("Lap")').click()
    wait_until(lambda: widget.locator(".clk-lap").count() == 2, "second lap recorded")
    widget.locator('button:has-text("Pause")').click()
    wait_until(lambda: widget.get_attribute("data-running") == "false", "stopwatch pauses")
    laps_text = widget.locator(".clk-laps").inner_text()
    expect("#2" in laps_text and "#1" in laps_text, f"laps missing numbers: {laps_text!r}")
    _no_hscroll(page, "clock-stopwatch-laps")
    _check_phone_targets(page, env, "clock-stopwatch")

    widget.locator('button:has-text("Reset")').click()
    wait_until(lambda: widget.locator(".clk-lap").count() == 0, "reset clears laps")


def _verify_alarm_mode(page, env, root: str) -> None:
    widget = page.locator(f"{root} .clk-widget").last
    widget.locator('.clk-tab[data-mode="alarm"]').click()
    wait_until(lambda: widget.get_attribute("data-mode") == "alarm", "switches to alarm")

    target = (datetime.now(UTC) + timedelta(hours=2)).strftime("%H:%M")
    widget.locator('input[aria-label="Alarm time"]').fill(target)
    widget.locator('input[aria-label="Reminder message"]').fill("Call with Ms. Huber")
    widget.locator('button:has-text("Set alarm")').click()
    wait_until(lambda: widget.get_attribute("data-running") == "true", "alarm arms")
    text = widget.inner_text()
    expect(target in text and "Rings " in text and "Call with Ms. Huber" in text, f"alarm status: {text!r}")
    _no_hscroll(page, "clock-alarm-armed")
    _check_phone_targets(page, env, "clock-alarm")

    # Reload and verify armed alarm persists cleanly.
    page.reload()
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    root, _ = _open_canvas(page, env)
    widget = page.locator(f"{root} .clk-widget").last
    wait_until(
        lambda: widget.get_attribute("data-mode") == "alarm" and widget.get_attribute("data-running") == "true",
        "alarm persists",
    )
    expect("Call with Ms. Huber" in widget.inner_text(), "alarm message persists after reload")

    widget.locator('button:has-text("Cancel alarm")').click()
    wait_until(lambda: widget.get_attribute("data-running") == "false", "alarm cancels")
    expect("Alarm off" in widget.inner_text(), "cancelled alarm shows Alarm off")


def test_canvas_clock_widget(env) -> None:
    """Clock widget supports timer, stopwatch with laps, alarm, and reload persistence with zero console/CSP errors."""
    page = env.open()
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))
    page.on("console", lambda msg: errors.append(f"console.{msg.type}: {msg.text}") if msg.type == "error" else None)

    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    root, add_clock = _open_canvas(page, env)

    if not env.phone:
        page.click("#chat-more-btn")
    page.click(add_clock)
    page.wait_for_selector(f"{root} .clk-widget", timeout=WAIT)
    _check_phone_targets(page, env, "clock-timer-config")
    _no_hscroll(page, "clock-initial")

    _verify_timer_mode(page, env, root)
    _verify_stopwatch_mode(page, env, root)
    _verify_alarm_mode(page, env, root)
    expect(not errors, f"unexpected console/page errors: {errors}")


CLOCK = [test_canvas_clock_widget]
