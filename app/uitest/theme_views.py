# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for Dark Mode, System/Light/Dark appearance switcher, reload persistence, adaptive favicons,
unified Ocean-Blue Tuna brand mark, and automated WCAG 2.2 AA contrast audits across Light and Dark views (#655)."""

from __future__ import annotations

from contrast import assert_wcag_contrast
from harness import expect, settle, wait_until

DARK_BG = "rgb(20, 21, 24)"
DARK_INK = "rgb(229, 232, 238)"
LIGHT_BG = "rgb(242, 244, 247)"
LIGHT_INK = "rgb(15, 23, 34)"
WAIT = 15000


def _colors(page) -> tuple[str, str]:
    return tuple(
        page.evaluate("[getComputedStyle(document.body).backgroundColor, getComputedStyle(document.body).color]")
    )


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def _open_settings(page, env) -> None:
    if env.phone:
        env.to_list(page)
        if page.locator("#tab-chats").is_visible():
            page.click("#tab-chats")
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)


def _close_settings(page, env) -> None:
    if env.phone:
        page.click("#settings-close")
    else:
        page.click("#new-chat")


def _open_scheduled(page, env) -> None:
    if env.phone:
        env.to_list(page)
        if page.locator("#tab-chats").is_visible():
            page.click("#tab-chats")
        page.click("#scheduled-open-phone")
    else:
        page.click("#scheduled-open")
    page.wait_for_selector("#scheduled-main", state="visible", timeout=WAIT)


def _open_search(page, env) -> None:
    if env.phone:
        env.to_list(page)
        if page.locator("#tab-chats").is_visible():
            page.click("#tab-chats")
        page.click("#search-open-phone")
    else:
        page.click("#search-open")
    page.wait_for_selector("#view-search", state="visible", timeout=WAIT)


def _check_brand_tuna(page, mode: str) -> None:
    """Assert the unified Ocean-Blue Tuna brand mark renders identically in Light and Dark with drop-shadow."""
    vals = page.evaluate(
        """() => {
            const fish = document.querySelector('.brand-logo .tuna-fish');
            const top = document.querySelector('.brand-logo .tuna-top');
            const mid = document.querySelector('.brand-logo .tuna-mid');
            const fin = document.querySelector('.brand-logo .tuna-fin');
            const eye = document.querySelector('.brand-logo .tuna-eye');
            return {
                hasFish: Boolean(fish),
                filter: fish ? getComputedStyle(fish).filter : '',
                top: top ? getComputedStyle(top).fill : '',
                mid: mid ? getComputedStyle(mid).fill : '',
                fin: fin ? getComputedStyle(fin).fill : '',
                eye: eye ? getComputedStyle(eye).fill : '',
            };
        }"""
    )
    expect(vals["hasFish"], f"{mode}: .brand-logo wraps fish in .tuna-fish")
    expect("drop-shadow" in vals["filter"], f"{mode}: .tuna-fish missing drop-shadow: {vals['filter']!r}")
    expect(vals["top"] == "rgb(56, 189, 248)", f"{mode}: tuna-top mismatch: {vals['top']}")
    expect(vals["mid"] == "rgb(34, 166, 179)", f"{mode}: tuna-mid mismatch: {vals['mid']}")
    expect(vals["fin"] == "rgb(23, 123, 136)", f"{mode}: tuna-fin mismatch: {vals['fin']}")
    expect(vals["eye"] == "rgb(12, 24, 41)", f"{mode}: tuna-eye mismatch: {vals['eye']}")


def _audit_views_in_mode(page, env, mode: str) -> float:
    """Walk all main views in the active color scheme and assert WCAG 2.2 AA contrast on each."""
    mins: list[float] = []

    def check(view: str) -> None:
        rep = assert_wcag_contrast(page, f"{mode}/{view}")
        mins.append(rep["minRatio"])

    _check_brand_tuna(page, mode)

    # Chat + Canvas
    env.to_list(page)
    if env.phone and page.locator("#tab-chats").is_visible():
        page.click("#tab-chats")
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    check("chat")
    if not env.phone:
        page.click("#canvas-toggle")
        page.wait_for_selector("#canvas-pane .widget", timeout=WAIT)
        check("chat-canvas")
        page.click("#canvas-toggle")

    # Notes
    env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    page.click("#note-tree >> text=Reading list")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    check("notes")
    if env.phone:
        page.click("#note-back")

    # Documents (Detail with Page-1 Preview + Built-In Document Viewer modal)
    env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.locator("#doc-rows .doc-row", has_text="Electricity Invoice").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    check("documents")
    page.click("#doc-open-viewer")
    page.wait_for_selector("#doc-viewer-modal:not([hidden])", timeout=WAIT)
    check("documents-viewer")
    page.click("#doc-vw-close")
    wait_until(
        lambda: not page.locator("#doc-viewer-modal").is_visible(), "closed document viewer after contrast check"
    )
    if env.phone:
        page.click("#doc-back")

    # Sources
    env.to_list(page)
    page.click("#tab-sources")
    page.wait_for_selector("#src-list .src", timeout=WAIT)
    check("sources")

    # Scheduled
    _open_scheduled(page, env)
    check("scheduled")
    if env.phone:
        page.click("#sched-back")

    # Search
    _open_search(page, env)
    check("search")
    if env.phone:
        page.click("#search-close")

    # Settings
    _open_settings(page, env)
    check("settings")
    _close_settings(page, env)

    return min(mins)


def test_theme_switching(env) -> None:
    """Default System mode follows prefers-color-scheme live and renders crisp Dark Mode without console errors."""
    page = env.open()
    expect(_colors(page) == (LIGHT_BG, LIGHT_INK), f"light mode colors: {_colors(page)}")
    expect(
        page.locator('link[rel="icon"][href="/icon.svg"]').count() == 1
        and page.locator('link[rel="icon"][href="/icon-dark.svg"][media="(prefers-color-scheme: dark)"]').count() == 1,
        "adaptive E2/D1 favicon links are present",
    )

    page.emulate_media(color_scheme="dark")
    wait_until(lambda: _colors(page) == (DARK_BG, DARK_INK), "System mode follows dark browser color scheme")
    settle()
    env.shot(page, "dark-browser")

    page.emulate_media(color_scheme="light")
    wait_until(lambda: _colors(page) == (LIGHT_BG, LIGHT_INK), "System mode returns to light browser color scheme")


def test_theme_controls_and_views(env) -> None:
    """Settings Appearance control switches Light/Dark/System, persists across reloads, and renders all tabs cleanly."""
    page = env.open()
    _open_settings(page, env)
    expect(
        page.get_attribute('#theme-seg [data-theme-opt="system"]', "aria-checked") == "true",
        "System is selected by default",
    )

    # Pick Dark on a light browser and confirm persistence across reload
    page.click('#theme-seg [data-theme-opt="dark"]')
    wait_until(lambda: _colors(page) == (DARK_BG, DARK_INK), "manual Dark mode applies immediately")
    expect(page.evaluate("localStorage.getItem('tona_theme')") == "dark", "dark preference persisted")
    _close_settings(page, env)

    page.reload(wait_until="networkidle")
    page.wait_for_selector("#app", state="visible", timeout=WAIT)
    expect(page.get_attribute("html", "data-theme") == "dark", "theme-init sets data-theme before paint")
    expect(_colors(page) == (DARK_BG, DARK_INK), "Dark mode persists across reload")

    # Smoke check Dark Mode across Chat + Canvas, Documents, Notes, and Sources
    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    if not env.phone:
        page.click("#canvas-toggle")
        page.wait_for_selector("#canvas-pane .widget", timeout=WAIT)
        expect(page.get_attribute("#app", "data-rail") == "compact", "opening Canvas auto-collapses icon rail")
        _no_hscroll(page, "dark-chat-canvas")
        page.click("#canvas-toggle")
        expect(page.get_attribute("#app", "data-rail") == "expanded", "closing Canvas restores rail")
    else:
        _no_hscroll(page, "dark-chat")
        page.click("#back")

    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.locator("#doc-rows .doc-row", has_text="Electricity Invoice").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    page.focus("#doc-chat-input")
    _no_hscroll(page, "dark-documents")
    if env.phone:
        page.click("#doc-back")

    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    _no_hscroll(page, "dark-notes")

    page.click("#tab-sources")
    page.wait_for_selector("#src-list .src", timeout=WAIT)
    _no_hscroll(page, "dark-sources")

    # Switch to Light on a dark browser, verify persistence, then keyboard-reset to System
    page.emulate_media(color_scheme="dark")
    if env.phone:
        page.click("#tab-chats")
    _open_settings(page, env)
    page.click('#theme-seg [data-theme-opt="light"]')
    wait_until(lambda: _colors(page) == (LIGHT_BG, LIGHT_INK), "manual Light overrides dark browser")
    page.keyboard.press("ArrowLeft")
    wait_until(
        lambda: page.get_attribute('#theme-seg [data-theme-opt="system"]', "aria-checked") == "true",
        "ArrowLeft selects System",
    )
    wait_until(lambda: _colors(page) == (DARK_BG, DARK_INK), "System restores dark browser theme")
    _close_settings(page, env)


def test_wcag_contrast_light_and_dark(env) -> None:
    """Every visible text node and input placeholder meets WCAG 2.2 AA (>= 4.5:1) in Light and Dark across views."""
    page = env.open()
    expect(_colors(page) == (LIGHT_BG, LIGHT_INK), f"light start colors: {_colors(page)}")
    light_min = _audit_views_in_mode(page, env, "light")

    page.emulate_media(color_scheme="dark")
    wait_until(lambda: _colors(page) == (DARK_BG, DARK_INK), "dark scheme active for contrast audit")
    dark_min = _audit_views_in_mode(page, env, "dark")

    expect(light_min >= 4.5, f"light min contrast below 4.5: {light_min}")
    expect(dark_min >= 4.5, f"dark min contrast below 4.5: {dark_min}")


THEME = [test_theme_switching, test_theme_controls_and_views, test_wcag_contrast_light_and_dark]
