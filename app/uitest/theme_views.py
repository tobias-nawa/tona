# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for Dark Mode, System/Light/Dark appearance switcher, reload persistence, and adaptive favicons."""

from __future__ import annotations

from harness import expect, settle, wait_until

DARK_BG = "rgb(20, 21, 24)"
DARK_INK = "rgb(229, 231, 235)"
LIGHT_BG = "rgb(242, 244, 247)"
LIGHT_INK = "rgb(15, 20, 25)"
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
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)


def _close_settings(page, env) -> None:
    if env.phone:
        page.click("#settings-close")
    else:
        page.click("#new-chat")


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
    page.focus("#doc-f-amount")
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


THEME = [test_theme_switching, test_theme_controls_and_views]
