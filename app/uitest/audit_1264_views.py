# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright regression tests for #1264: wrapped header popovers stay inside phone viewport."""

from __future__ import annotations

from contrast import assert_wcag_contrast
from harness import expect, settle, wait_until

WAIT = 15000
PHONE_WIDTHS = [(360, 800), (375, 812), (400, 800)]


def _no_hscroll(page, label: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{label}: page scrolls sideways by {wide}px")


def _assert_inside_viewport(page, selector: str, label: str) -> dict:
    rect = page.evaluate(
        """(sel) => {
          const el = document.querySelector(sel);
          if (!el) return null;
          const r = el.getBoundingClientRect();
          return {
            left: r.left,
            right: r.right,
            width: r.width,
            height: r.height,
            scrollWidth: el.scrollWidth,
            clientWidth: el.clientWidth,
            vw: window.innerWidth,
          };
        }""",
        selector,
    )
    expect(rect is not None, f"{label}: missing {selector}")
    expect(rect["width"] > 0 and rect["height"] > 0, f"{label}: {selector} not visible: {rect}")
    expect(rect["left"] >= -0.5, f"{label}: {selector} clips left edge ({rect['left']:.1f}px < 0)")
    expect(
        rect["right"] <= rect["vw"] + 0.5,
        f"{label}: {selector} clips right edge ({rect['right']:.1f}px > {rect['vw']}px)",
    )
    return rect


def _assert_no_inner_overflow(page, selector: str, label: str) -> None:
    over = page.evaluate(
        """(sel) => {
          const el = document.querySelector(sel);
          return el ? el.scrollWidth - el.clientWidth : -1;
        }""",
        selector,
    )
    expect(over <= 1, f"{label}: {selector} overflows horizontally by {over}px")


def _set_locale(page, env, locale: str) -> None:
    if page.get_attribute("html", "lang") == locale:
        return
    if env.phone:
        env.to_list(page)
        if page.locator("#tab-chats").is_visible():
            page.click("#tab-chats")
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)
    page.select_option("#lang-select", locale)
    wait_until(lambda: page.get_attribute("html", "lang") == locale, f"locale switched to {locale}")
    settle()


def _open_scheduled(page, env) -> None:
    if env.phone:
        env.to_list(page)
        if page.locator("#tab-chats").is_visible():
            page.click("#tab-chats")
        page.click("#scheduled-open-phone")
    else:
        page.click("#scheduled-open")
    page.wait_for_selector("#scheduled-main", state="visible", timeout=WAIT)
    page.wait_for_selector("#sched-list li", timeout=WAIT)


def _check_sched_popover_at_sizes(page, sizes: list[tuple[int, int]], locale: str) -> None:
    for width, height in sizes:
        page.set_viewport_size({"width": width, "height": height})
        settle()
        label = f"sched-notif-{locale}-{width}x{height}"
        page.click("#btn-sched-notif")
        page.wait_for_selector("#sched-notif-pop:not([hidden])", timeout=WAIT)
        page.wait_for_selector("#sched-notify-bar:not([hidden])", timeout=WAIT)
        pop = _assert_inside_viewport(page, "#sched-notif-pop", label)
        _assert_no_inner_overflow(page, "#sched-notif-pop", label)
        for child in ("#sched-qh-enabled", "#sched-qh-start", "#sched-qh-end", "#sched-notify-pause"):
            child_rect = _assert_inside_viewport(page, child, label)
            expect(
                child_rect["left"] >= pop["left"] - 0.5 and child_rect["right"] <= pop["right"] + 0.5,
                f"{label}: {child} extends outside popover ({child_rect} vs {pop})",
            )
        _no_hscroll(page, label)
        if width == 360 and locale == "de":
            assert_wcag_contrast(page, f"{label}-light")
            page.emulate_media(color_scheme="dark")
            settle()
            assert_wcag_contrast(page, f"{label}-dark")
            page.emulate_media(color_scheme="light")
            settle()
        page.click("#btn-sched-notif")
        wait_until(lambda: page.locator("#sched-notif-pop").is_hidden(), f"{label}: popover closed")


def test_audit1264_scheduled_notif_popover_phone_bounds(env) -> None:
    """Scheduled notifications popover and quiet-hours inputs stay inside phone viewports in EN and DE."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))
    sizes = PHONE_WIDTHS if env.phone else [(1280, 800)]

    for locale in ("en", "de"):
        _set_locale(page, env, locale)
        _open_scheduled(page, env)
        _check_sched_popover_at_sizes(page, sizes, locale)

    _set_locale(page, env, "en")
    expect(not errors, f"unexpected pageerrors: {errors}")


def _open_doc_detail(page, env) -> None:
    if env.phone:
        env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.locator("#doc-rows .doc-row", has_text="Helios-9 Compressor Manual").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)


def _check_doc_popovers_at_sizes(page, sizes: list[tuple[int, int]], locale: str) -> None:
    for width, height in sizes:
        page.set_viewport_size({"width": width, "height": height})
        settle()
        label = f"doc-more-{locale}-{width}x{height}"
        page.click("#doc-more-btn")
        page.wait_for_selector("#doc-more-menu:not([hidden])", timeout=WAIT)
        _assert_inside_viewport(page, "#doc-more-menu", label)
        _assert_no_inner_overflow(page, "#doc-more-menu", label)
        _assert_inside_viewport(page, "#doc-act-viewer", label)
        _assert_inside_viewport(page, "#doc-act-delete", label)
        _no_hscroll(page, label)
        if width == 360 and locale == "de":
            assert_wcag_contrast(page, f"{label}-light")
            page.emulate_media(color_scheme="dark")
            settle()
            assert_wcag_contrast(page, f"{label}-dark")
            page.emulate_media(color_scheme="light")
            settle()
        page.click("#doc-more-btn")
        wait_until(lambda: page.locator("#doc-more-menu").is_hidden(), f"{label}: more menu closed")

        folder_label = f"doc-folder-{locale}-{width}x{height}"
        page.click("#doc-folder-crumb")
        page.wait_for_selector("#doc-folder-popover:not([hidden])", timeout=WAIT)
        _assert_inside_viewport(page, "#doc-folder-popover", folder_label)
        _no_hscroll(page, folder_label)
        page.click("#doc-folder-crumb")
        wait_until(lambda: page.locator("#doc-folder-popover").is_hidden(), f"{folder_label}: folder popover closed")


def test_audit1264_documents_more_menu_phone_bounds(env) -> None:
    """Document detail More actions and folder popovers stay inside phone viewports in EN and DE."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))
    sizes = PHONE_WIDTHS if env.phone else [(1280, 800)]

    for locale in ("en", "de"):
        _set_locale(page, env, locale)
        _open_doc_detail(page, env)
        _check_doc_popovers_at_sizes(page, sizes, locale)

    _set_locale(page, env, "en")
    expect(not errors, f"unexpected pageerrors: {errors}")


AUDIT_1264 = [
    test_audit1264_scheduled_notif_popover_phone_bounds,
    test_audit1264_documents_more_menu_phone_bounds,
]
