# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for Settings -> Connect phone & Devices: loopback hint, QR pairing flow, single-use redemption,
Sign out all devices, and WCAG 2.2 AA contrast verification in Light and Dark (#668)."""

from __future__ import annotations

from contrast import assert_wcag_contrast
from harness import Fixture, expect, fixture_binary, wait_until

WAIT = 15000


def _open_settings(page, env) -> None:
    if env.phone:
        env.to_list(page)
        if page.locator("#tab-chats").is_visible():
            page.click("#tab-chats")
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)


def _check_qr_contrast(page, label: str) -> None:
    page.locator("#set-sec-devices").scroll_into_view_if_needed()
    rep = assert_wcag_contrast(page, label)
    expect(rep["minRatio"] >= 4.5, f"{label}: contrast {rep['minRatio']} < 4.5")
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{label}: horizontal overflow {wide}px")


def _verify_paired_list_and_revoke(desk, phone, env) -> None:
    # Reopen Settings to refresh the paired device list and verify WCAG contrast in Light and Dark.
    desk.reload(wait_until="networkidle")
    desk.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    _open_settings(desk, env)
    desk.wait_for_selector("#devices-list li.devices-item", timeout=WAIT)
    expect(desk.locator("#devices-empty").is_hidden(), "empty state hidden once a device is paired")
    _check_qr_contrast(desk, "devices-paired-light")
    desk.emulate_media(color_scheme="dark")
    _check_qr_contrast(desk, "devices-paired-dark")
    desk.emulate_media(color_scheme="light")

    # Individual Remove revokes only the paired phone, keeping desktop signed in.
    desk.click("#devices-list li.devices-item .devices-remove-btn")
    desk.wait_for_selector("#devices-empty:not([hidden])", timeout=WAIT)
    expect(desk.locator("#app").is_visible(), "desktop stays signed in after removing one device")
    phone.reload(wait_until="networkidle")
    phone.wait_for_selector("#signin:not([hidden])", timeout=WAIT)


def test_devices_loopback_and_qr_pairing(env) -> None:
    """Default loopback mode shows the calm local-only hint; LAN mode renders a crisp single-use QR code that signs
    in a second device once, lists it under Paired devices with individual Remove, and revokes all sessions on click,
    passing WCAG 2.2 AA in Light and Dark."""
    # 1. Default loopback-only fixture: shows calm local-only row + empty paired list + Sign out all devices.
    page = env.open()
    _open_settings(page, env)
    wait_until(lambda: "active session" in page.inner_text("#devices-sessions-count"), "session count loads")
    expect(page.locator("#devices-local-row").is_visible(), "local-only row is visible by default")
    expect(page.locator("#devices-lan-row").is_hidden(), "LAN row stays hidden on loopback")
    expect(page.locator("#devices-empty").is_visible(), "empty paired devices notice shown by default")
    expect("tona app --lan" in page.inner_text("#devices-local-row"), "local-only row explains --lan flag")
    _check_qr_contrast(page, "devices-local-light")
    page.emulate_media(color_scheme="dark")
    _check_qr_contrast(page, "devices-local-dark")
    page.emulate_media(color_scheme="light")

    # 2. LAN-enabled test fixture (bound strictly to loopback in CI): QR pairing + single-use + remove + revoke-all.
    lan_fx = Fixture(fixture_binary(), extra_args=["-lan-test"])
    browser = env.ctx.browser
    size = {"width": 400, "height": 800} if env.phone else {"width": 1280, "height": 800}
    desk_ctx = browser.new_context(viewport=size, color_scheme="light", reduced_motion="reduce", locale="en-US")
    phone_ctx = browser.new_context(viewport={"width": 400, "height": 800}, color_scheme="light")
    replay_ctx = browser.new_context(viewport={"width": 400, "height": 800}, color_scheme="light")
    try:
        desk = desk_ctx.new_page()
        desk.goto(lan_fx.link)
        desk.wait_for_selector("#app:not([hidden])", timeout=WAIT)
        _open_settings(desk, env)
        wait_until(lambda: desk.locator("#devices-lan-row").is_visible(), "LAN pairing row visible")
        expect(desk.locator("#devices-local-row").is_hidden(), "local-only row hidden in LAN mode")
        expect(desk.locator("#devices-http-note").is_visible(), "HTTP dictation note shown on plain HTTP")
        expect(f"127.0.0.1:{lan_fx.port}" in desk.inner_text("#devices-base-url"), "base URL shown")

        desk.click("#devices-qr-btn")
        desk.wait_for_selector("#devices-qr-panel:not([hidden])", timeout=WAIT)
        desk.wait_for_selector("#devices-qr-plate svg.qr-svg path", timeout=WAIT)
        expect("single use" in desk.inner_text("#devices-qr-meta"), "single-use expiry text shown")
        pair_url = desk.get_attribute("#devices-qr-panel", "data-pair-url") or ""
        expect("#token=" in pair_url and "?" not in pair_url, f"pair URL uses fragment only: {pair_url!r}")

        # Verify WCAG 2.2 AA contrast on open QR panel in both Light and Dark.
        _check_qr_contrast(desk, "devices-qr-light")
        desk.emulate_media(color_scheme="dark")
        _check_qr_contrast(desk, "devices-qr-dark")
        desk.emulate_media(color_scheme="light")

        # Redeem the single-use pairing URL on a second (phone) context.
        phone = phone_ctx.new_page()
        phone.goto(pair_url)
        phone.wait_for_selector("#app:not([hidden])", timeout=WAIT)
        expect("#token=" not in phone.url, "token fragment stripped from phone address bar")

        # Replaying the exact same single-use pairing URL in a third context must fail.
        replay = replay_ctx.new_page()
        replay.goto(pair_url)
        replay.wait_for_selector("#signin:not([hidden])", timeout=WAIT)

        _verify_paired_list_and_revoke(desk, phone, env)

        # Sign out all devices invalidates the remaining desktop session immediately.
        desk.click("#devices-revoke-all")
        desk.wait_for_selector("#signin:not([hidden])", timeout=WAIT)
    finally:
        replay_ctx.close()
        phone_ctx.close()
        desk_ctx.close()
        lan_fx.close()


DEVICES = [test_devices_loopback_and_qr_pairing]
