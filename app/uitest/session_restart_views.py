# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for the sign-in across a restart of tona-app (#1509): an open tab keeps working, and while the app
is down the page says so in plain words with a retry instead of the browser's "Failed to fetch"."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000
DOWN = "tona-app is not running. This page reconnects when it is back."


def _status(page, path: str) -> int:
    return page.evaluate(
        "(p) => fetch(p, { credentials: 'same-origin', headers: { 'X-Tona-App': '1' } }).then((r) => r.status)", path
    )


def test_open_tab_survives_app_restart(env) -> None:
    """The tab of a restarted app stays signed in; while it is down the banner names the cause and offers a retry."""
    page = env.open()
    env.to_list(page)
    expect(_status(page, "/api/session") == 204, "signed in before the restart")

    env.fx.app("down")
    # Any call from the page notices: open Notes, which loads its list.
    page.click("#tab-notes")
    page.wait_for_selector("#app-down-banner:not([hidden])", timeout=WAIT)
    expect(
        page.inner_text("#app-down-banner").startswith(DOWN), f"banner text: {page.inner_text('#app-down-banner')!r}"
    )
    for raw in ("Failed to fetch", "NetworkError", "Load failed"):
        expect(raw not in page.inner_text("body"), f"the browser's {raw!r} is not shown")
    expect(page.locator("#app-down-retry").is_visible(), "the banner offers Try again")

    env.fx.app("up")  # a new process: no session in memory, the cookie is still valid from the disk
    page.click("#app-down-retry")
    wait_until(lambda: not page.locator("#app-down-banner").is_visible(), "banner leaves when the app is back")
    expect(_status(page, "/api/session") == 204, "the same tab is still signed in after the restart")
    expect(_status(page, "/api/chats") == 200, "data calls work without a new link")
    page.click("#tab-notes")
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    expect(not page.locator("#signin").is_visible(), "no sign-in page after the restart")


def test_start_while_app_is_down(env) -> None:
    """A page that starts while the app does not answer says "not running" with a retry, then shows the app."""
    page = env.ctx.new_page()
    page.route("**/api/**", lambda route: route.abort("connectionrefused"))  # the page loads, its API calls do not
    page.goto(env.fx.link)
    page.wait_for_selector("#signin:not([hidden])", timeout=WAIT)
    expect(page.locator("#signin-down").is_visible(), "the page says the app is not running")
    expect(page.inner_text("#signin-down") == DOWN, f"text: {page.inner_text('#signin-down')!r}")
    expect(page.locator("#signin-retry").is_visible(), "the page offers Try again")
    for raw in ("Failed to fetch", "NetworkError", "Load failed"):
        expect(raw not in page.inner_text("body"), f"the browser's {raw!r} is not shown")
    page.unroute("**/api/**")  # the app is back; the link's token was consumed, the session cookie is what remains
    page.click("#signin-retry")
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    expect(not page.locator("#signin").is_visible(), "the app shows without a new link")


SESSION_RESTART = [test_open_tab_survives_app_restart, test_start_while_app_is_down]
