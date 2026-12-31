# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright gate for a paired phone browser: boot the WebUI with a paired-device session, walk every tab and panel,
click every visible enabled control, and fail on any request to a desktop-only route. The route list comes from the
`HandleDesktop(` registrations in app/internal/server/*.go, so a new desktop-only route is covered without editing
this file. A control that stays visible and enabled but only returns 403 `desktop_only` is the bug class (a dead
button on the phone); the fix is to hide the control when `document.documentElement.dataset.paired` is set."""

from __future__ import annotations

import re
from pathlib import Path

from harness import ROOT, Fixture, expect, fixture_binary, wait_until
from playwright.sync_api import Error as PlaywrightError

WAIT = 15000
SERVER_DIR = ROOT / "app" / "internal" / "server"
# One operand, then "+ operand" repeats: no two branches can match the same text, so the match stays linear.
REGISTRATION = re.compile(r"HandleDesktop(?:Stream)?\(\s*((?:\"[^\"]*\"|\w+)(?:\s*\+\s*(?:\"[^\"]*\"|\w+))*)\s*,")
PART = re.compile(r"\"([^\"]*)\"|(\w+)")
# Routes that the server serves to paired devices although the registration is still desktop-only in this tree.
SCOPED_OVERRIDES = {
    ("GET", "/api/licenses"),
    ("POST", "/api/todos/restore"),
}
SCOPED_SUFFIXES = (
    ("POST", "/clock/fire"),
    ("GET", "/preview"),
    ("GET", "/download"),
)
TABS = ["todos", "notes", "documents", "sources"]
# First list entry of each panel, opened so the detail pane's controls render too.
FIRST_ITEM = {
    "todos": "#todo-scroll .todo-row",
    "notes": "#note-tree button.pgname",
    "documents": "#doc-rows .doc-row",
    "sources": "#src-list .src",
}
DETAIL_READY = {
    "todos": "#todo-detail:not([hidden])",
    "notes": "#note-body:not([hidden])",
    "documents": "#doc-detail-body",
    "sources": "#src-body:not([hidden])",
}
# Controls that end the session or the page; clicking them would stop the walk, not find a dead route.
SKIP_CONTROL = re.compile(r"revoke|signout|sign-out|logout|reload|download|new-window", re.I)


def is_scoped_override(method: str, path: str) -> bool:
    return (method, path) in SCOPED_OVERRIDES or any(method == m and path.endswith(s) for m, s in SCOPED_SUFFIXES)


def desktop_only_routes(server_dir: Path = SERVER_DIR) -> list[tuple[str, re.Pattern[str]]]:
    """(method, path regex) for every desktop-only registration, minus the routes made scoped for paired devices."""
    found = []
    for src in sorted(server_dir.glob("*.go")):
        if src.name.endswith("_test.go"):
            continue
        for match in REGISTRATION.finditer(src.read_text()):
            text = "".join(".*" if ident else lit for lit, ident in PART.findall(match.group(1)))
            method, _, path = text.partition(" ")
            if not path.startswith("/") and not path.startswith(".*"):
                continue
            if (method, path) in SCOPED_OVERRIDES or any(method == m and path.endswith(s) for m, s in SCOPED_SUFFIXES):
                continue
            regex = re.escape(path).replace(r"\{", "{").replace(r"\}", "}")
            regex = re.sub(r"\{[a-z_]+\}", "[^/]+", regex).replace(r"\.\*", ".*")
            found.append((method, re.compile(f"^{regex}$")))
    return found


def is_desktop_only(routes, method: str, path: str) -> bool:
    return any(m == method and rx.match(path) for m, rx in routes)


# The wide layout shows every control in the rail; the phone layout shows phone-only ones such as "Plan my day".
SIZES = {"desktop": (1280, 800), "phone": (390, 844)}


def _pair(env, lan_fx, size):
    """Redeem a single-use QR pairing URL in a fresh context of the given size; returns (context, pairing URL)."""
    browser = env.ctx.browser
    desk_ctx = browser.new_context(viewport={"width": 1280, "height": 800}, locale="en-US")
    try:
        desk = desk_ctx.new_page()
        desk.goto(lan_fx.link)
        desk.wait_for_selector("#app:not([hidden])", timeout=WAIT)
        desk.click("#settings-open")
        desk.wait_for_selector("#view-settings", state="visible", timeout=WAIT)
        desk.click("#devices-qr-btn")
        desk.wait_for_selector("#devices-qr-panel:not([hidden])", timeout=WAIT)
        pair_url = desk.get_attribute("#devices-qr-panel", "data-pair-url") or ""
    finally:
        desk_ctx.close()
    ctx = browser.new_context(viewport={"width": size[0], "height": size[1]}, locale="en-US", reduced_motion="reduce")
    return ctx, pair_url


def _controls(page) -> list[str]:
    """Stable selectors of every visible enabled button, link-button, and tab in the shown panel."""
    return page.evaluate(
        """() => {
  const out = [];
  document.querySelectorAll("button, [role=button], [role=menuitem]").forEach((el, i) => {
    if (el.disabled || el.closest("[hidden], dialog:not([open]), .tab, nav.rail, #sidebar")) return;
    if (el.classList.contains("tab") || el.classList.contains("nav-row")) return;
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    if (r.width < 1 || r.height < 1 || cs.visibility === "hidden" || cs.display === "none") return;
    el.setAttribute("data-pw-i", String(i));
    out.push(`[data-pw-i="${i}"]`);
  });
  return out;
}"""
    )


def _sweep(page) -> int:
    """Clicks every visible enabled control once; returns the clicks that landed."""
    clicked = 0
    for sel in _controls(page):
        if not page.locator(sel).count():
            continue
        ident = page.evaluate(
            "(s) => { const e = document.querySelector(s); return e ? (e.id || e.className) : ''; }", sel
        )
        if SKIP_CONTROL.search(ident or ""):
            continue
        try:
            page.locator(sel).first.click(timeout=1500, no_wait_after=True)
        except PlaywrightError:
            continue  # the control disappeared or is covered after an earlier click
        clicked += 1
        page.wait_for_timeout(120)
        page.keyboard.press("Escape")
        page.evaluate("() => document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    return clicked


def _fresh(page) -> None:
    """Reload so a control clicked by the sweep (sidebar toggle, canvas) does not hide the next panel."""
    page.evaluate("() => localStorage.clear()")  # a toggled rail stays collapsed across reloads otherwise
    page.reload(wait_until="networkidle")
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    page.wait_for_selector("#chat-list li", state="attached", timeout=WAIT)
    if page.locator("#back").is_visible():  # the phone layout shows one screen: back to the list of chats
        page.click("#back")


def _seed(base: str, ctx) -> None:
    """A note and a todo so the detail panes render; the fixture adds a model-made note and an auto-approved search."""
    ctx.request.post(f"{base}/api/notes/pages", data={"parent": "", "name": "Paired probe", "text": "text"})
    ctx.request.post(f"{base}/api/todos", data={"title": "Paired probe"})


def _sweep_model_note(page, state: dict) -> int:
    """Opens the note a chat task changed, so its Undo mark is on screen when the sweep clicks."""
    _fresh(page)
    page.click("#tab-notes")
    page.locator("#note-tree").get_by_text("Paired model note").first.click(timeout=WAIT)
    page.wait_for_selector("#note-body:not([hidden])", state="visible", timeout=WAIT)
    state["label"] = "notes model edit"
    return _sweep(page)


def _walk(page, state: dict, phone: bool = False) -> int:
    """Sweeps chats, one chat, every tab (list, then first item), and Settings; returns the clicks that landed."""
    clicked = 0
    state["label"] = "chats"
    clicked += _sweep(page)
    _fresh(page)
    page.locator("#chat-list li").first.click()
    page.wait_for_selector("#messages li", state="attached", timeout=WAIT)
    state["label"] = "chat"
    clicked += _sweep(page)
    for tab in TABS:
        _fresh(page)
        page.click(f"#tab-{tab}")
        page.locator(FIRST_ITEM[tab]).locator("visible=true").first.wait_for(state="visible", timeout=WAIT)
        state["label"] = tab
        clicked += _sweep(page)
        _fresh(page)
        page.click(f"#tab-{tab}")
        page.locator(FIRST_ITEM[tab]).locator("visible=true").first.click(timeout=WAIT)
        page.wait_for_selector(DETAIL_READY[tab], state="visible", timeout=WAIT)
        state["label"] = f"{tab} detail"
        clicked += _sweep(page)
        if tab == "notes":
            clicked += _sweep_model_note(page, state)
    _fresh(page)
    page.click("#settings-open-phone" if phone else "#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)
    wait_until(lambda: bool(page.inner_text("#engine-state").strip()), "settings state loaded")
    state["label"] = "settings"
    return clicked + _sweep(page)


def test_paired_browser_calls_no_desktop_only_route(env) -> None:
    """A paired browser walks every tab, panel, and control, wide and phone-sized, without a desktop-only request."""
    if env.phone:
        return  # each size gets its own paired context below, so the harness width does not matter
    routes = desktop_only_routes()
    expect(len(routes) > 40, f"route parser found only {len(routes)} desktop-only routes")
    for label, size in SIZES.items():
        _paired_walk(env, routes, label, size)


def _paired_walk(env, routes, label: str, size: tuple[int, int]) -> None:
    lan_fx = Fixture(fixture_binary(), extra_args=["-lan-test"])
    pair_ctx = None
    try:
        pair_ctx, pair_url = _pair(env, lan_fx, size)
        violations: list[str] = []
        state = {"label": "boot"}
        page = pair_ctx.new_page()

        def on_request(req) -> None:
            path = "/" + req.url.split("://", 1)[-1].split("/", 1)[-1].split("?", 1)[0]
            if path.startswith("/api/") and is_desktop_only(routes, req.method, path):
                violations.append(f"{req.method} {path} [{state['label']}]")

        def on_response(res) -> None:
            # A route that the parser missed still answers 403 desktop_only for a paired bearer.
            path = "/" + res.url.split("://", 1)[-1].split("/", 1)[-1].split("?", 1)[0]
            if (
                res.status == 403
                and path.startswith("/api/")
                and not is_scoped_override(res.request.method, path)
                and "desktop_only" in res.text()
            ):
                violations.append(f"403 desktop_only {res.url.split('?', 1)[0]} [{state['label']}]")

        page.on("request", on_request)
        page.on("response", on_response)
        page.goto(pair_url)
        page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
        wait_until(lambda: page.evaluate("document.documentElement.dataset.paired") == "true", "paired flag set")
        _seed(f"http://127.0.0.1:{lan_fx.port}", pair_ctx)
        page.reload(wait_until="networkidle")
        page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
        clicked = _walk(page, state, label == "phone")
        expect(clicked > (10 if label == "phone" else 40), f"the {label} walk clicked only {clicked} controls")
        expect(not violations, f"paired {label} browser hit desktop-only routes: {sorted(set(violations))}")
    finally:
        if pair_ctx is not None:
            pair_ctx.close()
        lan_fx.close()


def test_paired_device_shows_a_stopped_engine(env) -> None:
    """A paired device cannot start the engine, but it says plainly that the engine on the computer is not running."""
    if env.phone:
        return
    for label, size in SIZES.items():
        lan_fx = Fixture(fixture_binary(), extra_args=["-lan-test"])
        pair_ctx = None
        try:
            pair_ctx, pair_url = _pair(env, lan_fx, size)
            lan_fx.engine("down")
            page = pair_ctx.new_page()
            page.goto(pair_url)
            page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
            page.wait_for_selector("#engine-banner:not([hidden])", timeout=WAIT)
            text = page.inner_text("#engine-banner-text")
            expect(text == "The Tona engine on your computer is not running.", f"{label}: plain banner: {text!r}")
            expect(page.locator("#engine-start").is_hidden(), f"{label}: no Start button on a paired device")
            expect("tona start" not in page.inner_text("body"), f"{label}: no terminal command")
            page.fill("#input", "hello there")
            page.click("#send")
            wait_until(
                lambda p=page: p.locator("#send").is_enabled() and not p.locator("#stop").is_visible(),
                "settled",
            )
            page.wait_for_timeout(500)
            expect(page.input_value("#input") == "hello there", f"{label}: the text stays in the input")
            expect(page.locator("#engine-banner").is_visible(), f"{label}: the banner still says it")
            expect(page.locator("#notice").is_hidden(), f"{label}: no second box")
        finally:
            if pair_ctx is not None:
                pair_ctx.close()
            lan_fx.close()


def test_desktop_route_parser_reads_go_registrations() -> None:
    """The parser sees plain, concatenated, and stream registrations, and honors the scoped overrides."""
    routes = desktop_only_routes()
    expect(is_desktop_only(routes, "GET", "/api/models/install"), "plain registration")
    expect(is_desktop_only(routes, "POST", "/api/todos/lists"), "todo lists registration")
    expect(is_desktop_only(routes, "PATCH", "/api/documents/abc/scope"), "path parameter registration")
    expect(not is_desktop_only(routes, "GET", "/api/models"), "scoped route stays allowed")
    expect(not is_desktop_only(routes, "GET", "/api/licenses"), "licenses is scoped for paired devices")


def _parser_test(env) -> None:
    test_desktop_route_parser_reads_go_registrations()


PAIRED = [test_paired_browser_calls_no_desktop_only_route, test_paired_device_shows_a_stopped_engine, _parser_test]
