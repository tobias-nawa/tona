# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests of the project memory page (#1642): every state, the actions against the fake engine, entries as
text, long and many entries, keyboard use, German, at 1280 and 400 px in light and dark. Set TONA_MEMORY_SHOTS_DIR to
write the pictures for a look."""

from __future__ import annotations

import json
import os
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from contrast import assert_wcag_contrast
from harness import expect, wait_until

WAIT = 15000

SMALL_TARGETS_JS = """
() => [...document.querySelectorAll("#memory-main button, #memory-main input, #memory-main select")]
  .filter((e) => !e.closest("[hidden]") && !e.closest(".sr"))
  .map((e) => [e, e.getBoundingClientRect()])
  .filter(([e, r]) => r.width > 0 && r.height > 0 && (r.width < 43.5 || r.height < 43.5))
  .map(([e, r]) => `${e.tagName.toLowerCase()}#${e.id}.${e.className} ${Math.round(r.width)}x${Math.round(r.height)}`)
"""

SIDEWAYS_JS = """
() => [...document.querySelectorAll("#memory-main *")]
  .filter((e) => e.scrollWidth > e.clientWidth + 1 && /auto|scroll/.test(getComputedStyle(e).overflowX))
  .map((e) => `${e.tagName.toLowerCase()}#${e.id}.${e.className}`)
"""


def _de(key: str) -> str:
    """The German text of a key in the catalog, so that no German stands in this file."""
    ns = {"x": "urn:oasis:names:tc:xliff:document:2.0"}
    root = ET.parse(Path(__file__).parents[1] / "locales" / "de.xlf").getroot()
    return root.find(f"x:file/x:unit[@id='{key}']/x:segment/x:target", ns).text


def _scenario(env, name: str) -> None:
    req = urllib.request.Request(f"http://127.0.0.1:{env.fx.control}/memory?scenario={name}", method="POST")
    urllib.request.urlopen(req, timeout=10).read()


def _fake(env) -> dict:
    return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{env.fx.control}/memory", timeout=10).read())


def _open(env, page, wait: str = "#mem-body:not([hidden]), #mem-state:not([hidden])") -> None:
    env.to_list(page)
    page.click("#memory-open")
    page.wait_for_selector("#memory-main", state="visible", timeout=WAIT)
    page.wait_for_selector(wait, timeout=WAIT)
    wait_until(
        lambda: page.evaluate(
            "document.getElementById('mem-state').hidden || "
            "document.getElementById('mem-state-title').textContent !== 'Loading the project memory...'"
        ),
        "loaded",
    )


def _page(env, scenario: str = "default"):
    _scenario(env, scenario)
    page = env.open()
    page.on("console", lambda m: env.errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: env.errors.append(str(e)))
    return page


def _clean(env) -> None:
    errs = [e for e in env.errors if "Failed to load resource" not in e]
    expect(not errs, f"console errors: {errs}")


def _check(env, page, label: str, shot: str = "") -> None:
    """No sideways scroll, 44 px targets on the phone, AA contrast in light and dark."""
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{label}: the page scrolls sideways by {wide}px")
    expect(not page.evaluate(SIDEWAYS_JS), f"{label}: scrolls sideways inside {page.evaluate(SIDEWAYS_JS)}")
    expect(
        not page.evaluate("document.querySelector('#memory-main').innerText.match(/\\bmemory\\.[a-z_]+/)"),
        f"{label}: raw key",
    )
    if env.phone:
        small = page.evaluate(SMALL_TARGETS_JS)
        expect(not small, f"{label}: controls under 44 px: {small}")
    for scheme in ("light", "dark"):
        page.emulate_media(color_scheme=scheme)
        page.evaluate(f"document.documentElement.dataset.theme = '{scheme}'")
        page.wait_for_timeout(400)  # the colors of the rail and the inputs fade for 110 ms
        page.evaluate("() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")
        assert_wcag_contrast(page, f"{label}-{scheme}")
        out = os.environ.get("TONA_MEMORY_SHOTS_DIR", "").strip()
        if out and shot:
            Path(out).mkdir(parents=True, exist_ok=True)
            size = page.viewport_size
            page.set_viewport_size({"width": size["width"], "height": 2600 if shot != "many" else 1400})
            page.evaluate("document.querySelector('#memory-main').scrollTop = 0")
            page.evaluate("document.fonts.ready.then(() => true)")
            page.screenshot(path=str(Path(out) / f"{shot}-{env.tag}-{scheme}.png"), animations="disabled")
            page.set_viewport_size(size)
    page.emulate_media(color_scheme="light")
    page.evaluate("delete document.documentElement.dataset.theme")


def _rows(page, sel: str) -> list[str]:
    return page.locator(f"{sel} .mem-text").all_text_contents()


def test_memory_page(env) -> None:
    """The page: no waiting list, four groups newest first with their source, strength labels, the preview."""
    env.errors = []
    page = _page(env)
    _open(env, page)
    expect(page.inner_text("#mem-heading") == "Project memory", "heading")
    expect(page.get_attribute("#mem-enabled", "aria-checked") == "true", "switch is on")
    expect(page.get_attribute("#mem-default", "aria-checked") == "false", "the switch for all projects is off")
    expect("forget that" in page.inner_text("#mem-correct"), "the line about corrections in the chat shows")
    expect(page.locator("#mem-picker-wrap").is_visible(), "two projects: the picker shows")
    text = page.inner_text("#memory-main").lower()
    expect("waiting" not in text and "keep" not in text and "discard" not in text, "nothing asks for attention")
    expect(page.locator("#mem-wait, #mem-wait-list").count() == 0, "there is no waiting list")
    groups = page.locator("#mem-list h3").all_text_contents()
    expect(groups == ["Rules", "Decisions", "Facts", "Dead ends"], f"groups {groups}")
    rules = _rows(page, "#mem-list section:nth-of-type(1)")
    expect(
        rules == ["Prefer small functions.", "Ask before adding a new package.", "All text in the code is in English."],
        f"newest first: {rules}",
    )
    decisions = _rows(page, "#mem-list section:nth-of-type(2)")
    expect(
        decisions[0] == "Watering times are stored in UTC." and decisions[-1].startswith("The database is SQLite"),
        f"newest first: {decisions}",
    )
    meta = page.locator("#mem-list .mem-meta").all_text_contents()
    expect(
        any(m.startswith("From the chat of ") and "Replaced: The database is Postgres." in m for m in meta),
        f"meta {meta}",
    )
    expect(any(m.startswith("Added by you, ") for m in meta), f"a hand-made entry says so: {meta}")
    expect(page.locator("#mem-list .mem-meta s").count() == 2, "replaced text is struck through")
    expect(page.locator("#mem-list .mem-tag.is-sure").count() == 2, "two sure rules say Always used")
    noted = page.locator("#mem-list .mem-tag:not(.is-sure)")
    expect(
        noted.count() == 2 and noted.first.get_attribute("title") == "Tona is not certain that this was meant to last.",
        "noted entries are labeled with a tooltip",
    )
    expect(page.locator("#mem-list [data-act=firm]").count() == 2, "a noted entry can be made firm")
    expect(page.locator("#mem-search-wrap").is_hidden(), "no search for a short list")
    expect(
        page.inner_text("#mem-list section:nth-of-type(1) p.muted") == "Firm rules go into every new chat", "rules note"
    )
    expect(page.locator("#mem-default-note").is_hidden(), "no note while all projects is off")
    wait_until(lambda: "Entries used: 2 of 8" in page.inner_text("#mem-sum"), "preview of an empty request")
    page.fill("#mem-req", "Which database and service do we use")
    wait_until(lambda: "Entries used: 5 of 8" in page.inner_text("#mem-sum"), "preview follows the request")
    expect("Rule, always" in page.inner_text("#mem-use"), "rules are always used")
    expect(page.locator("#mem-sub .mem-path").count() == 1, "the folder path shows under the title")
    _check(env, page, "memory-default", "default")
    _clean(env)


def test_memory_actions(env) -> None:
    """Make firm, add, refused secret, edit, delete with undo, delete all with a confirmation in the page."""
    env.errors = []
    page = _page(env)
    _open(env, page)
    page.locator("#mem-list li:has-text('Prefer small functions.') [data-act=firm]").click()
    wait_until(
        lambda: page.locator("#mem-list .mem-tag.is-sure").count() == 3, "Make firm turns a noted rule into a firm one"
    )
    expect(page.locator("#mem-list [data-act=firm]").count() == 1, "one noted entry is left")
    expect(any(c.startswith("PATCH") for c in _fake(env)["calls"]), "make firm went through the API")
    page.fill("#mem-text", "Keep the watering plan simple")
    page.select_option("#mem-kind", "fact")
    page.click("#mem-add-btn")
    wait_until(lambda: "Keep the watering plan simple" in _rows(page, "#mem-list"), "added entry shows in Facts")
    expect(page.input_value("#mem-text") == "", "the field is empty after Add")
    page.fill("#mem-text", "The api key is abc123")
    page.click("#mem-add-btn")
    wait_until(
        lambda: "looks like a password or key" in page.inner_text("#mem-msg"), "secret is refused in plain words"
    )
    expect("The api key is abc123" not in _rows(page, "#mem-list"), "a refused entry is not listed")
    page.fill("#mem-text", "")
    # Edit: Enter saves, the old text shows as replaced, Escape cancels.
    row = '#mem-list li:has-text("All text in the code is in English.") [data-act=edit]'
    page.locator(row).click()
    expect(page.evaluate("document.activeElement.classList.contains('mem-edit')"), "the edit field takes the focus")
    page.keyboard.press("Escape")
    expect(page.locator(".mem-edit").count() == 0, "Escape cancels the edit")
    page.locator(row).click()
    page.fill(".mem-edit", "All text in the code and docs is in English.")
    page.keyboard.press("Enter")
    wait_until(lambda: "All text in the code and docs is in English." in _rows(page, "#mem-list"), "edit saved")
    expect(
        "Replaced: All text in the code is in English." in page.inner_text("#mem-list"), "old text shows as replaced"
    )
    _check_delete(env, page)
    # Delete all needs the confirmation in the page.
    page.click("#mem-wipe")
    page.wait_for_selector("#mem-wipe-dialog[open]", timeout=WAIT)
    expect("garden-planner" in page.inner_text("#mem-wipe-text"), "the dialog names the project")
    page.click("#mem-wipe-cancel")
    expect(len(_rows(page, "#mem-list")) > 0, "Cancel keeps everything")
    page.click("#mem-wipe")
    page.click("#mem-wipe-confirm")
    wait_until(
        lambda: "Ask before" not in "".join(_fake(env)["texts"]) and "All text" not in "".join(_fake(env)["texts"]),
        "all text erased",
    )
    wait_until(
        lambda: page.inner_text("#mem-done") == "Everything about garden-planner is deleted.",
        "the page says that delete all worked",
    )
    _clean(env)


def _check_delete(env, page) -> None:
    # Delete waits for the undo time: Undo only cancels it, so date, source, and strength stay as they were.
    noted = "Watering times are stored in UTC."
    row = f'#mem-list li:has-text("{noted}")'
    before = page.inner_text(row)
    page.locator(f"{row} [data-act=delete]").click()
    wait_until(lambda: noted not in _rows(page, "#mem-list"), "Delete removes the row")
    expect(noted not in page.inner_text("#mem-msg"), "the status line never repeats the text")
    expect(page.locator("#mem-undo").is_visible(), "Undo shows")
    expect("Deleting" in page.inner_text("#mem-msg"), "the page does not say Deleted before the engine answered")
    expect(not any(c.startswith("DELETE") and "/entries/" in c for c in _fake(env)["calls"]), "nothing was sent yet")
    expect(noted in "".join(_fake(env)["texts"]), "the engine still holds it during the undo time")
    keep_storage = page.evaluate("JSON.stringify([localStorage, sessionStorage])")
    expect(noted not in keep_storage, "the text is in no browser storage")
    page.click("#mem-undo")
    wait_until(lambda: noted in _rows(page, "#mem-list"), "Undo brings the entry back")
    expect(page.inner_text(row) == before, "date, source, and strength are unchanged")
    expect(not any(c.startswith("DELETE") and "/entries/" in c for c in _fake(env)["calls"]), "undo sent nothing")
    # Leaving the page inside the undo time sends the delete at once.
    page.locator(f"{row} [data-act=delete]").click()
    wait_until(lambda: page.locator("#mem-undo").is_visible(), "Undo is offered again")
    _leave_and_return(env, page)
    expect(noted not in "".join(_fake(env)["texts"]), "leaving the page sent the delete")
    expect(page.locator("#mem-undo").is_hidden(), "the undo is gone after leaving the page")
    # Closing the page inside the undo time sends it too.
    target = "Ask before adding a new package."
    page.locator(f'#mem-list li:has-text("{target}") [data-act=delete]').click()
    wait_until(lambda: target not in _rows(page, "#mem-list"), "Delete removes the row")
    page.reload()
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    wait_until(lambda: target not in "".join(_fake(env)["texts"]), "closing the page sent the delete")
    _open(env, page)
    # After the undo time the delete is sent and the page then says Deleted.
    page.locator('#mem-list li:has-text("The test server has 8 GB") [data-act=delete]').click()
    wait_until(lambda: "Deleted" in page.inner_text("#mem-msg"), "the undo time ends with Deleted", 15)
    expect("The test server has 8 GB" not in "".join(_fake(env)["texts"]), "the engine erased it")
    expect(page.locator("#mem-undo").is_hidden(), "no Undo after the delete was sent")


def _leave_and_return(env, page) -> None:
    if env.phone:
        page.click("#mem-back")
        env.to_list(page)
    else:
        page.click("#new-chat")
    page.click("#memory-open")
    page.wait_for_selector("#mem-body:not([hidden])", timeout=WAIT)


def test_memory_states(env) -> None:
    """No project, memory off, empty list, engine not running, engine busy, an old engine, errors of the API."""
    env.errors = []
    page = _page(env, "none")
    _open(env, page)
    text = page.inner_text("#mem-state")
    expect("No project yet" in text and "tona claude" in text, f"no project: {text}")
    expect(page.locator("#mem-switch-wrap").is_hidden() and page.locator("#mem-body").is_hidden(), "nothing else shows")
    _check(env, page, "memory-none", "none")

    _scenario(env, "off")
    page.reload()
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    _open(env, page, "#mem-off:not([hidden])")
    expect(page.get_attribute("#mem-enabled", "aria-checked") == "false", "switch is off")
    off = page.inner_text("#mem-off")
    expect(
        "password or key" in off and "on this computer" in off and "Nothing asks you" in off,
        f"the off panel says what is stored: {off}",
    )
    expect(
        page.locator("#mem-add").is_hidden() and page.locator("#mem-try").is_hidden(),
        "no add form and preview while off",
    )
    expect(len(_rows(page, "#mem-list")) == 1, "the list stays while off")
    _check(env, page, "memory-off", "off")
    page.click("#mem-enabled")
    wait_until(lambda: page.get_attribute("#mem-enabled", "aria-checked") == "true", "switch turns on")
    expect(page.locator("#mem-off").is_hidden() and page.locator("#mem-add").is_visible(), "turned on: the page works")

    _scenario(env, "empty")
    page.reload()
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    _open(env, page, "#mem-empty:not([hidden])")
    expect("Nothing is remembered yet" in page.inner_text("#mem-empty"), "empty list says how to start")
    expect(page.locator("#mem-wipe").is_hidden(), "nothing to delete")
    _check(env, page, "memory-empty", "empty")

    _scenario(env, "off-empty")
    page.reload()
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    _open(env, page, "#mem-off:not([hidden])")
    expect(page.locator("#mem-empty").is_hidden(), "off and empty shows only the explanation")

    _clean(env)


def test_memory_engine_states(env) -> None:
    """Engine not running, engine busy, an old engine, errors of the API."""
    env.errors = []
    page = _page(env)
    env.to_list(page)
    page.click("#memory-open")
    page.wait_for_selector("#mem-body:not([hidden])", timeout=WAIT)
    env.fx.engine("down")
    page.reload()
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    env.to_list(page)
    page.click("#memory-open")
    page.wait_for_selector("#mem-state:not([hidden]) >> text=The engine is not running", timeout=WAIT)
    expect(page.locator("#mem-state-action").inner_text() == "Start the engine", "offer to start it")
    _check(env, page, "memory-offline", "offline")

    env.fx.engine("loading")
    page.click("#new-chat") if not env.phone else page.click("#mem-back")
    env.to_list(page)
    page.click("#memory-open")
    page.wait_for_selector("#mem-state:not([hidden]) >> text=The engine is busy", timeout=WAIT)
    expect(page.locator("#mem-state-action").inner_text() == "Try again", "offer to try again")
    _check(env, page, "memory-busy", "busy")
    env.fx.engine("up")
    _scenario(env, "default")
    page.click("#mem-state-action")
    page.wait_for_selector("#mem-body:not([hidden])", timeout=WAIT)

    # An API error and a failed save show a plain notice and keep the page usable.
    page.route("**/api/memory/projects/*/entries", lambda route: route.fulfill(status=500, body="{}"))
    page.fill("#mem-text", "A new rule")
    page.click("#mem-add-btn")
    page.wait_for_selector("#mem-error:not([hidden])", timeout=WAIT)
    expect("not saved" in page.inner_text("#mem-error"), "failed save is said plainly")
    _check(env, page, "memory-save-error", "save-error")
    page.unroute("**/api/memory/projects/*/entries")
    page.route(
        "**/api/memory/projects",
        lambda route: route.fulfill(
            status=501, content_type="application/json", body='{"error":"memory_unavailable","message":"x"}'
        ),
    )
    _leave_and_return_state(env, page)
    page.wait_for_selector("#mem-state:not([hidden]) >> text=no project memory", timeout=WAIT)
    page.unroute("**/api/memory/projects")
    page.route("**/api/memory/projects", lambda route: route.fulfill(status=500, body="boom"))
    _leave_and_return_state(env, page)
    page.wait_for_selector("#mem-state:not([hidden]) >> text=could not be read", timeout=WAIT)
    _check(env, page, "memory-error", "error")
    _clean(env)


def _leave_and_return_state(env, page) -> None:
    if env.phone:
        page.click("#mem-back")
        env.to_list(page)
    else:
        page.click("#new-chat")
    page.click("#memory-open")


def test_memory_engine_busy_for_real(env) -> None:
    """An engine that accepts the connection and never answers shows the busy state, not an error."""
    env.errors = []
    page = _page(env)
    env.fx.engine("busy")
    env.to_list(page)
    page.click("#memory-open")
    page.wait_for_selector("#mem-state:not([hidden]) >> text=The engine is busy", timeout=30000)
    env.fx.engine("up")


def test_memory_lookback_off(env) -> None:
    """Lookback off: the page says that the memory is off with it and what to do; Lookback on shows no notice."""
    env.errors = []
    page = _page(env)
    _open(env, page)
    expect(page.locator("#mem-lookback").is_hidden(), "no notice while Lookback is on")
    _scenario(env, "lookback-off")
    _leave_and_return(env, page)
    expect(page.locator("#mem-lookback").is_visible(), "the notice shows while Lookback is off")
    text = page.inner_text("#mem-lookback")
    expect("Lookback is off" in text and "TONA_LOOKBACK=off" in text, f"it says what to do: {text!r}")
    _check(env, page, "memory-lookback-off", "lookback-off")
    _scenario(env, "default")
    _clean(env)


def test_memory_default_switch(env) -> None:
    """The switch for all projects turns the memory on for every project, also future ones."""
    env.errors = []
    _scenario(env, "off")
    page = env.open()
    _open(env, page, "#mem-off:not([hidden])")
    expect(page.get_attribute("#mem-default", "aria-checked") == "false", "off for all projects")
    expect(page.locator("#mem-default-note").is_hidden(), "no note while all projects is off")
    page.click("#mem-default")
    wait_until(
        lambda: page.get_attribute("#mem-default", "aria-checked") == "true", "the switch for all projects turns on"
    )
    wait_until(lambda: page.get_attribute("#mem-enabled", "aria-checked") == "true", "the project follows it")
    expect(page.locator("#mem-add").is_visible(), "the page works")
    expect("wins over this one" in page.inner_text("#mem-default-note"), "the note says what the first switch does")
    expect(any(c == "PUT /tona/v1/memory/default" for c in _fake(env)["calls"]), "it went through the API")
    _clean(env)


def test_memory_entries_are_text(env) -> None:
    """Markup in an entry stays text: no element is made, no script runs."""
    env.errors = []
    page = _page(env)
    _open(env, page)
    evil = '<img src=x onerror="window.__pwned=1"><b>bold</b> & "q"'
    page.fill("#mem-text", evil)
    page.click("#mem-add-btn")
    wait_until(lambda: evil in _rows(page, "#mem-list"), "the entry shows as typed")
    expect(page.locator("#mem-list img, #mem-list b").count() == 0, "no element was made from the entry")
    expect(page.evaluate("window.__pwned") is None, "no script ran")
    page.locator('#mem-list li:has-text("onerror") [data-act=edit]').click()
    expect(page.input_value(".mem-edit") == evil, "the edit field holds the exact text")
    page.keyboard.press("Escape")
    page.fill("#mem-req", evil)
    page.wait_for_timeout(500)
    expect(page.locator("#mem-use img").count() == 0, "the preview makes no element either")
    _clean(env)


def test_memory_long_and_many(env) -> None:
    """300 entries and very long ones: no layout break, nothing wider than the page."""
    env.errors = []
    page = _page(env, "many")
    _open(env, page)
    expect(page.locator("#mem-list .mem-row").count() == 300, "all 300 entries are listed")
    page.fill("#mem-text", "W" * 480)
    page.click("#mem-add-btn")
    wait_until(lambda: page.locator("#mem-list .mem-row").count() == 301, "a very long unbroken entry is added")
    over = page.evaluate("""() => {
      const edge = document.querySelector('.mem-inner').getBoundingClientRect().right + 1;
      return [...document.querySelectorAll('#mem-list .mem-row, #mem-use .mem-use-row')]
      .filter((r) => r.getBoundingClientRect().right > edge).length;
    }""")
    expect(over == 0, f"{over} rows stick out of the page")
    expect(page.locator("#mem-search-wrap").is_visible(), "a long list has a search field")
    page.fill("#mem-search", "Entry 17 of")
    wait_until(lambda: page.locator("#mem-list .mem-row").count() == 1, "the search narrows the list")
    page.fill("#mem-search", "no such words anywhere")
    wait_until(lambda: page.locator("#mem-nomatch").is_visible(), "an empty search says so")
    page.fill("#mem-search", "")
    wait_until(lambda: page.locator("#mem-list .mem-row").count() == 301, "clearing the search shows everything")
    _check(env, page, "memory-many", "many")
    _clean(env)


from memory_more_views import MEMORY_MORE  # noqa: E402

MEMORY = [
    test_memory_page,
    test_memory_actions,
    test_memory_states,
    test_memory_engine_states,
    test_memory_engine_busy_for_real,
    test_memory_default_switch,
    test_memory_lookback_off,
    test_memory_entries_are_text,
    test_memory_long_and_many,
    *MEMORY_MORE,
]
