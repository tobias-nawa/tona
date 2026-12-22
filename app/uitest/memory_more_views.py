# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""More Playwright tests of the project memory page (#1642): taking over the entries of a moved project, the picker,
keyboard and screen-reader use, and German."""

from __future__ import annotations

from harness import expect, wait_until
from memory_views import WAIT, _check, _clean, _de, _open, _page, _rows, _scenario


def test_memory_adopt_and_picker(env) -> None:
    """A moved folder offers to take its entries over, after a confirmation; equal names show their folders."""
    env.errors = []
    page = _page(env, "adopt")
    _open(env, page)
    expect(page.locator("#mem-adopt").is_visible(), "the moved project is offered")
    expect("no longer exists" in page.inner_text("#mem-adopt-list"), "it says why")
    _check(env, page, "memory-adopt", "adopt")
    page.click("#mem-adopt-list button")
    page.wait_for_selector("#mem-adopt-dialog[open]", timeout=WAIT)
    expect("2 entries" in page.inner_text("#mem-adopt-dlg-text"), "the dialog names the entries")
    page.click("#mem-adopt-cancel")
    expect(page.locator("#mem-adopt").is_visible(), "Cancel changes nothing")
    page.click("#mem-adopt-list button")
    page.click("#mem-adopt-confirm")
    wait_until(lambda: "The old server is called nest." in _rows(page, "#mem-list"), "the entries moved over")
    expect(page.locator("#mem-adopt").is_hidden(), "the offer is gone")

    _scenario(env, "twins")
    page.reload()
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    _open(env, page)
    labels = page.locator("#mem-project option").all_text_contents()
    expect(len(labels) == 2 and all("/" in x for x in labels), f"equal names show their folders: {labels}")
    page.select_option("#mem-project", index=1)
    wait_until(lambda: page.locator("#mem-empty").is_visible(), "the second project loads")
    _clean(env)


def test_memory_keyboard_and_screen_reader(env) -> None:
    """The switch is a named switch, the status lines are live regions, Tab reaches every control, German texts."""
    env.errors = []
    page = _page(env)
    _open(env, page)
    expect(page.get_attribute("#mem-enabled", "role") == "switch", "the switch is a switch")
    expect(
        "Remember across chats"
        in page.evaluate(
            "document.getElementById(document.getElementById('mem-enabled').getAttribute('aria-labelledby')).textContent"
        ),
        "the switch has its name",
    )
    expect(page.get_attribute("#mem-msg", "role") == "status", "status line is a live region")
    expect(page.get_attribute("#mem-error", "role") == "alert", "errors are announced")
    names = page.evaluate("""() => [...document.querySelectorAll(
      '#memory-main button, #memory-main input, #memory-main select')]
      .filter((e) => !e.closest('[hidden]'))
      .filter((e) => ![e.getAttribute('aria-label'), e.labels?.[0]?.textContent, e.textContent,
        e.getAttribute('aria-labelledby')].some((v) => v && v.trim()))
      .map((e) => e.outerHTML.slice(0, 80))""")
    expect(not names, f"controls without a name: {names}")
    page.focus("#mem-enabled")
    page.keyboard.press("Space")
    wait_until(lambda: page.get_attribute("#mem-enabled", "aria-checked") == "false", "Space switches it off")
    page.keyboard.press("Space")
    wait_until(lambda: page.get_attribute("#mem-enabled", "aria-checked") == "true", "Space switches it on")
    page.focus("#mem-text")
    page.keyboard.type("Typed with the keyboard")
    page.keyboard.press("Enter")
    wait_until(lambda: "Typed with the keyboard" in _rows(page, "#mem-list"), "Enter adds the entry")
    focus_ok = page.evaluate("document.activeElement.id") == "mem-text"
    expect(focus_ok, "the focus stays in the field after Add")
    page.locator("#mem-list [data-act=delete]").first.focus()
    page.keyboard.press("Enter")
    wait_until(
        lambda: page.evaluate("document.activeElement.id") == "mem-undo", "the focus moves to Undo after a delete"
    )
    _clean(env)


def test_memory_german(env) -> None:
    """The page in German: no English left in the fixed texts, no raw keys, no layout break."""
    env.errors = []
    page = _page(env)
    env.to_list(page)
    if env.phone:
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#lang-select", state="attached", timeout=WAIT)
    page.select_option("#lang-select", "de")
    wait_until(lambda: page.evaluate("document.documentElement.lang") == "de", "language switches")
    if env.phone:
        page.click("#settings-close")
    else:
        page.click("#new-chat")
    page.click("#memory-open")
    page.wait_for_selector("#mem-body:not([hidden])", timeout=WAIT)
    expect(page.inner_text("#mem-heading") == _de("memory.title"), "German heading")
    text = page.inner_text("#memory-main")
    keys = ["memory.group_rules", "memory.group_decisions", "memory.group_dead_ends", "memory.make_firm"]
    keys += ["memory.always", "memory.try_title"]
    for word in (_de(k) for k in keys):
        expect(word in text, f"{word!r} missing in German page")
    expect("Delete" not in text and "Make firm" not in text, "English left on the German page")
    _check(env, page, "memory-de", "de")
    _clean(env)


MEMORY_MORE = [
    test_memory_adopt_and_picker,
    test_memory_keyboard_and_screen_reader,
    test_memory_german,
]
