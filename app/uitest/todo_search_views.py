# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright test for #1306: a todo is found by Ctrl+K and a click opens it in the Todos view."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000


def test_search_finds_a_todo_and_opens_it(env) -> None:
    """A todo without a due date (so not in Today) is a hit of its own group; the hit opens its detail."""
    page = env.open()
    if env.phone:
        env.to_list(page)
        page.click("#search-open-phone")
    else:
        page.keyboard.press("Control+k")
    page.wait_for_selector("#view-search", state="visible", timeout=WAIT)
    page.keyboard.type("air filter")
    page.wait_for_selector("#search-results .hit", timeout=WAIT)
    heads = [h.lower() for h in page.locator("#search-results h3").all_inner_texts()]
    expect("todos" in heads, f"the todo has a group of its own: {heads!r}")
    page.click("#search-results .hit:has-text('Order replacement')")
    wait_until(lambda: page.get_attribute("#app", "data-section") == "todos", "the hit opens the Todos view")
    wait_until(
        lambda: page.input_value("#todo-detail-title") == "Order replacement air filter",
        "the detail of the found todo is open",
    )
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"the page scrolls sideways by {wide}px")


TODO_SEARCH = [test_search_finds_a_todo_and_opens_it]
