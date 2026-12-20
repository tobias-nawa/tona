# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for #1511: search finds a one-letter typo, snippets are plain text, the notes tree searches text."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000
BODY = "The kitchen renovation needs **new** counters, see [the plan](https://example.com/p) and `budget.xlsx`."

SEED_JS = """async (body) => {
  const h = { "X-Tona-App": "1", "Content-Type": "application/json" };
  await fetch("/api/notes/pages", {
    method: "POST", headers: h,
    body: JSON.stringify({ parent: "", name: "Renovation", text: "# Renovation\\n\\n" + body }),
  });
}"""


def _seed(page) -> None:
    page.evaluate(SEED_JS, BODY)


def test_search_typo_and_plain_snippet(env) -> None:
    """Ctrl+K finds the page with a swapped-letter typo and shows its snippet without Markdown marks."""
    page = env.open()
    _seed(page)
    if env.phone:
        env.to_list(page)
        page.click("#search-open-phone")
    else:
        page.keyboard.press("Control+k")
    page.wait_for_selector("#view-search", state="visible", timeout=WAIT)
    page.keyboard.type("kithcen")
    page.wait_for_selector("#search-results .hit", timeout=WAIT)
    text = page.inner_text("#search-results")
    expect("Renovation" in text, f"a one-letter typo finds the page: {text!r}")
    for mark in ("**", "](", "`"):
        expect(mark not in text, f"the snippet shows no Markdown mark {mark!r}: {text!r}")
    expect("new counters" in text, f"the snippet keeps the words: {text!r}")
    page.keyboard.press("Escape")


def test_notes_tree_searches_text(env) -> None:
    """The notes tree filter matches words inside a page, also with a typo, and shows them under the name."""
    page = env.open()
    _seed(page)
    if env.phone:
        env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Renovation", timeout=WAIT)
    page.fill("#note-search", "counters")
    wait_until(lambda: page.locator("#note-tree .pg-snippet").count() == 1, "a word in the text lists the page")
    snippet = page.inner_text("#note-tree .pg-snippet")
    expect("**" not in snippet and "](" not in snippet, f"the sidebar snippet is plain text: {snippet!r}")
    page.fill("#note-search", "countres")
    wait_until(lambda: page.locator("#note-tree .pg-snippet").count() == 1, "a typo in the text still lists the page")
    page.fill("#note-search", "Renov")
    wait_until(lambda: page.locator("#note-tree .pgname", has_text="Renovation").count() == 1, "the name still matches")
    page.fill("#note-search", "zzzzqq")
    wait_until(lambda: page.locator("#note-tree .coming").count() == 1, "no match says so")
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"the page scrolls sideways by {wide}px")


SEARCH_TYPOS = [test_search_typo_and_plain_snippet, test_notes_tree_searches_text]
