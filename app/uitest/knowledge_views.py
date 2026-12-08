# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for the interactive Knowledge Graph view (#113)."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def _open_knowledge(page, env) -> None:
    env.to_list(page)
    page.click("#knowledge-open")
    page.wait_for_selector("#knowledge-main", state="visible", timeout=WAIT)
    page.wait_for_selector("#kg-svg .kg-node", state="attached", timeout=WAIT)


def _verify_click_through_and_history(page) -> None:
    # Click center product node ("server") -> inspector shows files and attached entries.
    page.locator('#kg-svg .kg-node[data-node-id="product:server"]').click()
    page.wait_for_selector("#kg-inspector:not([hidden])", timeout=WAIT)
    insp_text = page.inner_text("#kg-insp-body")
    expect("server" in insp_text, "inspector shows clicked product scope")
    expect("engine/server/tona_v1/routes_v1.cpp" in insp_text, "inspector lists linked files under scope")

    # Click through to superseded decision D1 from inspector list -> shows history chain D1 -> D2 and reason.
    page.locator("#kg-insp-body .kg-chain-btn", has_text="D1").click()
    wait_until(lambda: "Superseded by D2" in page.inner_text("#kg-insp-body"), "D1 shows superseded status")
    d1_text = page.inner_text("#kg-insp-body")
    expect("Expanded confirmation header to all admin mutation routes" in d1_text, "D1 shows superseding reason")
    expect("decision history" in d1_text.lower(), "history chain section renders")
    expect("Section 1" in d1_text, "section provenance renders")

    # Follow history chain to active D2, then click linked file module.
    page.locator('#kg-insp-body .kg-chain-btn[data-node-id="entry:deadbeef12345678:D2"]').click()
    wait_until(lambda: "Active" in page.inner_text("#kg-insp-body"), "D2 shows active status")
    page.locator("#kg-insp-body .kg-link-btn", has_text="routes_v1.cpp").click()
    wait_until(lambda: "routes_v1.cpp" in page.inner_text("#kg-insp-body"), "clicking file selects module node")
    page.click("#kg-insp-close")
    expect(page.locator("#kg-inspector").is_hidden(), "inspector closes cleanly")


def _verify_filters_history_and_search(page) -> None:
    expect(page.locator("#kg-svg .kg-node.is-superseded").count() == 2, "two superseded nodes shown by default")
    expect(page.locator("#kg-svg .kg-edge-superseded_by").count() == 2, "two superseded history arrows shown")

    # Turn off Show history -> superseded nodes and arrows hide.
    page.click("#kg-history-toggle")
    wait_until(lambda: page.locator("#kg-svg .kg-node.is-superseded").count() == 0, "superseded nodes hidden")
    expect(page.locator("#kg-svg .kg-edge-superseded_by").count() == 0, "superseded arrows hidden")

    # Turn Show history back on.
    page.click("#kg-history-toggle")
    wait_until(lambda: page.locator("#kg-svg .kg-node.is-superseded").count() == 2, "superseded nodes restored")

    # Kind filter chips narrow the graph cleanly.
    page.locator('#kg-filters .chip[data-kind="rules"]').click()
    wait_until(lambda: page.locator("#kg-svg .kg-node.kg-type-entry").count() == 2, "Rules chip shows 2 rules")
    page.locator('#kg-filters .chip[data-kind="tasks"]').click()
    wait_until(lambda: page.locator("#kg-svg .kg-node.kg-type-entry").count() == 1, "Tasks chip shows 1 open task")
    page.locator('#kg-filters .chip[data-kind="all"]').click()
    wait_until(lambda: page.locator("#kg-svg .kg-node.kg-type-entry").count() == 9, "All chip restores all 9 entries")

    # Search dims non-matching nodes and keeps matching ones bright.
    page.fill("#kg-search", "innerHTML")
    wait_until(lambda: page.locator("#kg-svg .kg-node.is-dim").count() > 0, "search dims non-matching nodes")
    page.fill("#kg-search", "")
    wait_until(lambda: page.locator("#kg-svg .kg-node.is-dim").count() == 0, "clearing search removes dim state")


def _verify_empty_and_offline_states(page, env) -> None:
    env.fx.engine("ledger-empty")
    page.click("#kg-refresh")
    page.wait_for_selector("#kg-empty:not([hidden])", timeout=WAIT)
    expect("No knowledge entries yet" in page.inner_text("#kg-empty"), "empty state shows calm explanation")

    env.fx.engine("down")
    page.click("#kg-empty-refresh")
    wait_until(lambda: "Engine is not running" in page.inner_text("#kg-empty"), "offline engine shows calm state")


def test_knowledge_graph(env) -> None:
    """Verify Knowledge Graph rendering, click-through inspector, history toggle, filters, and empty state."""
    console_errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: console_errors.append(str(err)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    _open_knowledge(page, env)
    _no_hscroll(page, "knowledge-default-light")
    _verify_click_through_and_history(page)
    _verify_filters_history_and_search(page)

    page.emulate_media(color_scheme="dark")
    _no_hscroll(page, "knowledge-dark")

    _verify_empty_and_offline_states(page, env)
    expect(not console_errors, f"console/page errors: {console_errors}")


KNOWLEDGE = [test_knowledge_graph]
