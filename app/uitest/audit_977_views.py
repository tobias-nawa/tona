# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for #977: Notes.done mid-save edits, ensureChat/Sources.load races, and German Knowledge Graph."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000

_INSTALL_FETCH_GATE_JS = """
([pattern, methodFilter]) => {
  if (!window.__origFetch977) window.__origFetch977 = window.fetch.bind(window);
  window.__gate977 = { armed: true, held: false, done: false, release: null };
  window.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : (input?.url || "");
    const method = (init?.method || (typeof input === "object" ? input?.method : "") || "GET").toUpperCase();
    const g = window.__gate977;
    if (g.armed && url.includes(pattern) && (!methodFilter || method === methodFilter)) {
      g.armed = false;
      g.held = true;
      const resp = await window.__origFetch977(input, init);
      await new Promise((resolve) => { g.release = resolve; });
      g.done = true;
      return resp;
    }
    return window.__origFetch977(input, init);
  };
}
"""

_RELEASE_FETCH_GATE_JS = """
async () => {
  const g = window.__gate977;
  if (g && g.release) g.release();
  await new Promise((r) => setTimeout(r, 80));
  if (window.__origFetch977) window.fetch = window.__origFetch977;
}
"""


def _wait_gate_held(page) -> None:
    wait_until(lambda: page.evaluate("() => Boolean(window.__gate977?.held)"), "gated fetch started")


def _release_and_settle(page) -> None:
    wait_until(lambda: page.evaluate("() => Boolean(window.__gate977?.release)"), "gated fetch response ready")
    page.evaluate(_RELEASE_FETCH_GATE_JS)
    wait_until(lambda: page.evaluate("() => Boolean(window.__gate977?.done)"), "gated fetch finished")


def test_audit977_notes_done_preserves_mid_save_edits(env) -> None:
    """Clicking Done -> Save and typing while PUT /api/notes/page is in flight stays in edit mode and keeps edits."""
    page = env.open()
    env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    page.locator("#note-tree >> text=Reading list").click()
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    page.click("#note-edit")
    page.wait_for_selector("#note-editor:not([hidden])", timeout=WAIT)

    page.fill("#note-editor", "Draft before Done")
    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/notes/page", "PUT"])
    page.click("#note-done")
    page.wait_for_selector("#note-dirty-dialog[open]", timeout=WAIT)
    page.click("#note-dirty-save")
    _wait_gate_held(page)

    page.fill("#note-editor", "Draft before Done + mid-save edit")
    _release_and_settle(page)

    expect(page.locator("#note-editor").is_visible(), "editor must stay open when mid-save edit remains dirty")
    got = page.input_value("#note-editor")
    expect(got == "Draft before Done + mid-save edit", f"mid-save edit lost in Notes.done(): {got!r}")
    expect(not page.locator("#note-save").is_disabled(), "Save button must stay enabled for unsaved mid-save edit")


def test_audit977_ensure_chat_race_does_not_overwrite_selected_chat(env) -> None:
    """Switching to an existing chat while ensureChat() POST /api/chats is in flight keeps the selected chat active."""
    page = env.open()
    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/chats", "POST"])
    page.fill("#input", "Prompt during chat creation")
    page.click("#send")
    _wait_gate_held(page)

    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    expect(page.inner_text("#chat-title") == "Rust lifetimes", "selected chat opened before createChat returned")

    _release_and_settle(page)
    title = page.inner_text("#chat-title")
    expect(title == "Rust lifetimes", f"stale ensureChat overwrote selected chat title: {title!r}")
    msgs = page.inner_text("#messages")
    expect("Move the value into a longer scope" in msgs, "selected chat messages remain visible")
    expect("Prompt during chat creation" not in msgs, "stale prompt must not inject into selected chat")


def test_audit977_sources_load_race_discards_stale_response(env) -> None:
    """Out-of-order Sources.load() response from an earlier filter never overwrites the newer list."""
    page = env.open()
    env.to_list(page)
    page.click("#tab-sources")
    page.wait_for_selector("#src-list .src", timeout=WAIT)
    all_count = page.locator("#src-list .src").count()
    expect(all_count >= 2, "expected seeded sources")

    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/sources", "GET"])
    page.click('#src-filters .chip[data-kind="web"]')
    _wait_gate_held(page)
    page.click('#src-filters .chip[data-kind=""]')
    wait_until(lambda: page.locator("#src-list .src").count() == all_count, "all sources restored")

    _release_and_settle(page)
    got_count = page.locator("#src-list .src").count()
    expect(
        got_count == all_count,
        f"stale Sources.load() overwrote all-sources list: got {got_count}, want {all_count}",
    )


def test_audit977_german_knowledge_graph_localization(env) -> None:
    """Knowledge Graph cards, index rows, inspector labels, and empty states localize cleanly in German."""
    page = env.open()
    if env.phone:
        env.to_list(page)
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)
    page.select_option("#lang-select", "de")
    wait_until(lambda: page.get_attribute("html", "lang") == "de", "locale switches to German")

    if env.phone:
        page.click("#settings-close")
        env.to_list(page)
    page.click("#knowledge-open")
    page.wait_for_selector("#knowledge-main", state="visible", timeout=WAIT)

    if env.phone:
        page.wait_for_selector("#kg-index-inner .kg-index-row", state="visible", timeout=WAIT)
        index_text = page.inner_text("#kg-index-inner")
        expect("Quelle" in index_text, f"German index rows missing Quelle(n): {index_text!r}")
        expect(
            "1 source" not in index_text and " sources" not in index_text,
            f"English source count leaked: {index_text!r}",
        )
        page.locator("#kg-index-inner .kg-index-row").first.click()
    else:
        page.wait_for_selector("#kg-svg .kg-node", state="attached", timeout=WAIT)
        svg_text = page.locator("#kg-svg").text_content() or ""
        expect("Quelle" in svg_text, f"German graph cards missing Quelle(n): {svg_text!r}")
        expect("1 source" not in svg_text and " sources" not in svg_text, f"English source count leaked: {svg_text!r}")
        expect(
            "Organization" not in svg_text and "Decision" not in svg_text,
            f"English kind label leaked: {svg_text!r}",
        )
        page.locator("#kg-svg .kg-node").first.click()

    page.wait_for_selector("#kg-inspector:not([hidden])", timeout=WAIT)
    insp_text = page.inner_text("#kg-inspector")
    for eng in ("Organization", "Decision", "Document"):
        expect(eng not in insp_text, f"English label {eng!r} leaked in German inspector: {insp_text!r}")

    page.click("#kg-insp-close")
    page.click("#kg-mode-index")
    search_sel = "#kg-search-phone" if env.phone else "#kg-search"
    page.fill(search_sel, "zzzz-no-match-977")
    wait_until(
        lambda: "Keine Themen entsprechen diesem Filter." in page.inner_text("#kg-index-inner"),
        "German empty filter message rendered in Index view",
    )


AUDIT_977 = [
    test_audit977_notes_done_preserves_mid_save_edits,
    test_audit977_ensure_chat_race_does_not_overwrite_selected_chat,
    test_audit977_sources_load_race_discards_stale_response,
    test_audit977_german_knowledge_graph_localization,
]
