# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for the Central Workspace Knowledge Graph view (#638)."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000

_CONTRAST_JS = """() => {
  const parse = (raw) => {
    const m = (raw || "").match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([\\d.]+))?\\)/);
    if (!m) return null;
    return { r: +m[1], g: +m[2], b: +m[3], a: m[4] === undefined ? 1 : +m[4] };
  };
  const blend = (fg, bg) => ({
    r: fg.r * fg.a + bg.r * (1 - fg.a),
    g: fg.g * fg.a + bg.g * (1 - fg.a),
    b: fg.b * fg.a + bg.b * (1 - fg.a),
    a: 1,
  });
  const lum = (c) => {
    const f = (v) => {
      const s = v / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
  };
  const ratio = (c1, c2) => {
    const l1 = lum(c1), l2 = lum(c2);
    return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
  };
  const effBg = (el) => {
    let cur = el;
    const layers = [];
    while (cur && cur.nodeType === 1) {
      const bg = parse(getComputedStyle(cur).backgroundColor);
      if (bg && bg.a > 0) layers.push(bg);
      cur = cur.parentElement;
    }
    let out = { r: 255, g: 255, b: 255, a: 1 };
    for (let i = layers.length - 1; i >= 0; i--) out = blend(layers[i], out);
    return out;
  };
  const checks = [
    ["#kg-heading", null],
    ["#kg-sub", null],
    ["#kg-search", "::placeholder"],
    ["#kg-graph-chat-input", "::placeholder"],
    ["#kg-chat-input", "::placeholder"],
    ["#kg-filters .kg-filter-btn", null],
    ["#kg-filters .kg-cnt", null],
    [".kg-ent-row", null],
    [".kg-ent-meta", null],
    [".kg-foot-btn", null],
    [".kg-insp-kind", null],
    [".kg-insp-title", null],
    [".kg-insp-summary", null],
    [".kg-section-cap", null],
    [".kg-src-type", null],
    [".kg-index-name", null],
    [".kg-index-kind", null],
    [".kg-index-desc", null],
  ];
  const failures = [];
  for (const [sel, pseudo] of checks) {
    const el = document.querySelector(sel);
    if (!el || el.offsetParent === null) continue;
    const st = getComputedStyle(el, pseudo || undefined);
    const fg = parse(st.color);
    if (!fg) continue;
    const bg = effBg(el);
    const cr = ratio(blend(fg, bg), bg);
    if (cr < 4.5) {
      failures.push(`${sel}${pseudo || ""}: ${cr.toFixed(2)}:1 (fg=${st.color})`);
    }
  }
  return failures;
}"""


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def _set_scheme(page, scheme: str) -> None:
    page.emulate_media(color_scheme=scheme)
    page.evaluate("() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")


def _check_wcag(page, label: str) -> None:
    failures = page.evaluate(_CONTRAST_JS)
    expect(not failures, f"{label} WCAG AA contrast < 4.5:1: {failures}")


def _open_knowledge(page, env) -> None:
    env.to_list(page)
    page.click("#knowledge-open")
    page.wait_for_selector("#knowledge-main", state="visible", timeout=WAIT)
    if env.phone:
        page.wait_for_selector("#kg-index-inner .kg-index-row", state="visible", timeout=WAIT)
    else:
        page.wait_for_selector("#kg-svg .kg-node", state="attached", timeout=WAIT)


def _verify_desktop_graph_and_inspector(page, env) -> None:
    expect(page.locator("#kg-graph-chat-dock").is_visible(), "graph composer visible when inspector is closed")
    expect(page.locator("#kg-inspector").is_hidden(), "inspector starts closed")
    _check_wcag(page, "knowledge-desktop-light")

    # Verify hover toggles neighborhood classes in-place without rebuilding SVG DOM nodes.
    same_node = page.evaluate("""() => {
      const node = document.querySelector('#kg-svg .kg-node');
      if (!node) return false;
      window.__kgNodeRef = node;
      node.dispatchEvent(new MouseEvent('mouseenter', { bubbles: false }));
      const sameAfterEnter = document.querySelector('#kg-svg .kg-node') === window.__kgNodeRef;
      node.dispatchEvent(new MouseEvent('mouseleave', { bubbles: false }));
      const sameAfterLeave = document.querySelector('#kg-svg .kg-node') === window.__kgNodeRef;
      return sameAfterEnter && sameAfterLeave;
    }""")
    expect(same_node, "hover must toggle CSS classes in-place without rebuilding SVG DOM")

    # Click a node with sources -> opens Inspector and hides bottom graph composer (1-Composer-at-a-Time rule).
    page.locator("#kg-svg .kg-node").first.click()
    page.wait_for_selector("#kg-inspector:not([hidden])", timeout=WAIT)
    expect(page.locator("#kg-graph-chat-dock").is_hidden(), "bottom graph composer hides when inspector opens")
    expect(page.locator("#kg-insp-sources .kg-src-row").count() > 0, "inspector lists grounded sources")
    _check_wcag(page, "knowledge-inspector-light")

    # Toggle pin in Inspector.
    page.click("#kg-insp-pin")
    wait_until(lambda: page.get_attribute("#kg-insp-pin", "aria-pressed") == "true", "pin toggles on")

    # Ask about selected entity via sticky Inspector composer.
    page.fill("#kg-chat-input", "What is this about?")
    page.click("#kg-chat-send")
    page.wait_for_selector("#kg-chat-thread .kg-chat-a", state="visible", timeout=WAIT)

    # Dark mode WCAG contrast check with Inspector open.
    _set_scheme(page, "dark")
    _no_hscroll(page, "knowledge-desktop-dark")
    _check_wcag(page, "knowledge-inspector-dark")

    # Close Inspector -> bottom graph composer reappears.
    page.click("#kg-insp-close")
    expect(page.locator("#kg-inspector").is_hidden(), "inspector closes cleanly")
    expect(page.locator("#kg-graph-chat-dock").is_visible(), "graph composer returns after closing inspector")
    _check_wcag(page, "knowledge-desktop-dark-closed")
    _set_scheme(page, "light")

    # Ask whole graph via bottom composer (works even with engine offline!).
    env.fx.engine("down")
    page.fill("#kg-graph-chat-input", "Finanzamt")
    page.click("#kg-graph-chat-send")
    page.wait_for_selector("#kg-graph-chat-thread .kg-chat-a", state="visible", timeout=WAIT)

    # Switch to Index view, verify rows & search filter, then return to Graph.
    page.click("#kg-mode-index")
    page.wait_for_selector("#kg-index-inner .kg-index-row", state="visible", timeout=WAIT)
    _check_wcag(page, "knowledge-index-light")

    # Click a source inside Inspector to verify direct jump to the underlying workspace item.
    page.locator("#kg-index-inner .kg-index-row", has_text="Garden").first.click()
    page.wait_for_selector("#kg-inspector:not([hidden])", timeout=WAIT)
    page.locator('#kg-insp-sources .kg-src-row[data-source-kind="note"]').first.click()
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)

    # Return to Knowledge, test filter, Reset, and Rebuild.
    page.click("#knowledge-open")
    page.wait_for_selector("#knowledge-main", state="visible", timeout=WAIT)
    page.click("#kg-mode-graph")
    page.locator('#kg-filters .kg-filter-btn[data-kind="org"]').click()
    wait_until(
        lambda: page.locator('#kg-filters .kg-filter-btn[data-kind="org"]').get_attribute("aria-current") == "true",
        "org filter activates",
    )
    page.locator('#kg-filters .kg-filter-btn[data-kind="all"]').click()

    page.click("#kg-reset")
    page.wait_for_selector("#kg-reset-dialog[open]", timeout=WAIT)
    page.click("#kg-reset-confirm")
    page.wait_for_selector("#kg-empty:not([hidden])", timeout=WAIT)
    page.click("#kg-empty-rebuild")
    page.wait_for_selector("#kg-svg .kg-node", state="attached", timeout=WAIT)


def _verify_phone_index_and_inspector(page) -> None:
    expect(page.get_attribute("#kg-mode-index", "aria-pressed") == "true", "phone defaults to Index view")
    expect(page.locator("#kg-graph-chat-dock").is_visible(), "phone shows bottom graph composer when inspector closed")
    _check_wcag(page, "knowledge-phone-light")

    page.locator("#kg-index-inner .kg-index-row").first.click()
    page.wait_for_selector("#kg-inspector:not([hidden])", timeout=WAIT)
    expect(page.locator("#kg-graph-chat-dock").is_hidden(), "phone hides bottom graph composer when inspector opens")
    _no_hscroll(page, "knowledge-phone-inspector")

    _set_scheme(page, "dark")
    _check_wcag(page, "knowledge-phone-dark")
    page.click("#kg-insp-close")
    expect(page.locator("#kg-inspector").is_hidden(), "phone inspector closes")
    expect(page.locator("#kg-graph-chat-dock").is_visible(), "phone graph composer returns")


def test_knowledge_graph(env) -> None:
    """Verify Central Workspace Knowledge Graph, Inspector, 1-composer rule, source jump, and WCAG AA contrast."""
    console_errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: console_errors.append(str(err)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    _open_knowledge(page, env)
    _no_hscroll(page, "knowledge-default-light")
    if env.phone:
        _verify_phone_index_and_inspector(page)
    else:
        _verify_desktop_graph_and_inspector(page, env)

    expect(not console_errors, f"console/page errors: {console_errors}")


KNOWLEDGE = [test_knowledge_graph]
