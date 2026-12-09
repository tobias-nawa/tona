# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Automated Playwright localization wiring and EN/DE completeness audits (#662).

Two live browser audits run in CI whenever app/ changes:
1. Pseudo-locale (`?locale=qps`) wiring audit: walks every visible text node plus placeholder,
   title, and aria-label across every major view and dialog and fails on any UI string not
   wrapped in U+27E6..U+27E7 pseudo-localization markers.
2. Live EN vs. DE diff audit: collects visible UI strings in English and German across the same
   views and fails on any string that remains identical unless explicitly allowlisted as a
   loanword, brand/technical term, or seeded user fixture content.
"""

from __future__ import annotations

import re

from harness import Fixture, expect, fixture_binary, settle, wait_until

WAIT = 15000
PSEUDO_OPEN = "\u27e6"
PSEUDO_CLOSE = "\u27e7"

# Collects visible UI text nodes and placeholder/title/aria-label attributes, skipping user-data containers.
DOM_AUDIT_JS = """
() => {
  const SKIP_TEXT = [
    "#messages .md", "#messages .msg-content", "#messages li.msg.user", "#model-name",
    "#chat-list", "#note-tree", "#note-body", "#note-links", "#note-journal",
    ".widget .wh b", ".widget .md", ".widget table", ".widget .kp", ".widget .lines",
    "#doc-preview-paper", "#doc-vw-reader", "#doc-pages",
    "#doc-detail-title", "#doc-detail-path", "#doc-detail-summary", "#doc-folder-tree",
    "#doc-rows .doc-row-title", "#doc-rows .doc-row-meta-left", "#doc-meta-strip .doc-meta-v",
    "#todo-project-list .todo-view-name", "#todo-scroll .todo-title", "#todo-scroll .todo-sub",
    "#todo-origin-label", "#todo-origin-excerpt", "#todo-plan-focus .todo-plan-item-title",
    "#todo-plan-focus .todo-plan-item-why", "#todo-plan-defer .todo-plan-item-title",
    "#todo-plan-defer .todo-plan-item-why", "#todo-plan-note", "#src-list .src b",
    "#src-name", "#src-text", "#kg-svg", "#kg-insp-name", "#kg-insp-summary", ".kg-ent-name",
    "#sched-list .sched-title", "#sched-list .sched-what b", "#sched-list .sched-when",
    "#sched-list .sched-last", "#sched-list .sched-who", "#about-version",
    "#engine-url", "#lang-select", "#onboard-lang", "#model-list", "#about-licenses-text",
    "#doc-version-list .doc-ver-cue:not(.is-active)", "#doc-version-list .doc-ver-meta",
    "#doc-vw-title", "#doc-vw-folder", "#doc-folder-label", "#chat-title",
    "code", "kbd", "pre", "svg", "script", "style", "option"
  ].join(", ");
  const isVisible = (el) => {
    if (!el || el.nodeType !== 1) return false;
    if (el.closest("[hidden], .sr")) return false;
    const st = getComputedStyle(el);
    if (st.display === "none" || st.visibility === "hidden" || Number(st.opacity) === 0) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  const tagOf = (el) => {
    const id = el.id ? "#" + el.id : "";
    const cls = typeof el.className === "string" && el.className.trim()
      ? "." + el.className.trim().split(/\\s+/).slice(0, 2).join(".") : "";
    return `${el.tagName.toLowerCase()}${id}${cls}`;
  };
  const items = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let node;
  while ((node = walker.nextNode())) {
    const text = node.textContent.replace(/\\s+/g, " ").trim();
    if (!text) continue;
    const el = node.parentElement;
    if (!isVisible(el) || el.closest(SKIP_TEXT)) continue;
    items.push({ kind: "text", sel: tagOf(el), val: text });
  }
  for (const el of document.querySelectorAll("[placeholder], [title], [aria-label]")) {
    if (!isVisible(el) || el.closest("#note-tree, #kg-svg")) continue;
    for (const attr of ["placeholder", "title", "aria-label"]) {
      const val = (el.getAttribute(attr) || "").replace(/\\s+/g, " ").trim();
      if (!val) continue;
      items.push({ kind: attr, sel: tagOf(el), val });
    }
  }
  return items;
}
"""

# Numeric, version, date, currency, size, or punctuation-only strings never require translation.
NON_TEXT_RE = re.compile(
    r"^(?:[\d.,:%+\-·/×—–()\s]+"
    r"|v\d+(?:/\d+)?"
    r"|\d{4}-\d{2}-\d{2}"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}(?:,\s*\d{4})?"
    r"|\d+(?:\.\d+)?\s*(?:B|KB|MB|GB|EUR|USD|%|ms|s|min|px)"
    r"|https?://\S+"
    r"|YYYY-MM-DD)$"
)

# Intentional brand, technical, or seeded user-content literals that do not pass through XLIFF.
PSEUDO_ALLOWLIST = {
    "tona",
    "Tona",
    "PDF",
    "TXT",
    "MD",
    "MIT",
    "Esc",
    "Ctrl K",
    "English",
    "Deutsch",
    "German",
    "Garden plan",
    "Rust lifetimes",
    "Month-end close",
    "Reading list",
    "Home",
    "Work",
    "Finance",
    "Personal",
    "Cloud",
    "AWS",
    "Tax",
    "Utilities",
    "Manuals",
    "Workshop",
    "Invoice",
    "Helios-9 Compressor Manual",
    "Electricity Invoice March 2025",
    "AWS Europe Invoice March 2026",
    "corrupt scan",
    "Finanzamt",
    "Stadtwerke",
    "Amazon Web Services",
    "helios-9-manual.txt",
    "electricity-bill-march.pdf",
    "127.0.0.1",
}

# Loanwords, technical terms, and symbols legitimately identical in English and German.
EN_DE_IDENTICAL_ALLOWLIST = PSEUDO_ALLOWLIST | {
    "Chat",
    "Chats",
    "Canvas",
    "Graph",
    "Engine & Status",
    "System",
    "Status",
    "Region",
    "Web",
    "+ Widget",
    "Markdown",
    "CSV",
    "JSON",
    "LAN",
    "URL",
    "QR",
    "OK",
    "OFL",
    "Name",
    "Backup",
    "Format",
    "IBM Plex Sans",
    "JetBrains Mono",
    "Tona-App",
}


def _open_with_locale(ctx, link: str, locale: str):
    url = link.replace("/#token=", f"/?locale={locale}#token=")
    page = ctx.new_page()
    page.goto(url)
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    page.wait_for_selector("#chat-list li", state="attached", timeout=WAIT)
    wait_until(lambda: page.get_attribute("html", "lang") == locale, f"html[lang] == {locale}")
    settle()
    return page


def _is_ignorable_literal(val: str, allowlist: set[str]) -> bool:
    if not val or NON_TEXT_RE.match(val):
        return True
    if val in allowlist:
        return True
    # Strip trailing punctuation/ellipsis for single-token brand/loanword checks.
    trimmed = val.strip(" .:,;…()[]·-–—")
    return bool(not trimmed or NON_TEXT_RE.match(trimmed) or trimmed in allowlist)


def _audit_qps_view(page, view_name: str, failures: list[str]) -> None:
    items = page.evaluate(DOM_AUDIT_JS)
    for item in items:
        val = item["val"]
        if PSEUDO_OPEN in val and PSEUDO_CLOSE in val:
            continue
        if _is_ignorable_literal(val, PSEUDO_ALLOWLIST):
            continue
        failures.append(f"[{view_name}] {item['sel']} ({item['kind']}): {val!r}")


def _collect_view_strings(page) -> dict[tuple[str, str], str]:
    out: dict[tuple[str, str], str] = {}
    for item in page.evaluate(DOM_AUDIT_JS):
        out[(item["sel"], item["kind"])] = item["val"]
    return out


def _open_settings(page, env) -> None:
    if env.phone:
        env.to_list(page)
        if page.locator("#tab-chats").is_visible():
            page.click("#tab-chats")
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)


def _walk_workspace_views(page, env, on_view) -> None:
    """Visits every primary view and key modal in tona-app, invoking on_view(name) at each stop."""
    # 1. Chat + Canvas
    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    on_view("chat")
    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=WAIT)
        on_view("canvas")
        page.keyboard.press("Escape")
    else:
        page.click("#canvas-toggle")
        page.wait_for_selector("#canvas-pane .widget", timeout=WAIT)
        on_view("canvas")
        page.click("#canvas-toggle")

    # 2. Sources
    env.to_list(page)
    page.click("#tab-sources")
    page.wait_for_selector("#view-sources", state="visible", timeout=WAIT)
    on_view("sources")

    # 3. Notes + Version History
    env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    page.click("#note-tree >> text=Reading list")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    on_view("notes")
    if page.locator("#note-versions-btn").is_visible():
        page.click("#note-versions-btn")
        page.wait_for_selector("#note-history-panel:not([hidden])", timeout=WAIT)
        on_view("notes-history")
        page.click("#note-history-close")
    if env.phone and page.locator("#note-back").is_visible():
        page.click("#note-back")

    # 4. Documents + Versions + Viewer
    env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.locator("#doc-rows .doc-row", has_text="Helios-9 Compressor Manual").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    page.click("#doc-version-btn")
    page.wait_for_selector("#doc-version-bar:not([hidden])", timeout=WAIT)
    page.locator('#doc-version-list .doc-ver-row[data-version-num="1"]').click()
    page.wait_for_selector("#doc-version-hist-bar:not([hidden])", timeout=WAIT)
    on_view("documents-versions")
    page.click("#doc-open-viewer")
    page.wait_for_selector("#doc-viewer-modal:not([hidden])", timeout=WAIT)
    on_view("documents-viewer")
    page.click("#doc-vw-close")
    wait_until(lambda: not page.locator("#doc-viewer-modal").is_visible(), "viewer closed")
    page.click("#doc-ver-latest")
    page.click("#doc-version-btn")
    if env.phone and page.locator("#doc-back").is_visible():
        page.click("#doc-back")

    # 5. Todos + Detail + New List dialog + AI Day Planner
    _walk_todos_and_secondary(page, env, on_view)


def _walk_todos_and_secondary(page, env, on_view) -> None:
    env.to_list(page)
    page.click("#tab-todos")
    page.wait_for_selector("#view-todos", state="visible", timeout=WAIT)
    wait_until(lambda: page.locator("#todo-scroll .todo-row").count() >= 1, "todos rendered")
    on_view("todos")
    page.locator("#todo-scroll .todo-row").first.click()
    page.wait_for_selector("#todo-detail:not([hidden])", timeout=WAIT)
    on_view("todos-detail")
    page.click("#todo-detail-close")
    if not env.phone:
        page.click("#todo-new-list")
        page.wait_for_selector("#todo-list-dialog[open]", timeout=WAIT)
        on_view("todos-new-list")
        page.click("#todo-list-cancel")
    plan_btn = "#todo-phone-plan" if env.phone else "#todo-plan-open"
    page.click(plan_btn)
    page.wait_for_selector("#todo-plan-workspace:not([hidden])", timeout=WAIT)
    on_view("todos-plan")
    page.click("#todo-plan-cancel")

    # 6. Scheduled
    env.to_list(page)
    if env.phone:
        page.click("#tab-chats")
        page.click("#scheduled-open-phone")
    else:
        page.click("#scheduled-open")
    page.wait_for_selector("#scheduled-main", state="visible", timeout=WAIT)
    on_view("scheduled")
    if env.phone and page.locator("#sched-back").is_visible():
        page.click("#sched-back")

    # 7. Knowledge Graph
    env.to_list(page)
    if not env.phone:
        page.click("#knowledge-open")
        page.wait_for_selector("#knowledge-main", state="visible", timeout=WAIT)
        on_view("knowledge")

    # 8. Settings (every category tab, including Backup & Restore dialog)
    _open_settings(page, env)
    for cat in ("appearance", "engine", "privacy", "devices", "backup", "about"):
        btn = page.locator(f'.settings-cat[data-settings-cat="{cat}"]')
        if btn.is_visible():
            btn.click()
            settle()
        on_view(f"settings-{cat}")
    page.locator("#backup-restore-open").scroll_into_view_if_needed()
    page.click("#backup-restore-open")
    page.wait_for_selector("#backup-restore-dialog[open]", timeout=WAIT)
    on_view("backup-restore-dialog")
    page.click("#backup-restore-cancel")


def _audit_onboarding_qps_and_autodetect(env, failures: list[str]) -> None:
    fresh_fx = Fixture(fixture_binary(), extra_args=["-fresh"])
    browser = env.ctx.browser
    size = {"width": 400, "height": 800} if env.phone else {"width": 1280, "height": 800}
    ctx_qps = browser.new_context(viewport=size, color_scheme="light", reduced_motion="reduce", locale="en-US")
    ctx_de = browser.new_context(viewport=size, color_scheme="light", reduced_motion="reduce", locale="de-DE")
    try:
        # Pseudo-locale onboarding wiring check.
        page = ctx_qps.new_page()
        page.goto(fresh_fx.link.replace("/#token=", "/?locale=qps#token="))
        page.wait_for_selector("#onboarding:not([hidden])", timeout=WAIT)
        wait_until(lambda: page.get_attribute("html", "lang") == "qps", "onboarding loaded in qps")
        settle()
        _audit_qps_view(page, "onboarding", failures)

        # Auto-detection check: German browser Accept-Language pre-selects German onboarding!
        de_page = ctx_de.new_page()
        de_page.goto(fresh_fx.link)
        de_page.wait_for_selector("#onboarding:not([hidden])", timeout=WAIT)
        wait_until(lambda: de_page.get_attribute("html", "lang") == "de", "de-DE auto-detects German onboarding")
        expect(de_page.input_value("#onboard-lang") == "de", "onboarding picker pre-selects auto-detected de")
        expect("Willkommen bei tona" in de_page.inner_text("#onboarding"), "auto-detected German headline shown")
        expect(de_page.inner_text("#onboard-continue") == "Weiter", "auto-detected German CTA shown")
    finally:
        ctx_qps.close()
        ctx_de.close()
        fresh_fx.close()


def test_i18n_pseudo_locale_wiring_audit(env) -> None:
    """Every visible UI string across all views and modals must flow through XLIFF (verified via ?locale=qps)."""
    failures: list[str] = []
    page = _open_with_locale(env.ctx, env.fx.link, "qps")
    _walk_workspace_views(page, env, lambda name: _audit_qps_view(page, name, failures))
    _audit_onboarding_qps_and_autodetect(env, failures)
    expect(not failures, "Unwired UI strings found in pseudo-locale (qps) audit:\n  " + "\n  ".join(failures[:40]))


def test_i18n_live_en_de_diff_audit(env) -> None:
    """Every visible UI string across all views must actually change between EN and DE unless allowlisted."""
    en_by_view: dict[str, dict[tuple[str, str], str]] = {}
    de_by_view: dict[str, dict[tuple[str, str], str]] = {}

    en_page = _open_with_locale(env.ctx, env.fx.link, "en")
    _walk_workspace_views(en_page, env, lambda name: en_by_view.setdefault(name, _collect_view_strings(en_page)))

    de_page = _open_with_locale(env.ctx, env.fx.link, "de")
    _walk_workspace_views(de_page, env, lambda name: de_by_view.setdefault(name, _collect_view_strings(de_page)))

    identical: list[str] = []
    for view_name, en_map in en_by_view.items():
        de_map = de_by_view.get(view_name, {})
        for key, en_val in en_map.items():
            de_val = de_map.get(key)
            if de_val != en_val:
                continue
            if _is_ignorable_literal(en_val, EN_DE_IDENTICAL_ALLOWLIST):
                continue
            identical.append(f"[{view_name}] {key[0]} ({key[1]}): {en_val!r}")
    expect(
        not identical,
        "Untranslated EN==DE UI strings found in live diff audit:\n  " + "\n  ".join(identical[:40]),
    )


I18N_AUDIT = [test_i18n_pseudo_locale_wiring_audit, test_i18n_live_en_de_diff_audit]
