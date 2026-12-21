# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for XLIFF 2.0 EN/DE localization, first-run onboarding language picker,
Settings -> Appearance -> Language live switch, persistence, and WCAG 2.2 AA contrast in Light and Dark (#662)."""

from __future__ import annotations

import os
import re
from pathlib import Path

from contrast import assert_wcag_contrast
from harness import Fixture, expect, fixture_binary, settle, wait_until

WAIT = 15000
RAW_KEY_RE = re.compile(
    r"\b(?:nav|common|signin|update|onboarding|chat|canvas|todos|notes|docs|sources|scheduled|knowledge|search|settings|backup|scope|engine|time|error)\.[a-z0-9_]+\b"
)


def _no_hscroll(page, label: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{label}: horizontal overflow {wide}px")


def _no_raw_keys(page, label: str) -> None:
    text = page.evaluate("document.body.innerText")
    bad = RAW_KEY_RE.findall(text)
    expect(not bad, f"{label}: raw i18n keys visible: {bad[:5]}")


def _maybe_shot(page, name: str) -> None:
    out_dir = os.environ.get("TONA_I18N_SHOTS_DIR", "").strip()
    if not out_dir:
        return
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    page.evaluate("document.fonts.ready.then(() => true)")
    page.screenshot(path=str(dest / f"{name}.png"), animations="disabled", caret="hide", timeout=WAIT)


def _check_view(page, label: str, shot_name: str = "") -> None:
    _no_hscroll(page, label)
    _no_raw_keys(page, label)
    rep = assert_wcag_contrast(page, label)
    expect(rep["minRatio"] >= 4.5, f"{label}: min contrast {rep['minRatio']} < 4.5")
    if shot_name:
        _maybe_shot(page, shot_name)


def _open_settings(page, env) -> None:
    if env.phone:
        env.to_list(page)
        if page.locator("#tab-chats").is_visible():
            page.click("#tab-chats")
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)


def _assert_german_settings(page) -> None:
    expect(page.get_attribute("html", "lang") == "de", "html lang switches to de")
    text = page.inner_text("#view-settings")
    for expected in (
        "Einstellungen",
        "Erscheinungsbild",
        "Sprache",
        "System",
        "Hell",
        "Dunkel",
        "Alle Ger\u00e4te abmelden",
    ):
        expect(expected in text, f"German Settings missing {expected!r}")


def _audit_german_todos(page, env, mode: str) -> None:
    tag = env.tag
    env.to_list(page)
    page.click("#tab-todos")
    page.wait_for_selector("#view-todos", state="visible", timeout=WAIT)
    wait_until(lambda: page.inner_text("#todo-list-title") == "Heute", "Todos heading localized to Heute")
    if not env.phone:
        nav_text = page.inner_text("#panel-todos")
        for expected in ("Heute", "Demn\u00e4chst", "Alle offenen", "Erledigt", "Meinen Tag planen"):
            expect(expected in nav_text, f"German Todos sidebar missing {expected!r}")
    _check_view(page, f"i18n-de-todos-{mode}-{tag}", f"de-todos-{mode}-{tag}")


def _audit_german_doc_viewer_and_versions(page, env, mode: str) -> None:
    tag = env.tag
    env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    expect("Neu ordnen" in page.inner_text("#view-documents"), "Documents shows Neu ordnen")
    _check_view(page, f"i18n-de-docs-{mode}-{tag}", f"de-docs-{mode}-{tag}")

    page.locator("#doc-rows .doc-row", has_text="Helios-9 Compressor Manual").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    page.click("#doc-version-btn")
    page.wait_for_selector("#doc-version-bar:not([hidden])", timeout=WAIT)
    ver_text = page.inner_text("#doc-version-bar")
    expect("Versionsverlauf" in ver_text, f"German version bar missing Versionsverlauf: {ver_text!r}")
    expect("Datei ersetzen" in ver_text, f"German version bar missing Datei ersetzen: {ver_text!r}")
    page.locator('#doc-version-list .doc-ver-row[data-version-num="1"]').click()
    page.wait_for_selector("#doc-version-hist-bar:not([hidden])", timeout=WAIT)
    hist_text = page.inner_text("#doc-version-hist-bar")
    expect("Diese Version wiederherstellen" in hist_text, f"German version bar missing restore CTA: {hist_text!r}")
    _check_view(page, f"i18n-de-doc-versions-{mode}-{tag}", f"de-doc-versions-{mode}-{tag}")
    page.click("#doc-ver-latest")
    page.click("#doc-version-btn")
    if env.phone and page.locator("#doc-back").is_visible():
        page.click("#doc-back")

    page.locator("#doc-rows .doc-row", has_text="Electricity Invoice March 2025").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    wait_until(lambda: "Seite 1 von 2" in page.inner_text("#doc-preview-meta"), "PDF preview meta localized")
    page.click("#doc-open-viewer")
    page.wait_for_selector("#doc-viewer-modal:not([hidden])", timeout=WAIT)
    wait_until(lambda: page.inner_text("#doc-vw-page-label") == "Seite 1 von 2", "PDF viewer page label localized")
    wait_until(lambda: page.locator("#doc-vw-loading").is_hidden(), "PDF viewer page image finished loading")
    expect("Herunterladen" in page.inner_text("#doc-vw-download"), "PDF viewer download localized")
    _check_view(page, f"i18n-de-doc-viewer-{mode}-{tag}", f"de-doc-viewer-{mode}-{tag}")
    page.click("#doc-vw-close")
    wait_until(lambda: not page.locator("#doc-viewer-modal").is_visible(), "German PDF viewer closes cleanly")
    if env.phone and page.locator("#doc-back").is_visible():
        page.click("#doc-back")


def _audit_german_views(page, env, mode: str) -> None:
    tag = env.tag
    _open_settings(page, env)
    _assert_german_settings(page)
    _check_view(page, f"i18n-de-settings-{mode}-{tag}", f"de-settings-{mode}-{tag}")

    if env.phone:
        page.click("#settings-close")
        page.click("#new-chat")
    else:
        page.click("#new-chat")
    page.wait_for_selector("#chat-title", state="visible", timeout=WAIT)
    expect(page.inner_text("#chat-title") == "Neuer Chat", "Chat title localized to Neuer Chat")
    _check_view(page, f"i18n-de-chat-{mode}-{tag}", f"de-chat-{mode}-{tag}")

    _audit_german_todos(page, env, mode)
    _audit_german_doc_viewer_and_versions(page, env, mode)

    env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    page.click("#note-tree >> text=Reading list")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    _check_view(page, f"i18n-de-notes-{mode}-{tag}", f"de-notes-{mode}-{tag}")
    if env.phone:
        page.click("#note-back")


def test_i18n_settings_language_switch(env) -> None:
    """Seeded workspace skips onboarding; Settings Language switches EN<->DE live, persists, and passes WCAG AA."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda e: errors.append(str(e)))
    expect(page.locator("#onboarding").is_hidden(), "existing workspace skips first-run onboarding")

    _open_settings(page, env)
    expect(page.input_value("#lang-select") == "en", "English selected by default")
    page.select_option("#lang-select", "de")
    wait_until(lambda: page.get_attribute("html", "lang") == "de", "switching Settings language updates html[lang]")
    settle()

    _audit_german_views(page, env, "light")
    page.emulate_media(color_scheme="dark")
    settle()
    _audit_german_views(page, env, "dark")
    page.emulate_media(color_scheme="light")

    # Reload and verify German persists from settings.json.
    page.reload(wait_until="networkidle")
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
    wait_until(lambda: page.get_attribute("html", "lang") == "de", "German persists across reload")
    expect(page.locator("#onboarding").is_hidden(), "onboarding stays hidden after reload")

    # Switch back to English live.
    _open_settings(page, env)
    page.select_option("#lang-select", "en")
    wait_until(lambda: page.get_attribute("html", "lang") == "en", "switching back to English applies live")
    expect("Settings" in page.inner_text("#view-settings"), "English labels restored live")
    expect(not errors, f"unexpected console/page errors: {errors}")


def test_i18n_first_run_onboarding(env) -> None:
    """Genuine fresh workspace shows calm onboarding overlay with live EN->DE switching, theme toggle, and WCAG AA."""
    fresh_fx = Fixture(fixture_binary(), extra_args=["-fresh"])
    browser = env.ctx.browser
    size = {"width": 400, "height": 800} if env.phone else {"width": 1280, "height": 800}
    ctx = browser.new_context(viewport=size, color_scheme="light", reduced_motion="reduce", locale="en-US")
    errors: list[str] = []
    try:
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(fresh_fx.link)
        page.wait_for_selector("#onboarding:not([hidden])", timeout=WAIT)
        expect("Welcome to tona" in page.inner_text("#onboarding"), "English onboarding headline shown")
        expect(page.inner_text("#onboard-continue") == "Continue", "English primary CTA shown")
        expect(page.locator("#onboarding .onboard-logo .tuna-fish").count() == 1, "Tuna brand mark rendered")

        _check_view(page, f"onboarding-en-light-{env.tag}", f"onboarding-en-light-{env.tag}")

        # Live EN -> DE switch on onboarding without page reload.
        page.select_option("#onboard-lang", "de")
        wait_until(lambda: page.get_attribute("html", "lang") == "de", "onboarding language picker switches live to de")
        settle()
        card_text = page.inner_text("#onboarding")
        for expected in ("Willkommen bei tona", "Sprache", "Erscheinungsbild", "Hell", "Dunkel", "Weiter"):
            expect(expected in card_text, f"German onboarding missing {expected!r}")
        _check_view(page, f"onboarding-de-light-{env.tag}", f"onboarding-de-light-{env.tag}")

        # Switch theme live to Dark inside onboarding and audit WCAG 2.2 AA contrast.
        page.click('#onboard-theme-seg [data-theme-opt="dark"]')
        wait_until(lambda: page.get_attribute("html", "data-theme") == "dark", "onboarding Dark toggle applies live")
        settle()
        _check_view(page, f"onboarding-de-dark-{env.tag}", f"onboarding-de-dark-{env.tag}")

        # Complete onboarding via Weiter CTA and verify persistence across reload.
        page.click("#onboard-continue")
        wait_until(lambda: page.locator("#onboarding").is_hidden(), "onboarding dismisses on Continue/Weiter")
        expect(page.inner_text("#chat-title") == "Neuer Chat", "workspace opens in selected German locale")
        _no_raw_keys(page, f"post-onboarding-de-{env.tag}")

        page.reload(wait_until="networkidle")
        page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
        wait_until(lambda: page.get_attribute("html", "lang") == "de", "locale persists after onboarding")
        expect(page.locator("#onboarding").is_hidden(), "onboarding never reappears once completed")
        expect(not errors, f"unexpected console/page errors: {errors}")
    finally:
        ctx.close()
        fresh_fx.close()


def test_i18n_onboarding_english_choice_survives_german_browser(env) -> None:
    """A German browser that picks English in onboarding keeps English after Continue and after a reload."""
    fresh_fx = Fixture(fixture_binary(), extra_args=["-fresh"])
    size = {"width": 400, "height": 800} if env.phone else {"width": 1280, "height": 800}
    ctx = env.ctx.browser.new_context(viewport=size, locale="de-DE", reduced_motion="reduce")
    try:
        page = ctx.new_page()
        page.goto(fresh_fx.link)
        page.wait_for_selector("#onboarding:not([hidden])", timeout=WAIT)
        expect(page.inner_text("#onboard-continue") == "Weiter", "German browser starts onboarding in German")
        page.select_option("#onboard-lang", "en")
        wait_until(lambda: page.inner_text("#onboard-continue") == "Continue", "picker switches to English")
        page.click("#onboard-continue")
        wait_until(lambda: page.locator("#onboarding").is_hidden(), "onboarding dismisses")
        expect(page.inner_text("#chat-title") == "New chat", "workspace opens in English")
        page.reload(wait_until="networkidle")
        page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
        wait_until(lambda: page.get_attribute("html", "lang") == "en", "English persists after reload")
        expect(page.inner_text("#chat-title") == "New chat", "chat title stays English after reload")
    finally:
        ctx.close()
        fresh_fx.close()


def _switch_locale_from_tab(page, env, locale: str, return_tab: str, phone_btn: str) -> None:
    if env.phone:
        page.click(phone_btn)
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)
    page.select_option("#lang-select", locale)
    wait_until(lambda: page.get_attribute("html", "lang") == locale, f"live switch to {locale}")
    settle()
    if env.phone:
        page.click("#settings-close")
    elif return_tab:
        page.click(return_tab)


def _verify_live_note_locale_switch(page, env) -> None:
    env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    page.click("#note-tree >> text=Reading list")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    expect(page.inner_text("#note-title") == "Reading list", "open note shows real title in EN")
    expect(
        "No page links here yet." in page.inner_text("#note-backlinks"),
        f"expected EN empty backlinks text, got {page.inner_text('#note-backlinks')!r}",
    )
    draft_text = ""
    if env.phone:
        page.click("#note-back")
    else:
        page.click("#note-edit")
        page.wait_for_selector("#note-editor:not([hidden])", timeout=WAIT)
        draft_text = page.input_value("#note-editor") + "\nUnsaved draft line"
        page.fill("#note-editor", draft_text)

    _switch_locale_from_tab(page, env, "de", "#tab-notes", "#settings-open-notes")
    expect(page.locator("#note-title").text_content() == "Reading list", "open note keeps real title after live EN->DE")
    expect(page.locator("#note-title").text_content() != "Seite", "open note title not overwritten by placeholder")
    backlinks = page.locator("#note-backlinks").text_content() or ""
    expect("Noch keine Verlinkung auf diese Seite." in backlinks, f"expected DE backlinks text, got {backlinks!r}")
    if not env.phone:
        expect(page.input_value("#note-editor") == draft_text, "unsaved note editor text preserved on locale switch")
        page.click("#note-done")
        page.wait_for_selector("#note-dirty-dialog[open]", timeout=WAIT)
        page.click("#note-dirty-discard")


def _verify_live_source_locale_switch(page, env) -> None:
    env.to_list(page)
    page.click("#tab-sources")
    page.wait_for_selector("#src-list .src", timeout=WAIT)
    page.click("#src-list .src >> text=borrowing-notes.md")
    page.wait_for_selector("#src-body:not([hidden])", timeout=WAIT)
    expect(page.inner_text("#src-title") == "borrowing-notes.md", "open source shows real title in DE")
    expect(
        "Quellen /" in page.inner_text("#src-path"), f"source path localized in DE: {page.inner_text('#src-path')!r}"
    )
    if env.phone:
        page.click("#src-back")
    _switch_locale_from_tab(page, env, "en", "#tab-sources", "#settings-open-sources")
    expect(
        page.locator("#src-title").text_content() == "borrowing-notes.md",
        "open source keeps real title after live DE->EN switch",
    )
    src_path = page.locator("#src-path").text_content() or ""
    expect("Sources /" in src_path, f"source path localized in EN: {src_path!r}")


def _verify_live_chat_locale_switch(page, env) -> None:
    env.to_list(page)
    if page.locator("#tab-chats").is_visible():
        page.click("#tab-chats")
    page.wait_for_selector("#chat-list .item >> text=Rust lifetimes", timeout=WAIT)
    page.click("#chat-list .item >> text=Rust lifetimes")
    wait_until(
        lambda: (page.locator("#chat-title").text_content() or "").strip() == "Rust lifetimes",
        "active chat title shown",
    )
    if env.phone:
        env.to_list(page)
    _switch_locale_from_tab(page, env, "de", "", "#settings-open-phone")
    got_title = (page.locator("#chat-title").text_content() or "").strip()
    expect(
        got_title == "Rust lifetimes",
        f"active #chat-title preserved after EN->DE switch: got {got_title!r}, want 'Rust lifetimes'",
    )
    expect(got_title != "Neuer Chat", "active #chat-title must not be overwritten to Neuer Chat")
    if env.phone:
        env.to_list(page)
        _switch_locale_from_tab(page, env, "en", "", "#settings-open-phone")
    else:
        page.select_option("#lang-select", "en")
        wait_until(lambda: page.get_attribute("html", "lang") == "en", "live switch back to en")
        settle()


def _verify_live_documents_locale_switch(page, env) -> None:
    env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    expect(page.inner_text("#doc-list-title") == "All documents", "Documents heading shown in EN")
    expect("documents" in page.inner_text("#doc-list-sub"), "Documents subtitle shown in EN")
    _switch_locale_from_tab(page, env, "de", "#tab-documents", "#settings-open-documents")
    got_title = (page.locator("#doc-list-title").text_content() or "").strip()
    expect(got_title == "Alle Dokumente", f"Documents heading updated live to DE: got {got_title!r}")
    got_sub = (page.locator("#doc-list-sub").text_content() or "").strip()
    expect("Dokumente" in got_sub, f"Documents subtitle updated live to DE: got {got_sub!r}")


def test_i18n_live_switch_preserves_open_note_and_source(env) -> None:
    """Live locale switch keeps open chat, note, and source titles, updates Documents, and keeps edits."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda e: errors.append(str(e)))
    _verify_live_chat_locale_switch(page, env)
    _verify_live_note_locale_switch(page, env)
    _verify_live_source_locale_switch(page, env)
    _verify_live_documents_locale_switch(page, env)
    expect(not errors, f"unexpected console/page errors: {errors}")


def test_i18n_code_block_copy_follows_locale(env) -> None:
    """A code block already on screen relabels its Copy button when the language changes, in both directions."""
    page = env.open()
    page.fill("#input", "Show a short Python snippet to fetch a 5-day forecast from Open-Meteo.")
    page.click("#send")
    page.wait_for_selector("#messages .code-block .code-copy", timeout=WAIT)
    wait_until(lambda: page.locator("li.msg.assistant[aria-busy='true']").count() == 0, "snippet finished")

    def label() -> str:
        return (page.locator("#messages .code-copy").first.text_content() or "").strip()

    expect(label() == "Copy", f"English session shows Copy, got {label()!r}")
    if env.phone:
        env.to_list(page)
    _switch_locale_from_tab(page, env, "de", "", "#settings-open-phone")
    wait_until(lambda: label() == "Kopieren", "German session relabels the code Copy button")
    if env.phone:
        env.to_list(page)
        _switch_locale_from_tab(page, env, "en", "", "#settings-open-phone")
    else:
        page.select_option("#lang-select", "en")
    wait_until(lambda: label() == "Copy", "English session relabels the code Copy button back")


I18N = [
    test_i18n_settings_language_switch,
    test_i18n_first_run_onboarding,
    test_i18n_code_block_copy_follows_locale,
    test_i18n_onboarding_english_choice_survives_german_browser,
    test_i18n_live_switch_preserves_open_note_and_source,
]
