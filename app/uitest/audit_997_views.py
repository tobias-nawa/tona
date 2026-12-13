# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for #997: WebUI scheduled/audio/canvas/model-card async races and German canvas/calc i18n."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000

_INSTALL_FETCH_GATE_JS = """
([pattern, methodFilter]) => {
  if (!window.__origFetch997) window.__origFetch997 = window.fetch.bind(window);
  window.__gate997 = { armed: true, held: false, done: false, release: null };
  window.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : (input?.url || "");
    const method = (init?.method || (typeof input === "object" ? input?.method : "") || "GET").toUpperCase();
    const g = window.__gate997;
    if (g.armed && url.includes(pattern) && (!methodFilter || method === methodFilter)) {
      g.armed = false;
      g.held = true;
      const resp = await window.__origFetch997(input, init);
      await new Promise((resolve) => { g.release = resolve; });
      g.done = true;
      return resp;
    }
    return window.__origFetch997(input, init);
  };
}
"""

_RELEASE_FETCH_GATE_JS = """
async () => {
  const g = window.__gate997;
  if (g && g.release) g.release();
  await new Promise((r) => setTimeout(r, 80));
  if (window.__origFetch997) window.fetch = window.__origFetch997;
}
"""


def _wait_gate_held(page) -> None:
    wait_until(lambda: page.evaluate("() => Boolean(window.__gate997?.held)"), "gated fetch started")


def _release_and_settle(page) -> None:
    wait_until(lambda: page.evaluate("() => Boolean(window.__gate997?.release)"), "gated fetch response ready")
    page.evaluate(_RELEASE_FETCH_GATE_JS)
    wait_until(lambda: page.evaluate("() => Boolean(window.__gate997?.done)"), "gated fetch finished")


def _switch_to_german(page, env) -> None:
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
    else:
        page.click("#new-chat")


def _open_canvas_add(page, env) -> None:
    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=WAIT)
        page.click("#cv-add-sheet")
    else:
        page.click("#chat-more-btn")
        page.click("#cv-add")
    page.wait_for_selector("#wgt-dialog[open]", timeout=WAIT)


def test_audit997_scheduled_parse_stale_response_race(env) -> None:
    """Clearing #sched-add-when during /api/scheduled/parse never re-enables submit or shows a stale preview."""
    page = env.open()
    if env.phone:
        env.to_list(page)
        page.click("#scheduled-open-phone")
    else:
        page.click("#scheduled-open")
    page.wait_for_selector("#scheduled-main", state="visible", timeout=WAIT)
    page.wait_for_selector("#sched-list li", timeout=WAIT)

    page.click("#btn-sched-new")
    page.wait_for_selector("#sched-drawer:not([hidden])", timeout=WAIT)
    page.fill("#sched-add-title", "Quarterly tax")

    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/scheduled/parse", "POST"])
    page.fill("#sched-add-when", "every first Monday 9:00")
    _wait_gate_held(page)

    page.fill("#sched-add-when", "")
    wait_until(lambda: page.locator("#sched-add-submit").is_disabled(), "submit disabled when cleared")

    _release_and_settle(page)
    expect(page.locator("#sched-add-preview").is_hidden(), "stale parse must not restore hidden preview")
    expect(page.locator("#sched-add-submit").is_disabled(), "stale parse must not re-enable submit")


def test_audit997_audio_transcript_close_race(env) -> None:
    """Closing #audio-card while /api/audio/transcribe is in flight never populates the closed card."""
    page = env.open()
    wav_bytes = (
        b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
        b"\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
    )
    page.set_input_files(
        "#attach-input",
        [{"name": "standup-997.wav", "mimeType": "audio/wav", "buffer": wav_bytes}],
    )
    page.wait_for_selector("#audio-card:not([hidden])", timeout=WAIT)
    expect("standup-997.wav" in page.inner_text("#audio-name"), "audio card opened")

    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/audio/transcriptions", "POST"])
    page.click("#audio-transcribe")
    _wait_gate_held(page)

    page.click("#audio-close")
    wait_until(lambda: page.locator("#audio-card").is_hidden(), "audio card closed")

    _release_and_settle(page)
    expect(page.locator("#audio-card").is_hidden(), "stale transcribe must not reopen closed audio card")
    expect(page.locator("#audio-result").is_hidden(), "stale transcribe must not show result on closed card")


def test_audit997_canvas_editor_type_switch_race(env) -> None:
    """Switching #wgt-type from image to chart while /api/sources is in flight keeps chart spreadsheet options."""
    page = env.open()
    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)

    _open_canvas_add(page, env)
    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/sources", "GET"])
    page.select_option("#wgt-type", "image")
    _wait_gate_held(page)

    page.select_option("#wgt-type", "chart")
    wait_until(
        lambda: (
            page.locator("#wgt-source option").count() >= 1
            and page.locator("#wgt-source option").first.inner_text() == "Choose a spreadsheet"
        ),
        "chart source options loaded",
    )

    _release_and_settle(page)
    first_opt = page.locator("#wgt-source option").first.inner_text()
    expect(first_opt == "Choose a spreadsheet", f"stale image source list overwrote chart selector: {first_opt!r}")


def test_audit997_model_card_dismiss_race(env) -> None:
    """Dismissing a model card while preview or job polling is in flight keeps it dismissed."""
    env.fx.models("missing")
    env.fx.engine("down")
    page = env.open()

    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/models/install", "POST"])
    page.fill("#input", "Write a Rust parser")
    page.click("#send")
    page.wait_for_selector(".model-card", timeout=WAIT)
    _wait_gate_held(page)

    page.click(".model-card .ghost")
    wait_until(lambda: "Not now" in page.inner_text(".model-card .mc-status"), "model card dismissed")

    _release_and_settle(page)
    expect(page.locator(".model-card .mc-btns").is_hidden(), "stale preview must not re-show dismissed buttons")
    expect(
        "Not now" in page.inner_text(".model-card .mc-status"),
        f"stale preview overwrote dismissed status: {page.inner_text('.model-card .mc-status')!r}",
    )


def test_audit997_german_canvas_types_hints_and_calc_errors(env) -> None:
    """Canvas widget types, format hints, codec validation errors, and calculator errors render in German."""
    page = env.open()
    _switch_to_german(page, env)

    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)

    _open_canvas_add(page, env)
    option_labels = page.locator("#wgt-type option").all_text_contents()
    for expected_label in ("Tabelle", "Diagramm", "Bild", "Transkript", "Kernpunkte", "Rechner", "Uhr"):
        expect(expected_label in option_labels, f"German widget type {expected_label!r} missing from {option_labels!r}")

    page.select_option("#wgt-type", "table")
    table_hint = page.inner_text("#wgt-hint")
    expect("Spaltennamen" in table_hint, f"table hint not German: {table_hint!r}")
    page.fill("#wgt-title", "Ausgaben")
    page.fill("#wgt-body", "")
    page.click('#wgt-form button[type="submit"]')
    wait_until(lambda: not page.locator("#wgt-error").is_hidden(), "table error shown")
    table_err = page.inner_text("#wgt-error")
    expect("Schreibe die Spaltennamen" in table_err, f"table validation error not German: {table_err!r}")
    page.click("#wgt-cancel")
    wait_until(lambda: not page.locator("#wgt-dialog").is_visible(), "widget dialog closed")

    if env.phone:
        page.click("#cv-add-calc-sheet")
        root = "#canvas-sheet"
    else:
        page.click("#chat-more-btn")
        page.click("#cv-add-calc")
        root = ".canvas"
    page.wait_for_selector(f"{root} .calc-input", timeout=WAIT)
    page.fill(f"{root} .calc-input", "1 / 0")
    wait_until(lambda: "Division durch null" in page.inner_text(f"{root} .calc-hint"), "calc div-by-zero is German")
    page.fill(f"{root} .calc-input", "sqrt(-1)")
    wait_until(
        lambda: "nicht-negative Zahl" in page.inner_text(f"{root} .calc-hint"),
        "calc sqrt-negative error is German",
    )


AUDIT_997 = [
    test_audit997_scheduled_parse_stale_response_race,
    test_audit997_audio_transcript_close_race,
    test_audit997_canvas_editor_type_switch_race,
    test_audit997_model_card_dismiss_race,
    test_audit997_german_canvas_types_hints_and_calc_errors,
]
