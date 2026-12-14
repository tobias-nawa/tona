# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for #1044: DocumentsVersions async guards on document switch and clear."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000


def _open_documents_tab(env, page) -> None:
    if env.phone:
        env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)


def _open_doc(env, page, title: str) -> None:
    if env.phone and page.locator("#doc-back").is_visible():
        page.click("#doc-back")
        page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.locator("#doc-rows .doc-row", has_text=title).first.click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    wait_until(lambda: title in page.inner_text("#doc-detail-title"), f"opened {title}")


def _install_fetch_gate(page, key: str, pattern: str, empty_body: bool = False) -> None:
    page.evaluate(
        """([key, pattern, emptyBody]) => {
          const orig = window.fetch.bind(window);
          const re = new RegExp(pattern);
          window[key] = { orig, held: false, done: false, release: null };
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            const method = (init?.method || (typeof input === "object" ? input?.method : "") || "GET").toUpperCase();
            const st = window[key];
            if (method === "POST" && !st.held && re.test(url)) {
              st.held = true;
              const resp = emptyBody
                ? new Response("{}", { status: 200, headers: { "Content-Type": "application/json" } })
                : await orig(input, init);
              await new Promise((resolve) => { st.release = resolve; });
              st.done = true;
              return resp;
            }
            return orig(input, init);
          };
        }""",
        [key, pattern, empty_body],
    )


def _release_fetch_gate(page, key: str) -> None:
    wait_until(lambda: page.evaluate(f"() => Boolean(window[{key!r}]?.release)"), f"{key} response ready")
    page.evaluate(
        """async (key) => {
          const st = window[key];
          if (st?.release) st.release();
          await new Promise((r) => setTimeout(r, 80));
          if (st?.orig) window.fetch = st.orig;
        }""",
        key,
    )
    wait_until(lambda: page.evaluate(f"() => Boolean(window[{key!r}]?.done)"), f"{key} finished")


def test_audit1044_version_upload_switch_doc_guards_drawer(env) -> None:
    """Switching documents during uploadFile does not open or clobber the new document's drawer."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))
    _open_documents_tab(env, page)
    _open_doc(env, page, "Helios-9 Compressor Manual")

    _install_fetch_gate(page, "__verUpload1044", r"/api/documents/[^/?]+/versions$")
    v3_text = (
        b"# Helios-9 Compressor Manual\n"
        b"Operating and maintenance handbook for the Helios-9 compressor.\n"
        b"Replace air filter every 550 operating hours.\n"
    )
    page.set_input_files(
        "#doc-version-file-input",
        {"name": "helios-9-manual-v3.txt", "mimeType": "text/plain", "buffer": v3_text},
    )
    wait_until(lambda: page.evaluate("() => Boolean(window.__verUpload1044?.held)"), "upload held")

    _open_doc(env, page, "Income Tax Assessment 2025")
    expect(page.locator("#doc-version-bar").is_hidden(), "Doc B version bar starts hidden")

    _release_fetch_gate(page, "__verUpload1044")
    page.wait_for_selector("#doc-toast:not([hidden])", timeout=WAIT)

    expect(len(errors) == 0, f"unexpected pageerrors: {errors!r}")
    expect("Income Tax Assessment 2025" in page.inner_text("#doc-detail-title"), "active doc stayed on Doc B")
    expect(page.locator("#doc-version-bar").is_hidden(), "Doc B version bar must stay closed")


def test_audit1044_version_split_switch_doc_does_not_hijack(env) -> None:
    """Switching documents during splitAutoAttached refreshes list without hijacking active doc."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))
    _open_documents_tab(env, page)
    _open_doc(env, page, "Helios-9 Compressor Manual")

    v3_text = (
        b"# Helios-9 Compressor Manual\n"
        b"Operating and maintenance handbook for the Helios-9 compressor.\n"
        b"Permitted ambient temperature: -15 C to +50 C. Replace air filter every 600 operating hours.\n"
    )
    page.set_input_files(
        "#doc-file-input",
        {"name": "helios-9-manual-v3.txt", "mimeType": "text/plain", "buffer": v3_text},
    )
    page.wait_for_selector("#doc-auto-ver-actions:not([hidden])", timeout=WAIT)

    _install_fetch_gate(page, "__verSplit1044", r"/api/documents/[^/?]+/versions/\d+/split$")
    page.click("#doc-ver-split")
    wait_until(lambda: page.evaluate("() => Boolean(window.__verSplit1044?.held)"), "split held")

    _open_doc(env, page, "Income Tax Assessment 2025")
    _release_fetch_gate(page, "__verSplit1044")
    page.wait_for_selector("#doc-toast:not([hidden])", timeout=WAIT)

    expect(len(errors) == 0, f"unexpected pageerrors: {errors!r}")
    expect("Income Tax Assessment 2025" in page.inner_text("#doc-detail-title"), "split must not hijack Doc B")


def test_audit1044_version_restore_after_clear_no_typeerror(env) -> None:
    """Deleting the active document during restoreSelected does not throw TypeError on null this.doc."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))
    _open_documents_tab(env, page)

    # Filter to only Helios-9 so deleting it clears this.doc to null on both desktop and phone.
    page.fill("#doc-filter-input", "Helios-9")
    wait_until(lambda: page.locator("#doc-rows .doc-row").count() == 1, "filtered to Helios-9 only")
    _open_doc(env, page, "Helios-9 Compressor Manual")

    page.click("#doc-version-btn")
    page.wait_for_selector("#doc-version-bar:not([hidden])", timeout=WAIT)
    page.locator('#doc-version-list .doc-ver-row[data-version-num="1"]').click()
    page.wait_for_selector("#doc-version-hist-bar:not([hidden])", timeout=WAIT)

    _install_fetch_gate(page, "__verRestore1044", r"/api/documents/[^/?]+/versions/1/restore$", empty_body=True)
    page.click("#doc-ver-restore")
    wait_until(lambda: page.evaluate("() => Boolean(window.__verRestore1044?.held)"), "restore held")

    page.click("#doc-more-btn")
    page.wait_for_selector("#doc-more-menu:not([hidden])", timeout=WAIT)
    page.click("#doc-act-delete")
    wait_until(lambda: page.locator("#doc-detail-body").is_hidden(), "detail cleared after deleting filtered doc")

    _release_fetch_gate(page, "__verRestore1044")
    wait_until(lambda: "v3" in page.inner_text("#doc-toast-msg"), "restore toast used captured prevCount")

    expect(len(errors) == 0, f"unexpected pageerrors after clear: {errors!r}")
    expect(page.locator("#doc-detail-body").is_hidden(), "detail stays cleared after stale restore finishes")


AUDIT_1044 = [
    test_audit1044_version_upload_switch_doc_guards_drawer,
    test_audit1044_version_split_switch_doc_does_not_hijack,
    test_audit1044_version_restore_after_clear_no_typeerror,
]
