# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright regression tests for #1209: document viewer reload, phone timestamp jump, backup toggle, search page."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000

SEARCH_MOCK_JS = """(docId) => {
  const orig = window.fetch.bind(window);
  window.__origFetch1209Search = orig;
  window.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : (input?.url || "");
    if (url.startsWith("/api/search?")) {
      return new Response(JSON.stringify({
        hits: [{
          kind: "document", src: docId, title: "Electricity Invoice March 2025",
          loc: "Page 2", snippet: "Meter reading breakdown on page 2", page: 2,
        }],
      }), { status: 200, headers: { "Content-Type": "application/json" } });
    }
    return orig(input, init);
  };
}"""

JUMP_MOCK_JS = """() => {
  const orig = window.fetch.bind(window);
  window.__origFetch1209Jump = orig;
  window.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : (input?.url || "");
    const method = (init?.method || "GET").toUpperCase();
    if (method === "GET" && /^\\/api\\/chats\\/[^/]+$/.test(url)) {
      const res = await orig(input, init);
      const data = await res.json();
      data.messages = [
        { role: "user", content: "Jump to the key moment." },
        { role: "assistant", content: "See [00:42] for the budget breakdown." },
      ];
      return new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } });
    }
    if (method === "GET" && /^\\/api\\/chats\\/[^/]+\\/canvas$/.test(url)) {
      return new Response(JSON.stringify({
        widgets: [
          { id: "w-a1209", type: "audio", title: "Call audio", rev: 1, content: { source: "rec-1", caption: "" } },
          {
            id: "w-t1209", type: "transcript", title: "Transcript", rev: 1,
            content: {
              source: "rec-1",
              lines: [{ t: 10, who: "A", text: "Intro" }, { t: 42, who: "B", text: "Budget breakdown" }],
            },
          },
        ],
        deleted: [],
      }), { status: 200, headers: { "Content-Type": "application/json" } });
    }
    return orig(input, init);
  };
}"""

BACKUP_MOCK_JS = """() => {
  const orig = window.fetch.bind(window);
  window.__origFetch1209Backup = orig;
  window.__savedBackup1209 = [];
  let cfg = {
    target_type: "local", enabled: true, schedule: "daily", hour: 2, target_dir: "/backups",
    keep_count: 7, encrypt_enabled: false, has_passphrase: false,
    backups: [{ filename: "local-1209.zip", modified_at: "2026-06-01T02:00:00Z", size: 1024, encrypted: false }],
  };
  window.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : (input?.url || "");
    const method = (init?.method || "GET").toUpperCase();
    if (url === "/api/backup/config" && method === "GET") {
      return new Response(JSON.stringify(cfg), { status: 200, headers: { "Content-Type": "application/json" } });
    }
    if (url === "/api/backup/config" && method === "PATCH") {
      const body = JSON.parse(init?.body || "{}");
      window.__savedBackup1209.push(body);
      cfg = { ...cfg, ...body, backups: body.target_type === "local" ? cfg.backups : [] };
      return new Response(JSON.stringify(cfg), { status: 200, headers: { "Content-Type": "application/json" } });
    }
    if (url === "/api/backup/archives") {
      return new Response(JSON.stringify({ error: "remote", message: "S3 offline" }), {
        status: 502, headers: { "Content-Type": "application/json" },
      });
    }
    return orig(input, init);
  };
}"""


def _open_tab(page, env, tab_id: str) -> None:
    env.to_list(page)
    page.click(tab_id)


def _open_settings_backup(page, env) -> None:
    if env.phone:
        env.to_list(page)
        if page.locator("#tab-chats").is_visible():
            page.click("#tab-chats")
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)
    if not env.phone:
        page.click('.settings-cat[data-settings-cat="backup"]')
    page.locator("#set-sec-backup").scroll_into_view_if_needed()


def _wait_img_loaded(page, elem_id: str, what: str) -> None:
    wait_until(
        lambda: page.evaluate(
            "(id) => { const i = document.getElementById(id); return Boolean(i && i.complete && i.naturalWidth > 0); }",
            elem_id,
        ),
        what,
    )


def _verify_search_page_jump(page, env) -> None:
    doc_id = page.evaluate(
        """async () => {
          const r = await fetch("/api/documents?view=all", { headers: { "X-Tona-App": "1" } });
          const data = await r.json();
          const hit = (data.documents || []).find((d) => (d.title || "").includes("Electricity Invoice March 2025"));
          return hit ? hit.id : "";
        }"""
    )
    expect(bool(doc_id), "found seeded Electricity Invoice March 2025 document id")
    if env.phone:
        if page.locator("#doc-back").is_visible():
            page.click("#doc-back")
        _open_tab(page, env, "#tab-chats")
    else:
        page.click("#new-chat")
    page.evaluate(SEARCH_MOCK_JS, doc_id)
    if env.phone:
        env.to_list(page)
        page.click("#search-open-phone")
    else:
        page.keyboard.press("Control+k")
    page.wait_for_selector("#view-search", state="visible", timeout=WAIT)
    page.fill("#search-input", "meter")
    page.wait_for_selector("#search-results .hit", timeout=WAIT)
    page.click("#search-results .hit >> nth=0")
    page.evaluate("() => { window.fetch = window.__origFetch1209Search; }")
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    page.wait_for_selector('#doc-pages .doc-page.is-cited[data-page="2"]', timeout=WAIT)
    page.click("#doc-open-viewer")
    page.wait_for_selector("#doc-viewer-modal:not([hidden])", timeout=WAIT)
    wait_until(lambda: "Page 2 of 2" in page.inner_text("#doc-vw-page-label"), "viewer opens on Search hit page 2")


def test_audit1209_viewer_reload_and_search_page_routing(env) -> None:
    """Reopening the PDF viewer clears stuck loading, and Search document hits jump to their matched page."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    _open_tab(page, env, "#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.locator("#doc-rows .doc-row", has_text="Electricity Invoice March 2025").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    _wait_img_loaded(page, "doc-preview-img", "initial PDF preview loaded")

    page.click("#doc-preview-card")
    page.wait_for_selector("#doc-viewer-modal:not([hidden])", timeout=WAIT)
    _wait_img_loaded(page, "doc-vw-img", "first viewer open loaded page 1")
    wait_until(lambda: page.locator("#doc-vw-loading").is_hidden(), "loading hidden on first viewer open")

    page.click("#doc-vw-close")
    wait_until(lambda: page.locator("#doc-viewer-modal").is_hidden(), "viewer closed")
    expect(
        page.evaluate('() => document.getElementById("doc-vw-img").getAttribute("src")') is None,
        "closing viewer removes src attribute on #doc-vw-img",
    )

    page.click("#doc-preview-card")
    page.wait_for_selector("#doc-viewer-modal:not([hidden])", timeout=WAIT)
    _wait_img_loaded(page, "doc-vw-img", "second viewer open reloaded page 1")
    wait_until(lambda: page.locator("#doc-vw-loading").is_hidden(), "loading hidden on viewer reopen")
    page.click("#doc-vw-close")
    wait_until(lambda: page.locator("#doc-viewer-modal").is_hidden(), "viewer closed after reopen check")

    _verify_search_page_jump(page, env)
    expect(not errors, f"unexpected pageerrors: {errors}")


def _verify_backup_toggle_and_stale_rows(page, env) -> None:
    page.evaluate(BACKUP_MOCK_JS)
    _open_settings_backup(page, env)
    wait_until(lambda: page.locator("#backup-list .backup-item").count() == 1, "local backup row shown")
    expect(page.get_attribute("#backup-sched-encrypt", "aria-checked") == "false", "local encrypt initially off")

    page.click('#backup-target-seg [data-backup-target="s3"]')
    expect(page.locator("#backup-sched-encrypt-row").is_hidden(), "remote target hides local encrypt switch")
    page.click('#backup-target-seg [data-backup-target="local"]')
    expect(
        page.get_attribute("#backup-sched-encrypt", "aria-checked") == "false",
        "returning to Local restores encrypt_enabled=false",
    )
    expect(page.locator("#backup-sched-pass-row").is_hidden(), "returning to Local re-hides passphrase row")

    page.click('#backup-target-seg [data-backup-target="s3"]')
    page.fill("#backup-s3-bucket", "test-bucket")
    page.click("#backup-save-btn")
    wait_until(lambda: len(page.evaluate("() => window.__savedBackup1209")) == 1, "remote config saved")
    wait_until(
        lambda: page.locator("#backup-list .backup-item").count() == 0 and page.locator("#backup-list").is_hidden(),
        "failed remote archive listing clears stale local rows",
    )
    page.evaluate("() => { window.fetch = window.__origFetch1209Backup; }")


def test_audit1209_phone_timestamp_jump_and_backup_toggle(env) -> None:
    """Chat timestamp jump opens Canvas sheet on phone (desktop pane on desktop), and Backup preserves local toggle."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    page.evaluate(JUMP_MOCK_JS)
    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages button.t", timeout=WAIT)
    page.click("#messages button.t >> nth=0")

    if env.phone:
        page.wait_for_selector("#canvas-sheet[open]", timeout=WAIT)
        wait_until(
            lambda: page.locator('#canvas-sheet .ln.hit[data-t="42"]').count() == 1,
            "phone timestamp jump opens #canvas-sheet and highlights 42s row",
        )
        expect(page.locator("#cv-widgets audio").count() == 0, "hidden desktop canvas holds no audio while sheet open")
        page.evaluate('() => document.getElementById("canvas-sheet").close()')
    else:
        wait_until(lambda: page.get_attribute("#app", "data-canvas") == "open", "desktop jump opens canvas pane")
        wait_until(
            lambda: page.locator('#canvas-pane .ln.hit[data-t="42"]').count() == 1,
            "desktop timestamp jump highlights 42s row in #canvas-pane",
        )
    page.evaluate("() => { window.fetch = window.__origFetch1209Jump; }")

    _verify_backup_toggle_and_stale_rows(page, env)
    expect(not errors, f"unexpected pageerrors: {errors}")


AUDIT_1209 = [
    test_audit1209_viewer_reload_and_search_page_routing,
    test_audit1209_phone_timestamp_jump_and_backup_toggle,
]
