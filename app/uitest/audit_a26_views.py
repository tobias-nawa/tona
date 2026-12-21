# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright regression tests for Attempt 26 WebUI P2 fixes."""

from __future__ import annotations

from contrast import assert_wcag_contrast
from harness import expect, settle, wait_until

WAIT = 15000
PHONE_REORG_SIZES = [(360, 667), (375, 667)]

NOTES_APPROVAL_MOCK_JS = """() => {
  const orig = window.fetch.bind(window);
  window.__origFetchA26Notes = orig;
  window.__answerCallsA26 = [];
  window.__releaseA26 = null;
  let chatSeq = 0;
  let answerSeq = 0;
  const ctrls = {};
  const enc = new TextEncoder();
  const push = (ctrl, ev, data) => ctrl.enqueue(enc.encode(`event: ${ev}\\ndata: ${JSON.stringify(data)}\\n\\n`));

  window.fetch = async (input, init = {}) => {
    const url = typeof input === "string" ? input : (input?.url || "");
    const method = (init?.method || "GET").toUpperCase();
    if (method === "POST" && url === "/api/notes/chat") {
      chatSeq += 1;
      const mySeq = chatSeq;
      const stream = new ReadableStream({
        start(ctrl) {
          ctrls[mySeq] = ctrl;
          const id = mySeq === 1 ? "confirm-a26-retry" : "confirm-a26-404";
          push(ctrl, "confirm", { id, text: mySeq === 1 ? "Delete 3 pages?" : "Delete archived page?" });
        },
      });
      return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
    if (method === "POST" && url === "/api/notes/chat/answer") {
      answerSeq += 1;
      const body = JSON.parse(init.body || "{}");
      window.__answerCallsA26.push(body);
      if (answerSeq === 1) {
        await new Promise((resolve) => { window.__releaseA26 = resolve; });
        return new Response(
          JSON.stringify({ error: "server_error", message: "Simulated approval save error" }),
          { status: 500, headers: { "Content-Type": "application/json" } },
        );
      }
      if (body.id === "confirm-a26-404") {
        if (ctrls[2]) ctrls[2].close();
        return new Response(
          JSON.stringify({ error: "not_found", message: "Approval request expired" }),
          { status: 404, headers: { "Content-Type": "application/json" } },
        );
      }
      if (ctrls[1]) {
        push(ctrls[1], "delta", { text: "Deleted the requested pages." });
        push(ctrls[1], "done", { changes: 0 });
        ctrls[1].close();
      }
      return new Response(
        JSON.stringify({ ok: true }), { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    return orig(input, init);
  };
}"""

DOC_CHAT_RECOVERY_MOCK_JS = """() => {
  const orig = window.fetch.bind(window);
  window.__origFetchA26Docs = orig;
  window.__docPostsA26 = [];
  window.__failNext404ChatA26 = "";
  const enc = new TextEncoder();

  window.fetch = async (input, init = {}) => {
    const url = typeof input === "string" ? input : (input?.url || "");
    const method = (init?.method || "GET").toUpperCase();
    const match = method === "POST" && url.match(/^\\/api\\/chats\\/([^/]+)\\/messages$/);
    if (match) {
      const chatId = decodeURIComponent(match[1]);
      const body = JSON.parse(init.body || "{}");
      const context = (body.attachments || []).map((a) => a.text || "").join("\\n");
      window.__docPostsA26.push({ chatId, content: body.content || "", context });
      if (window.__failNext404ChatA26 && chatId === window.__failNext404ChatA26) {
        window.__failNext404ChatA26 = "";
        return new Response(
          JSON.stringify({ error: "not_found", message: "chat not found" }),
          { status: 404, headers: { "Content-Type": "application/json" } },
        );
      }
      const reply = `Reply from ${chatId}`;
      const payload = `event: delta\\ndata: ${JSON.stringify({ text: reply })}\\n\\n`
        + `event: done\\ndata: ${JSON.stringify({ content: reply })}\\n\\n`;
      return new Response(enc.encode(payload), { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
    return orig(input, init);
  };
}"""

BACKUP_REMOTE_MOCK_JS = """() => {
  const orig = window.fetch.bind(window);
  window.__origFetchA26Backup = orig;
  window.fetch = async (input, init = {}) => {
    const url = typeof input === "string" ? input : (input?.url || "");
    const method = (init?.method || "GET").toUpperCase();
    if (method === "GET" && url === "/api/backup/config") {
      return new Response(JSON.stringify({
        enabled: true,
        schedule: "daily",
        hour: 3,
        keep_count: 7,
        target_type: "s3",
        encrypt_enabled: true,
        has_passphrase: true,
        s3: { endpoint: "https://s3.example.test", bucket: "saved-bucket", region: "eu-central-1", prefix: "tona" },
        remote_secrets: { has_s3_secret_key: true },
        backups: [],
      }), { status: 200, headers: { "Content-Type": "application/json" } });
    }
    if (method === "GET" && url === "/api/backup/archives") {
      return new Response(JSON.stringify({
        target_type: "s3",
        archives: [{
          filename: "tona-remote-2026.tona-backup",
          size: 4096,
          modified_at: "2026-04-01T03:00:00Z",
          encrypted: true,
        }],
      }), { status: 200, headers: { "Content-Type": "application/json" } });
    }
    return orig(input, init);
  };
}"""

REORG_PROPOSE_MOCK_JS = """() => {
  const orig = window.fetch.bind(window);
  window.__origFetchA26Reorg = orig;
  window.fetch = async (input, init = {}) => {
    const url = typeof input === "string" ? input : (input?.url || "");
    const method = (init?.method || "GET").toUpperCase();
    if (method === "POST" && url.includes("/api/documents/reorganize/propose")) {
      return new Response(JSON.stringify({
        explanation: "Grouped invoices and manuals into dedicated folders.",
        preferences: "",
        moves: [{ doc_id: "d1", from: "Inbox", to: "Finance/Invoices" }],
        proposed_tree: [
          {
            path: "Finance/Invoices",
            is_new: true,
            count: 1,
            docs: [{ title: "Electricity Invoice March 2025", moved: true, from: "Inbox" }],
          },
          {
            path: "Equipment/Manuals",
            is_new: false,
            count: 1,
            docs: [{ title: "Helios-9 Compressor Manual", moved: false, from: "" }],
          },
        ],
      }), { status: 200, headers: { "Content-Type": "application/json" } });
    }
    return orig(input, init);
  };
}"""


def _no_hscroll(page, label: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{label}: page scrolls sideways by {wide}px")


def _check_light_dark(page, label: str) -> None:
    assert_wcag_contrast(page, f"{label}-light")
    page.emulate_media(color_scheme="dark")
    settle()
    assert_wcag_contrast(page, f"{label}-dark")
    page.emulate_media(color_scheme="light")
    settle()


def _open_settings(page, env) -> None:
    if env.phone:
        env.to_list(page)
        if page.locator("#tab-chats").is_visible():
            page.click("#tab-chats")
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)


def _set_locale(page, env, locale: str) -> None:
    if page.get_attribute("html", "lang") == locale:
        return
    _open_settings(page, env)
    page.select_option("#lang-select", locale)
    wait_until(lambda: page.get_attribute("html", "lang") == locale, f"locale switched to {locale}")
    settle()


def _assert_inside_viewport(page, selector: str, label: str) -> dict:
    rect = page.evaluate(
        """(sel) => {
          const el = document.querySelector(sel);
          if (!el) return null;
          const r = el.getBoundingClientRect();
          return { left: r.left, right: r.right, width: r.width, height: r.height, vw: window.innerWidth };
        }""",
        selector,
    )
    expect(rect is not None, f"{label}: missing {selector}")
    expect(rect["width"] > 0 and rect["height"] > 0, f"{label}: {selector} not visible: {rect}")
    expect(rect["left"] >= -0.5, f"{label}: {selector} clips left edge ({rect['left']:.1f}px)")
    expect(
        rect["right"] <= rect["vw"] + 0.5,
        f"{label}: {selector} clips right edge ({rect['right']:.1f}px > {rect['vw']}px)",
    )
    return rect


def test_audit_a26_notes_chat_approval_waits_for_api(env) -> None:
    """Notes chat approval card disables while in flight, recovers on 500, and stays disabled on 404."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    if env.phone:
        env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#view-notes", state="visible", timeout=WAIT)
    if env.phone:
        page.locator("#note-tree .pgname").first.click()
        page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
        page.click("#note-ask")
    page.wait_for_selector("#note-chat-input", state="visible", timeout=WAIT)
    page.evaluate(NOTES_APPROVAL_MOCK_JS)

    page.fill("#note-chat-input", "Clean up old notes")
    page.click("#note-chat-send")
    card = page.locator("#note-chat-msgs li.approve").first
    card.wait_for(state="visible", timeout=WAIT)

    # Clicking Allow disables buttons while request is pending and does not resolve early.
    card.locator("button.send").click()
    wait_until(
        lambda: card.locator("button.send").is_disabled() and card.locator("button.ghost").is_disabled(),
        "approval buttons disabled in flight",
    )
    expect(card.locator(".btns").count() == 1, "approval buttons kept while request is in flight")
    expect("Allowed" not in card.inner_text(), "no premature Allowed label before server succeeds")

    # 500 error shows notice and re-enables buttons for retry.
    page.evaluate("() => window.__releaseA26 && window.__releaseA26()")
    wait_until(
        lambda: "Simulated approval save error" in page.inner_text("#note-chat-notice"),
        "500 error notice displayed",
    )
    wait_until(
        lambda: card.locator("button.send").is_enabled() and card.locator("button.ghost").is_enabled(),
        "buttons re-enabled after 500",
    )
    expect("Allowed" not in card.inner_text(), "card not marked Allowed after 500 error")

    # Retry succeeds: removes buttons, shows Allowed, and finishes the stream.
    card.locator("button.send").click()
    wait_until(lambda: card.locator(".btns").count() == 0, "buttons removed after successful approval")
    expect("Allowed" in card.inner_text(), "Allowed shown after server succeeds")
    wait_until(
        lambda: "Deleted the requested pages." in page.inner_text("#note-chat-msgs"),
        "stream finished after retry",
    )

    # 404 expired error shows notice and keeps buttons disabled without claiming Allowed.
    page.fill("#note-chat-input", "Delete archived page")
    page.click("#note-chat-send")
    card2 = page.locator("#note-chat-msgs li.approve").nth(1)
    card2.wait_for(state="visible", timeout=WAIT)
    card2.locator("button.send").click()
    wait_until(lambda: "Approval request expired" in page.inner_text("#note-chat-notice"), "404 error notice displayed")
    expect(card2.locator(".btns").count() == 1, "404 card keeps disabled buttons instead of resolving")
    expect(
        card2.locator("button.send").is_disabled() and card2.locator("button.ghost").is_disabled(),
        "404 buttons stay disabled",
    )
    expect("Allowed" not in card2.inner_text(), "404 card not marked Allowed")

    page.evaluate("() => { window.fetch = window.__origFetchA26Notes; }")
    expect(not errors, f"unexpected pageerrors: {errors}")


def _delete_current_chat(page, env) -> None:
    if env.phone:
        page.click("#more")
        page.wait_for_selector("#chat-sheet[open]", timeout=WAIT)
        page.click("#sheet-delete")
    else:
        page.click("#chat-more-btn")
        page.wait_for_selector("#chat-more-menu:not([hidden])", timeout=WAIT)
        page.click("#delete")
    page.wait_for_selector("#delete-dialog[open]", timeout=WAIT)
    page.click("#delete-confirm")
    wait_until(lambda: not page.locator("#delete-dialog").is_visible(), "delete dialog closed")


def test_audit_a26_doc_chat_deleted_chat_recovery(env) -> None:
    """Deleting a linked chat clears stale document chat state, and 404 automatically recreates a chat."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    if env.phone:
        env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.locator("#doc-rows .doc-row", has_text="Electricity Invoice March 2025").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    page.evaluate(DOC_CHAT_RECOVERY_MOCK_JS)

    page.fill("#doc-chat-input", "What is the invoice total?")
    page.click("#doc-chat-send")
    wait_until(
        lambda: page.locator("#doc-chat-thread .doc-chat-continue").count() == 1,
        "Continue in chat shown after turn 1",
    )
    first_chat = page.evaluate("() => window.__docPostsA26[0]?.chatId || ''")
    expect(bool(first_chat), "first turn created a chat ID")

    # Open the linked chat and delete it through the UI.
    page.locator("#doc-chat-thread .doc-chat-continue").first.click()
    page.wait_for_selector("#messages", state="visible", timeout=WAIT)
    wait_until(lambda: not page.locator("#delete").is_disabled(), "delete action enabled for opened chat")
    _delete_current_chat(page, env)

    # Return to Documents: stale Continue button is gone and next question uses a new chat with context.
    # The delete ends by opening a new chat; a click on a tab before that is overridden by it. The address names the
    # new chat's screen once the view has settled.
    page.wait_for_function("() => location.hash === '#/chat'", timeout=WAIT)
    if env.phone:
        env.to_list(page)
    page.click("#tab-documents")
    if env.phone:
        page.locator("#doc-rows .doc-row", has_text="Electricity Invoice March 2025").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    wait_until(
        lambda: page.locator("#doc-chat-thread .doc-chat-continue").count() == 0,
        "stale Continue in chat buttons cleared after delete",
    )

    page.fill("#doc-chat-input", "What is the due date?")
    page.click("#doc-chat-send")
    wait_until(lambda: page.evaluate("() => window.__docPostsA26.length >= 2"), "second question posted")
    wait_until(lambda: page.locator("#doc-chat-input").is_enabled(), "second turn finished")
    second_post = page.evaluate("() => window.__docPostsA26[1]")
    expect(second_post["chatId"] != first_chat, f"new chat created after delete: {second_post}")
    expect("Document:" in second_post["context"], "document context re-sent on new chat after delete")

    # Simulate external deletion (HTTP 404 on POST /messages): retries once with a fresh chat and context.
    page.evaluate("(id) => { window.__failNext404ChatA26 = id; }", second_post["chatId"])
    page.fill("#doc-chat-input", "Who sent this invoice?")
    page.click("#doc-chat-send")
    wait_until(lambda: page.evaluate("() => window.__docPostsA26.length >= 4"), "404 triggered automatic retry")
    wait_until(lambda: page.locator("#doc-chat-input").is_enabled(), "retry turn finished")
    retry_post = page.evaluate("() => window.__docPostsA26[3]")
    expect(retry_post["chatId"] != second_post["chatId"], f"404 retry created fresh chat: {retry_post}")
    expect("Document:" in retry_post["context"], "404 retry included document context")
    expect(f"Reply from {retry_post['chatId']}" in page.inner_text("#doc-chat-thread"), "retry answer rendered")

    page.evaluate("() => { window.fetch = window.__origFetchA26Docs; }")
    expect(not errors, f"unexpected pageerrors: {errors}")


def test_audit_a26_backup_locale_switch_preserves_state(env) -> None:
    """Switching language in Settings keeps loaded remote backup archives and unsaved Backup form edits."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.evaluate(BACKUP_REMOTE_MOCK_JS)

    _open_settings(page, env)
    wait_until(
        lambda: "tona-remote-2026.tona-backup" in page.inner_text("#backup-list"),
        "remote backup archive loaded into #backup-list",
    )

    # Edit fields without saving.
    page.fill("#backup-s3-bucket", "unsaved-bucket-edit")
    page.fill("#backup-s3-secret-key", "unsaved-secret-value")
    page.fill("#backup-sched-pass", "unsaved-passphrase")
    page.click('#backup-schedule-seg [data-backup-sched="weekly"]')

    # Switch UI language from EN to DE.
    page.select_option("#lang-select", "de")
    wait_until(lambda: page.get_attribute("html", "lang") == "de", "locale switched to de")
    settle()

    # Remote archives remain loaded and localized; all unsaved edits remain intact.
    expect(not page.locator("#backup-list").is_hidden(), "remote archive list stays visible after locale switch")
    list_text = page.inner_text("#backup-list")
    expect("tona-remote-2026.tona-backup" in list_text, f"remote archive preserved: {list_text!r}")
    expect("Restore" not in list_text, f"remote archive buttons relocalized to DE: {list_text!r}")
    expect(page.input_value("#backup-s3-bucket") == "unsaved-bucket-edit", "unsaved S3 bucket edit preserved")
    expect(page.input_value("#backup-s3-secret-key") == "unsaved-secret-value", "unsaved S3 secret preserved")
    expect(page.input_value("#backup-sched-pass") == "unsaved-passphrase", "unsaved passphrase preserved")
    expect(
        page.get_attribute('#backup-schedule-seg [data-backup-sched="weekly"]', "aria-checked") == "true",
        "unsaved schedule selection preserved",
    )

    # Restore locale to EN and original fetch.
    page.select_option("#lang-select", "en")
    wait_until(lambda: page.get_attribute("html", "lang") == "en", "locale restored to en")
    page.evaluate("() => { window.fetch = window.__origFetchA26Backup; }")
    expect(not errors, f"unexpected pageerrors: {errors}")


def test_audit_a26_reorganize_phone_layout_and_de_buttons(env) -> None:
    """Reorganize workspace keeps folder tree tall and DE action buttons unclipped on 360x667 phones."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.evaluate(REORG_PROPOSE_MOCK_JS)
    sizes = PHONE_REORG_SIZES if env.phone else [(1280, 800)]

    _set_locale(page, env, "de")
    if env.phone:
        env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.click("#doc-reorg-btn")
    page.wait_for_selector("#doc-reorg-workspace:not([hidden])", timeout=WAIT)
    page.wait_for_selector("#doc-reorg-tree .doc-rt-folder", timeout=WAIT)
    expect(page.get_attribute("#view-documents", "data-view") == "reorganize", "view-documents data-view=reorganize")

    for width, height in sizes:
        page.set_viewport_size({"width": width, "height": height})
        settle()
        label = f"reorg-de-{width}x{height}"
        cancel_rect = _assert_inside_viewport(page, "#doc-reorg-cancel", label)
        apply_rect = _assert_inside_viewport(page, "#doc-reorg-apply", label)
        scroll_rect = _assert_inside_viewport(page, ".doc-reorg-scroll", label)
        tree_rect = _assert_inside_viewport(page, "#doc-reorg-tree", label)
        expect(scroll_rect["height"] >= 120, f"{label}: .doc-reorg-scroll collapsed ({scroll_rect['height']:.1f}px)")
        expect(tree_rect["height"] >= 40, f"{label}: #doc-reorg-tree collapsed ({tree_rect['height']:.1f}px)")
        if env.phone:
            expect(page.locator("#panel-documents").is_hidden(), f"{label}: #panel-documents hidden during reorganize")
            expect(cancel_rect["height"] >= 44, f"{label}: cancel touch target < 44px ({cancel_rect['height']:.1f}px)")
            expect(apply_rect["height"] >= 44, f"{label}: apply touch target < 44px ({apply_rect['height']:.1f}px)")
        _no_hscroll(page, label)
        if width == 360 or not env.phone:
            _check_light_dark(page, label)

    page.click("#doc-reorg-cancel")
    page.wait_for_selector("#doc-list-main:not([hidden])", timeout=WAIT)
    expect(page.get_attribute("#view-documents", "data-view") == "all", "canceling reorganize resets data-view")
    _set_locale(page, env, "en")
    page.evaluate("() => { window.fetch = window.__origFetchA26Reorg; }")
    expect(not errors, f"unexpected pageerrors: {errors}")


AUDIT_A26 = [
    test_audit_a26_notes_chat_approval_waits_for_api,
    test_audit_a26_doc_chat_deleted_chat_recovery,
    test_audit_a26_backup_locale_switch_preserves_state,
    test_audit_a26_reorganize_phone_layout_and_de_buttons,
]
