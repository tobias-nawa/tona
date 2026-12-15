# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright regression tests for #1249: Documents chat inline approvals and Stop/abort."""

from __future__ import annotations

from contrast import assert_wcag_contrast
from harness import expect, settle, wait_until

WAIT = 15000

DOC_CHAT_1249_MOCK_JS = """() => {
  const orig = window.fetch.bind(window);
  window.__origFetch1249 = orig;
  window.__approvals1249 = [];
  window.__aborted1249 = false;
  let turnSeq = 0;
  const controllers = {};
  const enc = new TextEncoder();
  const push = (ctrl, ev, data) => ctrl.enqueue(enc.encode(`event: ${ev}\\ndata: ${JSON.stringify(data)}\\n\\n`));

  window.fetch = async (input, init = {}) => {
    const url = typeof input === "string" ? input : (input?.url || "");
    const method = (init?.method || "GET").toUpperCase();
    if (method === "POST" && url.includes("/api/chats/") && url.endsWith("/messages")) {
      turnSeq += 1;
      const myTurn = turnSeq;
      const stream = new ReadableStream({
        start(ctrl) {
          controllers[myTurn] = ctrl;
          init?.signal?.addEventListener?.("abort", () => {
            window.__aborted1249 = true;
            try { ctrl.error(new DOMException("Aborted", "AbortError")); } catch {}
          });
          if (myTurn === 1) {
            push(ctrl, "web_approval", {
              id: "web-1249",
              kind: "search",
              host: "html.duckduckgo.com",
              queries: ["electricity tariff 2025"],
            });
          } else if (myTurn === 2) {
            push(ctrl, "schedule_approval", {
              id: "sched-1249",
              action: "add",
              items: [{ title: "Pay electricity bill", kind: "reminder", when_summary: "2025-04-01" }],
            });
          } else {
            push(ctrl, "web_approval", {
              id: "web-1249-stop",
              kind: "search",
              host: "html.duckduckgo.com",
              queries: ["stalled query"],
            });
          }
        },
      });
      return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
    if (method === "POST" && url === "/api/web-search/approvals/web-1249") {
      window.__approvals1249.push({ kind: "web", body: JSON.parse(init.body || "{}") });
      const ctrl = controllers[1];
      if (ctrl) {
        push(ctrl, "delta", { text: "Verified tariff is 0.31 EUR/kWh." });
        push(ctrl, "done", { content: "Verified tariff is 0.31 EUR/kWh." });
        ctrl.close();
      }
      return new Response(
        JSON.stringify({ ok: true }), { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    if (method === "POST" && url === "/api/scheduled/approval") {
      window.__approvals1249.push({ kind: "schedule", body: JSON.parse(init.body || "{}") });
      const ctrl = controllers[2];
      if (ctrl) {
        push(ctrl, "delta", { text: "Okay, I will not schedule a reminder." });
        push(ctrl, "done", { content: "Okay, I will not schedule a reminder." });
        ctrl.close();
      }
      return new Response(
        JSON.stringify({ ok: true }), { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    return orig(input, init);
  };
}"""


def _check_light_dark_contrast(page, label: str) -> None:
    assert_wcag_contrast(page, f"{label}-light")
    page.emulate_media(color_scheme="dark")
    settle()
    assert_wcag_contrast(page, f"{label}-dark")
    page.emulate_media(color_scheme="light")
    settle()


def _no_hscroll(page, label: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{label}: page scrolls sideways by {wide}px")


def test_audit1249_documents_chat_approvals_and_stop(env) -> None:
    """Documents chat dock renders inline web/schedule approval cards and cleanly aborts via Stop."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    if env.phone:
        env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.locator("#doc-rows .doc-row", has_text="Electricity Invoice March 2025").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    page.evaluate(DOC_CHAT_1249_MOCK_JS)

    # 1. Inline web_approval card resolves cleanly without stalling the dock.
    page.fill("#doc-chat-input", "Compare against current rates")
    page.click("#doc-chat-send")
    page.wait_for_selector('#doc-chat-thread .web-card[data-approval-id="web-1249"]', timeout=WAIT)
    expect(page.locator("#doc-chat-stop").is_visible(), "Stop button shown while streaming")
    expect(page.locator("#doc-chat-send").is_hidden(), "Send button hidden while streaming")
    expect(page.locator("#doc-chat-input").is_disabled(), "input disabled while streaming")
    _no_hscroll(page, f"doc-chat-web-approval-{env.tag}")
    _check_light_dark_contrast(page, f"doc-chat-web-approval-{env.tag}")

    page.click('#doc-chat-thread .web-card[data-approval-id="web-1249"] .send')
    wait_until(
        lambda: "Verified tariff is 0.31 EUR/kWh." in page.inner_text("#doc-chat-thread"),
        "approved web search answer streamed",
    )
    wait_until(lambda: page.locator("#doc-chat-input").is_enabled(), "input re-enabled after web approval")
    expect(page.locator("#doc-chat-stop").is_hidden(), "Stop hidden after turn finishes")
    wait_until(
        lambda: page.locator('#doc-chat-thread .web-card.resolved[data-approval-id="web-1249"]').count() == 1,
        "resolved web approval card kept in thread",
    )

    # 2. Inline schedule_approval card declines cleanly without stalling.
    page.fill("#doc-chat-input", "Remind me to pay before the due date")
    page.click("#doc-chat-send")
    page.wait_for_selector('#doc-chat-thread .sched-card[data-approval-id="sched-1249"]', timeout=WAIT)
    _no_hscroll(page, f"doc-chat-sched-approval-{env.tag}")
    _check_light_dark_contrast(page, f"doc-chat-sched-approval-{env.tag}")

    page.click('#doc-chat-thread .sched-card[data-approval-id="sched-1249"] .ghost')
    wait_until(
        lambda: "Okay, I will not schedule a reminder." in page.inner_text("#doc-chat-thread"),
        "declined schedule approval answer streamed",
    )
    wait_until(lambda: page.locator("#doc-chat-input").is_enabled(), "input re-enabled after schedule approval")

    # 3. Clicking Stop aborts an in-flight request blocked on an approval card and unlocks input.
    page.fill("#doc-chat-input", "Search another rate")
    page.click("#doc-chat-send")
    page.wait_for_selector('#doc-chat-thread .web-card[data-approval-id="web-1249-stop"]', timeout=WAIT)
    page.click("#doc-chat-stop")
    wait_until(lambda: page.locator("#doc-chat-input").is_enabled(), "input re-enabled immediately after Stop")
    expect(page.locator("#doc-chat-stop").is_hidden(), "Stop button hides after abort")
    expect(page.locator("#doc-chat-send").is_visible(), "Send button reappears after abort")
    expect(
        page.locator('#doc-chat-thread .web-card[data-approval-id="web-1249-stop"]').count() == 0,
        "stale unresolved approval card removed on abort",
    )
    expect(page.evaluate("() => window.__aborted1249") is True, "in-flight fetch signal aborted")
    expect("Stopped before the end." in page.inner_text("#doc-chat-thread"), "localized stopped message shown")

    approvals = page.evaluate("() => window.__approvals1249")
    expect(len(approvals) == 2, f"expected 2 approval resolutions, got {approvals!r}")
    expect(approvals[0]["kind"] == "web" and approvals[0]["body"]["allow"] is True, f"web payload: {approvals[0]!r}")
    expect(
        approvals[1]["kind"] == "schedule"
        and approvals[1]["body"]["id"] == "sched-1249"
        and approvals[1]["body"]["allow"] is False,
        f"schedule payload: {approvals[1]!r}",
    )
    page.evaluate("() => { window.fetch = window.__origFetch1249; }")
    expect(not errors, f"unexpected pageerrors: {errors}")


AUDIT_1249 = [test_audit1249_documents_chat_approvals_and_stop]
