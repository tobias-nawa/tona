# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright regression tests for #1191: chat queue, search close, note history, todo planner, doc chat, clock fire."""

from __future__ import annotations

import time

from harness import expect, wait_until

WAIT = 15000


def _open_tab(page, env, tab_id: str) -> None:
    env.to_list(page)
    page.click(tab_id)


def _open_canvas(page, env) -> str:
    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=WAIT)
        return "#canvas-sheet"
    if page.get_attribute("#app", "data-canvas") != "open":
        page.click("#canvas-toggle")
    page.wait_for_selector("#canvas-pane", state="visible", timeout=WAIT)
    return "#canvas-pane"


def _verify_search_failing_hit(page, env) -> None:
    if env.phone:
        env.to_list(page)
        page.click("#search-open-phone")
    else:
        page.keyboard.press("Control+k")
    page.wait_for_selector("#view-search", state="visible", timeout=WAIT)
    page.fill("#search-input", "zucchini")
    page.wait_for_selector("#search-results .hit", timeout=WAIT)
    page.click('#search-filters [data-search-kind="chat"]')
    wait_until(lambda: page.locator("#search-results .hit").count() == 1, "single chat hit shown")

    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__origFetchSearch1191 = orig;
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            const method = (init?.method || "GET").toUpperCase();
            if (method === "GET" && /^\\/api\\/chats\\/[^/]+$/.test(url)) {
              return new Response(JSON.stringify({ error: "not_found", message: "Chat removed" }), {
                status: 404, headers: { "Content-Type": "application/json" },
              });
            }
            return orig(input, init);
          };
        }"""
    )
    page.click("#search-results .hit >> nth=0")
    page.wait_for_selector("#search-notice:not([hidden])", timeout=WAIT)
    expect("Chat removed" in page.inner_text("#search-notice"), "search notice displays openChat failure")
    expect(page.get_attribute("#app", "data-section") == "search", "stays on search after failed chat hit")
    page.evaluate("() => { window.fetch = window.__origFetchSearch1191; }")

    if env.phone:
        page.click("#search-close")
    else:
        page.keyboard.press("Escape")
    wait_until(
        lambda: not page.locator("#view-search").is_visible(),
        "Back/Escape still closes Search after failed hit",
    )


def test_audit1191_chat_queue_and_search_failing_hit(env) -> None:
    """Queued message during new-chat creation survives show(), and failing search chat hit keeps Escape/Back live."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    # 1. Hold POST /api/chats while a second message is queued.
    page.evaluate(
        """() => {
          window.__origFetch1191 = window.fetch.bind(window);
          window.__releaseCreate1191 = null;
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            const method = (init?.method || "GET").toUpperCase();
            if (url === "/api/chats" && method === "POST" && !window.__createdOnce1191) {
              window.__createdOnce1191 = true;
              await new Promise((resolve) => { window.__releaseCreate1191 = resolve; });
            }
            return window.__origFetch1191(input, init);
          };
        }"""
    )
    page.fill("#input", "First queued message")
    page.click("#send")
    wait_until(lambda: page.evaluate("() => Boolean(window.__releaseCreate1191)"), "createChat held")
    page.fill("#input", "Second queued message")
    page.click("#send")
    page.wait_for_selector("#queue-bar:not([hidden])", timeout=WAIT)
    expect("Second queued message" in page.inner_text("#queue-text"), "second message queued while creating chat")

    page.evaluate("() => { window.__releaseCreate1191(); window.fetch = window.__origFetch1191; }")
    wait_until(
        lambda: (
            "First queued message" in page.inner_text("#messages")
            and "Second queued message" in page.inner_text("#messages")
        ),
        "both first and queued second messages sent after new chat creation",
    )
    wait_until(lambda: page.locator("#stop").is_hidden(), "queued chat turn completed")

    _verify_search_failing_hit(page, env)
    expect(not errors, f"unexpected pageerrors: {errors}")


def _verify_todo_planner_error(page, env) -> None:
    if env.phone:
        page.click("#note-back")
    _open_tab(page, env, "#tab-todos")
    page.wait_for_selector("#view-todos", state="visible", timeout=WAIT)
    plan_btn = "#todo-phone-plan" if env.phone else "#todo-plan-open"
    page.click(plan_btn)
    page.wait_for_selector("#todo-plan-workspace:not([hidden])", timeout=WAIT)
    wait_until(lambda: page.locator("#todo-plan-apply").is_enabled(), "Apply enabled on first successful plan")
    page.click("#todo-plan-cancel")
    page.wait_for_selector("#todo-plan-workspace", state="hidden", timeout=WAIT)

    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__origFetchPlan1191 = orig;
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            if (url === "/api/todos/plan/propose") {
              return new Response(JSON.stringify({ error: "internal", message: "Planner down" }), {
                status: 500, headers: { "Content-Type": "application/json" },
              });
            }
            return orig(input, init);
          };
        }"""
    )
    page.click(plan_btn)
    page.wait_for_selector("#todo-plan-workspace:not([hidden])", timeout=WAIT)
    wait_until(lambda: "Planner down" in page.inner_text("#todo-plan-note"), "propose error shown")
    expect(page.locator("#todo-plan-apply").is_disabled(), "Apply stays disabled after propose error")
    page.evaluate("() => { window.fetch = window.__origFetchPlan1191; }")


def test_audit1191_notes_history_and_todo_planner(env) -> None:
    """NotesHistory clears stale counts across pages, and TodoPlanner disables Apply on propose failure."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    # 3. NotesHistory: Note A count never leaks onto Note B during in-flight/failed versions load.
    _open_tab(page, env, "#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__origFetchNotes1191 = orig;
          window.__releaseHomeVers1191 = null;
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            if (url.startsWith("/api/notes/versions?")) {
              const p = new URL(url, location.origin).searchParams.get("path") || "";
              if (p.includes("Reading")) {
                return new Response(JSON.stringify({ versions: [
                  { id: "v2", time: "2026-05-02T10:00:00Z", size: 20 },
                  { id: "v1", time: "2026-05-01T10:00:00Z", size: 10 },
                ] }), { status: 200, headers: { "Content-Type": "application/json" } });
              }
              if (!window.__homeHeld1191) {
                window.__homeHeld1191 = true;
                await new Promise((r) => { window.__releaseHomeVers1191 = r; });
              }
              return new Response(JSON.stringify({ error: "internal", message: "Versions offline" }), {
                status: 500, headers: { "Content-Type": "application/json" },
              });
            }
            return orig(input, init);
          };
        }"""
    )
    page.click("#note-tree >> text=Reading list")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    wait_until(lambda: "2 versions" in page.inner_text("#note-versions-count"), "Reading list shows 2 versions")

    if env.phone:
        page.click("#note-back")
    page.click("#note-tree >> text=Home")
    wait_until(lambda: page.inner_text("#note-title") == "Home", "Home page opened")
    expect("0 versions" in page.inner_text("#note-versions-count"), "Home immediately clears Reading list count")
    page.evaluate("() => window.__releaseHomeVers1191?.()")
    wait_until(lambda: "Versions offline" in page.inner_text("#note-notice"), "versions error shown in note notice")
    expect("0 versions" in page.inner_text("#note-versions-count"), "Home stays at 0 versions after error")

    page.click("#note-versions-open")
    time.sleep(0.2)
    expect(page.locator("#note-history-bar").is_hidden(), "history bar stays closed when refreshVersions fails")
    page.evaluate("() => { window.fetch = window.__origFetchNotes1191; }")

    _verify_todo_planner_error(page, env)
    expect(not errors, f"unexpected pageerrors: {errors}")


def _verify_clock_fire_backoff(page, env) -> None:
    if env.phone:
        page.click("#doc-back")
        _open_tab(page, env, "#tab-chats")
    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__origFetchClk1191 = orig;
          window.__clkFireCalls1191 = 0;
          const past = Date.now() - 5000;
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            const method = (init?.method || "GET").toUpperCase();
            if (method === "GET" && /^\\/api\\/chats\\/[^/]+\\/canvas$/.test(url)) {
              return new Response(JSON.stringify({
                widgets: [{
                  id: "w-clk-1191", type: "clock", title: "Expired Timer", rev: 1,
                  content: {
                    clock: {
                      mode: "timer", duration_sec: 10, running: true,
                      started_at: past - 10000, target_at: past, fired: false,
                    },
                  },
                }],
                deleted: [],
              }), { status: 200, headers: { "Content-Type": "application/json" } });
            }
            if (method === "POST" && url.endsWith("/clock/fire")) {
              window.__clkFireCalls1191 += 1;
              return new Response(JSON.stringify({ error: "internal", message: "Clock fire failed" }), {
                status: 500, headers: { "Content-Type": "application/json" },
              });
            }
            return orig(input, init);
          };
        }"""
    )
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    _open_canvas(page, env)
    wait_until(lambda: page.evaluate("() => window.__clkFireCalls1191") >= 1, "expired clock attempted fire once")
    time.sleep(1.1)
    calls = page.evaluate("() => window.__clkFireCalls1191")
    expect(calls == 1, f"clock fire stormed instead of backing off: {calls} calls in 1.1s")
    notice_sel = "#cv-notice-sheet" if env.phone else "#cv-notice"
    expect("Clock fire failed" in page.inner_text(notice_sel), "canvas notice surfaced clock fire error")
    page.evaluate("() => { window.fetch = window.__origFetchClk1191; }")


def test_audit1191_doc_chat_and_clock_fire_backoff(env) -> None:
    """DocumentsChat retries keep the doc context attached after a turn-1 error; clock fire backs off, no storm."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    # 5. DocumentsChat: failed turn 1 preserves document context for turn 2; turn 3 sends bare question.
    _open_tab(page, env, "#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    page.locator("#doc-rows .doc-row", has_text="Helios-9 Compressor Manual").click()
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)

    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__origFetchDoc1191 = orig;
          window.__docPrompts1191 = [];
          window.__docCtx1191 = [];
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            if (url.includes("/messages") && (init?.method || "").toUpperCase() === "POST") {
              const body = JSON.parse(init.body || "{}");
              window.__docPrompts1191.push(body.content || "");
              window.__docCtx1191.push((body.attachments || []).map((a) => a.text || "").join("\\n"));
              if (window.__docPrompts1191.length === 1) {
                return new Response(JSON.stringify({ error: "engine_down", message: "Engine offline" }), {
                  status: 503, headers: { "Content-Type": "application/json" },
                });
              }
            }
            return orig(input, init);
          };
        }"""
    )
    page.fill("#doc-chat-input", "What is the service interval?")
    page.click("#doc-chat-send")
    wait_until(lambda: page.locator("#doc-chat-send").is_enabled(), "failed first doc chat turn settled")

    page.fill("#doc-chat-input", "Retry service interval")
    page.click("#doc-chat-send")
    wait_until(lambda: len(page.evaluate("() => window.__docPrompts1191")) == 2, "second turn sent")
    wait_until(lambda: page.locator("#doc-chat-send").is_enabled(), "second turn settled")

    page.fill("#doc-chat-input", "Follow up question")
    page.click("#doc-chat-send")
    wait_until(lambda: len(page.evaluate("() => window.__docPrompts1191")) == 3, "third turn sent")
    wait_until(lambda: page.locator("#doc-chat-send").is_enabled(), "third turn settled")

    prompts = page.evaluate("() => window.__docPrompts1191")
    ctx = page.evaluate("() => window.__docCtx1191")
    expect(prompts[1] == "Retry service interval", f"doc context leaked into the visible message: {prompts[1]!r}")
    expect('Document: "' in ctx[1] and "Helios" in ctx[1], f"retry lost doc context: {ctx[1]!r}")
    expect(prompts[2] == "Follow up question", f"follow-up changed the visible message: {prompts[2]!r}")
    expect('Document: "' in ctx[2], f"follow-up lost doc context (text notes are not kept in history): {ctx[2]!r}")
    page.evaluate("() => { window.fetch = window.__origFetchDoc1191; }")

    _verify_clock_fire_backoff(page, env)
    expect(not errors, f"unexpected pageerrors: {errors}")


AUDIT_1191 = [
    test_audit1191_chat_queue_and_search_failing_hit,
    test_audit1191_notes_history_and_todo_planner,
    test_audit1191_doc_chat_and_clock_fire_backoff,
]
