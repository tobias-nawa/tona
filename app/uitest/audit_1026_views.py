# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for #1026: auto-summarize chat switch, dictation cancel, and notes chat reset races."""

from __future__ import annotations

from audio_views import FAKE_MIC_JS
from harness import expect, wait_until

WAIT = 15000


def _open_notes(page, env) -> None:
    if env.phone:
        env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)


def test_audit1026_auto_summarize_chat_switch_race(env) -> None:
    """Switching to a new chat while autoSummarizeAndRetry reloads Chat A never sends Chat A's prompt to Chat B."""
    page = env.open()
    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)

    # Gate the post-compact reload GET /api/chats/<id> and count message POSTs after compaction.
    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__origFetch1026 = orig;
          window.__compact1026 = {
            compacted: false,
            reloadHeld: false,
            releaseReload: null,
            reloadDone: false,
            postMessagesAfterCompact: [],
          };
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            const method = (init?.method || (typeof input === "object" ? input?.method : "") || "GET").toUpperCase();
            const st = window.__compact1026;
            if (method === "POST" && url.includes("/api/chats/") && url.endsWith("/compact")) {
              const resp = await orig(input, init);
              st.compacted = true;
              return resp;
            }
            if (st.compacted && !st.reloadHeld && method === "GET" && /\\/api\\/chats\\/[^/?]+$/.test(url)) {
              st.reloadHeld = true;
              const resp = await orig(input, init);
              await new Promise((resolve) => { st.releaseReload = resolve; });
              st.reloadDone = true;
              return resp;
            }
            if (st.compacted && method === "POST" && url.includes("/api/chats/") && url.endsWith("/messages")) {
              st.postMessagesAfterCompact.push({ url, body: init?.body || "" });
            }
            return orig(input, init);
          };
        }"""
    )

    env.fx.engine("overflow")
    page.fill("#input", "Chat A overflow prompt")
    page.click("#send")
    wait_until(
        lambda: page.evaluate("() => Boolean(window.__compact1026?.reloadHeld)"),
        "post-compact reload held",
    )

    # Switch to a new chat while Chat A's post-compact reload is still in flight.
    if env.phone:
        env.to_list(page)
    page.click("#new-chat")
    page.wait_for_selector("#messages .welcome", timeout=WAIT)

    wait_until(
        lambda: page.evaluate("() => Boolean(window.__compact1026?.releaseReload)"),
        "gated reload response ready",
    )
    page.evaluate(
        """async () => {
          window.__compact1026.releaseReload();
          await new Promise((r) => setTimeout(r, 100));
          if (window.__origFetch1026) window.fetch = window.__origFetch1026;
        }"""
    )
    wait_until(
        lambda: page.evaluate("() => Boolean(window.__compact1026?.reloadDone)"),
        "gated reload finished",
    )
    posted = page.evaluate("() => window.__compact1026.postMessagesAfterCompact")
    expect(len(posted) == 0, f"Chat A prompt leaked into new chat after switch: {posted!r}")
    expect("Chat A overflow prompt" not in page.inner_text("#messages"), "new chat must stay clean")


def test_audit1026_dictation_cancel_during_transcribe_race(env) -> None:
    """Canceling dictation while /api/audio/transcriptions is in flight aborts and ignores late text."""
    errors: list[str] = []
    env.ctx.add_init_script(FAKE_MIC_JS)
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    _open_notes(page, env)
    page.click("#note-tree >> text=Reading list")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    page.click("#note-edit")
    page.wait_for_selector("#note-editor:not([hidden])", timeout=WAIT)
    before_text = page.input_value("#note-editor")

    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__origFetchDict1026 = orig;
          window.__dict1026 = { held: false, hasSignal: false, aborted: false, release: null, done: false };
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            if (url.includes("/api/audio/transcriptions")) {
              const st = window.__dict1026;
              st.held = true;
              st.hasSignal = Boolean(init && init.signal);
              if (init?.signal) {
                init.signal.addEventListener("abort", () => { st.aborted = true; });
              }
              await new Promise((resolve) => { st.release = resolve; });
              st.done = true;
              return new Response(JSON.stringify({ text: "STALE DICTATED TEXT" }), {
                status: 200,
                headers: { "Content-Type": "application/json" },
              });
            }
            return orig(input, init);
          };
        }"""
    )

    page.click("#note-mic-btn")
    page.wait_for_selector("#note-rec-bar:not([hidden])", timeout=WAIT)
    page.click("#note-rec-stop")
    wait_until(
        lambda: page.evaluate("() => Boolean(window.__dict1026?.held)"),
        "note dictation transcription request held",
    )
    expect(
        page.evaluate("() => Boolean(window.__dict1026?.hasSignal)"),
        "audioApi.transcribe must forward AbortSignal to fetch",
    )

    # Exit edit mode (triggers Notes.mode() -> dictate.cancel()) while transcription is in flight.
    page.click("#note-done")
    wait_until(
        lambda: page.evaluate("() => Boolean(window.__dict1026?.aborted)"),
        "cancel aborted in-flight transcription signal",
    )

    # Even if a late transcription response still resolves, it must not insert into the editor.
    page.evaluate(
        """async () => {
          if (window.__dict1026?.release) window.__dict1026.release();
          await new Promise((r) => setTimeout(r, 80));
          if (window.__origFetchDict1026) window.fetch = window.__origFetchDict1026;
        }"""
    )
    wait_until(
        lambda: page.evaluate("() => Boolean(window.__dict1026?.done)"),
        "late transcription settled",
    )
    expect(
        page.input_value("#note-editor") == before_text,
        "stale dictation must not mutate note editor after cancel",
    )
    expect(not errors, f"unexpected pageerrors: {errors}")


def test_audit1026_notes_chat_reset_during_stream_race(env) -> None:
    """Clicking Reset in NotesChat aborts an active stream and ignores any late SSE chunks."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    _open_notes(page, env)
    if env.phone:
        page.click("#note-tree >> text=Reading list")
        page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
        page.click("#note-ask")
    page.wait_for_selector("#note-chat-input", state="visible", timeout=WAIT)

    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__origFetchNC1026 = orig;
          window.__nc1026 = { started: false, aborted: false, pushLate: null };
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            const method = (init?.method || (typeof input === "object" ? input?.method : "") || "GET").toUpperCase();
            if (method === "POST" && url.endsWith("/api/notes/chat")) {
              const st = window.__nc1026;
              st.started = true;
              if (init?.signal) {
                init.signal.addEventListener("abort", () => { st.aborted = true; });
              }
              const enc = new TextEncoder();
              const body = new ReadableStream({
                start(ctrl) {
                  ctrl.enqueue(enc.encode('event: delta\\ndata: {"text":"Early chunk"}\\n\\n'));
                  st.pushLate = () => {
                    ctrl.enqueue(enc.encode('event: delta\\ndata: {"text":" LATE_STALE_DELTA"}\\n\\n'));
                    ctrl.enqueue(enc.encode('event: done\\ndata: {"changes":0}\\n\\n'));
                    ctrl.close();
                  };
                },
              });
              return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
            }
            return orig(input, init);
          };
        }"""
    )

    page.fill("#note-chat-input", "Summarize this page")
    page.click("#note-chat-send")
    wait_until(
        lambda: page.evaluate("() => Boolean(window.__nc1026?.started)"),
        "notes chat stream started",
    )
    wait_until(lambda: "Early chunk" in page.inner_text("#note-chat-msgs"), "initial notes chat delta visible")

    page.click("#note-chat-reset")
    wait_until(
        lambda: page.evaluate("() => Boolean(window.__nc1026?.aborted)"),
        "reset aborted active notes chat stream",
    )
    wait_until(lambda: page.locator("#note-chat-msgs li").count() == 0, "notes chat cleared after reset")

    page.evaluate(
        """async () => {
          if (window.__nc1026?.pushLate) window.__nc1026.pushLate();
          await new Promise((r) => setTimeout(r, 100));
          if (window.__origFetchNC1026) window.fetch = window.__origFetchNC1026;
        }"""
    )
    expect(page.locator("#note-chat-msgs li").count() == 0, "late SSE chunks must not repopulate reset notes chat")
    expect("LATE_STALE_DELTA" not in page.inner_text("#note-chat-msgs"), "stale delta must be dropped")
    expect(page.locator("#note-chat-input").is_enabled(), "notes chat input must be enabled after reset")
    expect(not errors, f"unexpected pageerrors: {errors}")


AUDIT_1026 = [
    test_audit1026_auto_summarize_chat_switch_race,
    test_audit1026_dictation_cancel_during_transcribe_race,
    test_audit1026_notes_chat_reset_during_stream_race,
]
