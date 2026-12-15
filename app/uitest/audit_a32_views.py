# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright regressions of audit attempt 32 for the WebUI: a failed send gives the prompt back, and Save as note on
an audio transcript retries with a suffix when the name exists."""

from __future__ import annotations

from harness import expect, wait_until

WAIT = 15000
WAV = (
    b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
    b"\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
)


def test_a32_send_error_before_stream_restores_prompt(env) -> None:
    """An error before the SSE start event removes the unsent bubble and puts the prompt back in the composer."""
    page = env.open()
    env.to_list(page)

    def fail_send(route) -> None:
        if route.request.method == "POST":
            route.fulfill(status=500, content_type="application/json", body='{"error":"boom","message":"disk full"}')
        else:
            route.continue_()

    page.route("**/api/chats/*/messages", fail_send)
    page.click("#new-chat")
    page.fill("#input", "keep this prompt a32")
    page.press("#input", "Enter")
    page.wait_for_selector("#chat-notice:not([hidden]), .notice:not([hidden])", timeout=WAIT)
    wait_until(lambda: page.input_value("#input") == "keep this prompt a32", "prompt restored after failed send")
    expect(page.locator("#msgs li.msg", has_text="keep this prompt a32").count() == 0, "unsent bubble removed")


def test_a32_audio_save_note_retries_with_suffix_on_409(env) -> None:
    """Save as note on a transcript that collides with an existing page retries once with a time suffix."""
    page = env.open()
    env.to_list(page)
    page.click("#new-chat")
    seen: list[str] = []

    def first_conflicts(route) -> None:
        if route.request.method != "POST":
            route.continue_()
            return
        name = route.request.post_data_json.get("name", "")
        seen.append(name)
        if len(seen) == 1:
            route.fulfill(status=409, content_type="application/json", body='{"error":"exists","message":"exists"}')
        else:
            route.continue_()

    page.route("**/api/notes/pages", first_conflicts)
    page.set_input_files("#attach-input", [{"name": "a32-standup.wav", "mimeType": "audio/wav", "buffer": WAV}])
    page.wait_for_selector("#audio-card:not([hidden])", timeout=WAIT)
    page.click("#audio-transcribe")
    page.wait_for_selector("#audio-result:not([hidden])", timeout=WAIT)
    page.click("#audio-save-note")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    expect(len(seen) == 2 and seen[1].startswith(seen[0] + " "), f"second create adds a suffix: {seen}")


AUDIT_A32 = [test_a32_send_error_before_stream_restores_prompt, test_a32_audio_save_note_retries_with_suffix_on_409]
