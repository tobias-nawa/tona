# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for mic dictation, diarized transcription (#47), and coding-active model switch guard (#522)."""

from __future__ import annotations

from pathlib import Path

from harness import expect, wait_until

WAIT = 15000

FAKE_MIC_JS = """
(() => {
  const wav = new Uint8Array(64);
  const str = (off, s) => { for (let i = 0; i < s.length; i++) wav[off + i] = s.charCodeAt(i); };
  const dv = new DataView(wav.buffer);
  str(0, "RIFF"); dv.setUint32(4, 56, true); str(8, "WAVE"); str(12, "fmt ");
  dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
  dv.setUint32(24, 16000, true); dv.setUint32(28, 32000, true); dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true); str(36, "data"); dv.setUint32(40, 20, true);
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: {
      async getUserMedia() {
        return { getTracks() { return [{ stop() {} }]; } };
      },
    },
  });
  window.MediaRecorder = class FakeMediaRecorder extends EventTarget {
    constructor() { super(); this.state = "inactive"; this.mimeType = "audio/wav"; }
    start() { this.state = "recording"; }
    stop() {
      this.state = "inactive";
      const blob = new Blob([wav], { type: "audio/wav" });
      const dataEv = new Event("dataavailable");
      dataEv.data = blob;
      this.dispatchEvent(dataEv);
      this.dispatchEvent(new Event("stop"));
    }
  };
})();
"""


def _no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: page scrolls sideways by {wide}px")


def test_audio_dictation_and_transcript(env) -> None:
    """Mic dictation inserts text at cursor, and attaching audio transcribes with speaker labels and Save as note."""
    env.ctx.add_init_script(FAKE_MIC_JS)
    page = env.open()
    page.wait_for_selector("#mic-btn", timeout=WAIT)

    # 1. Mic dictation into chat composer
    page.click("#mic-btn")
    page.wait_for_selector("#rec-bar:not([hidden])", timeout=WAIT)
    expect("Recording" in page.inner_text("#rec-status"), "recording timer appears")
    _no_hscroll(page, "audio-recording")
    page.click("#rec-stop")
    wait_until(
        lambda: "quarterly forecast" in page.input_value("#input"),
        "transcribed dictation inserted into composer",
    )
    expect(page.locator("#rec-bar").is_hidden(), "recording bar hides after transcription")

    # 2. Attach audio file -> Identify speakers -> Transcribe -> Insert into chat -> Save as note
    wav_bytes = (
        b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
        b"\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
    )
    page.set_input_files(
        "#attach-input",
        [{"name": "q3-standup.wav", "mimeType": "audio/wav", "buffer": wav_bytes}],
    )
    page.wait_for_selector("#audio-card:not([hidden])", timeout=WAIT)
    expect("q3-standup.wav" in page.inner_text("#audio-name"), "audio filename shown")
    page.click("#audio-diarize")
    expect(page.get_attribute("#audio-diarize", "aria-checked") == "true", "Identify speakers toggles on")
    page.click("#audio-transcribe")
    page.wait_for_selector("#audio-result:not([hidden])", timeout=WAIT)
    seg_text = page.inner_text("#audio-segments")
    expect("Speaker 1" in seg_text and "Speaker 2" in seg_text, f"speakers shown: {seg_text!r}")
    expect("0:14" in seg_text, f"timestamp shown: {seg_text!r}")
    page.click("#audio-segments .t >> text=0:14")
    expect(page.locator("#audio-segments .audio-seg.hit").count() == 1, "clicked timestamp highlights segment")
    _no_hscroll(page, "audio-transcript")

    page.click("#audio-insert")
    expect(page.locator("#audio-card").is_hidden(), "audio card closes after insert")
    expect("Speaker 2 (0:14)" in page.input_value("#input"), "diarized transcript inserted into chat")

    # Re-attach and save as note
    page.set_input_files(
        "#attach-input",
        [{"name": "q3-standup.wav", "mimeType": "audio/wav", "buffer": wav_bytes}],
    )
    page.wait_for_selector("#audio-card:not([hidden])", timeout=WAIT)
    page.click("#audio-transcribe")
    page.wait_for_selector("#audio-result:not([hidden])", timeout=WAIT)
    page.click("#audio-save-note")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    wait_until(lambda: "Transcript - q3-standup" in page.inner_text("#note-title"), "saved transcript note opens")


def test_coding_active_switch_guard(env) -> None:
    """When a coding agent is active, status shows Coding active and switching models asks before forcing."""
    env.fx.engine("coding")
    page = env.open()
    if not env.phone:
        wait_until(
            lambda: "Coding active" in page.inner_text("#rail-status-text"),
            "sidebar shows Coding active",
        )
    wait_until(lambda: page.locator("#model-btn").is_enabled(), "model switcher enables")
    page.click("#model-btn")
    page.wait_for_selector("#model-menu:not([hidden])", timeout=WAIT)
    page.click("#model-menu .model-opt >> text=Coder")
    page.wait_for_selector("#switch-confirm-dialog[open]", timeout=WAIT)
    expect("inference-engine" in page.inner_text("#switch-confirm-text"), "project name shown in switch guard")
    _no_hscroll(page, "switch-confirm")

    # Cancel keeps current model
    page.click("#switch-confirm-cancel")
    wait_until(lambda: not page.locator("#switch-confirm-dialog").is_visible(), "cancel closes dialog")
    expect("Ornith" in page.inner_text("#model-name"), "model unchanged after cancel")

    # Switch now forces the switch cleanly
    page.click("#model-btn")
    page.wait_for_selector("#model-menu:not([hidden])", timeout=WAIT)
    page.click("#model-menu .model-opt >> text=Coder")
    page.wait_for_selector("#switch-confirm-dialog[open]", timeout=WAIT)
    page.click("#switch-confirm-ok")
    wait_until(lambda: "Coder" in page.inner_text("#model-name"), "model switches to Coder after confirmation")


def _browser_reads_aac(page) -> bool:
    return page.evaluate(
        """async () => typeof AudioDecoder !== 'undefined' && (await AudioDecoder.isConfigSupported(
            {codec: 'mp4a.40.2', sampleRate: 22050, numberOfChannels: 1,
             description: new Uint8Array([0x13, 0x88])})).supported"""
    )


def test_audio_aac_decoded_in_the_browser(env) -> None:
    """An engine that refuses AAC (Linux, no system library): the page decodes the M4A and sends a 16 kHz WAV."""
    page = env.open()
    page.wait_for_selector("#attach-input", state="attached", timeout=WAIT)
    if not _browser_reads_aac(page):
        print("SKIP  audio AAC in the browser: this browser build has no AAC decoder (set TONA_UITEST_CHROMIUM to one)")
        return
    seed = Path(__file__).resolve().parents[2] / "engine" / "testing" / "fuzz" / "seeds" / "audio"
    page.set_input_files(
        "#attach-input",
        [{"name": "voice.m4a", "mimeType": "audio/mp4", "buffer": (seed / "sine_440hz.m4a").read_bytes()}],
    )
    page.wait_for_selector("#audio-card:not([hidden])", timeout=WAIT)
    seen = []
    page.on("request", lambda req: seen.append(req) if "/api/audio/transcriptions" in req.url else None)
    page.click("#audio-transcribe")
    page.wait_for_selector("#audio-result:not([hidden])", timeout=WAIT)
    expect("quarterly forecast" in page.inner_text("#audio-segments"), "transcript shown after the browser conversion")
    expect(len(seen) == 2, f"first the original, then the converted file: {len(seen)} uploads")
    # The fixture engine reads only a 16 kHz mono 16-bit WAV, so the transcript proves the second upload was one.
    _no_hscroll(page, "audio-aac-browser")

    # A file the browser cannot read either: one plain sentence, no stuck spinner.
    page.click("#audio-close")
    page.set_input_files(
        "#attach-input",
        [{"name": "broken.aac", "mimeType": "audio/aac", "buffer": b"\xff\xf1\x50\x80\x01\x1f\xfc" + b"\x00" * 64}],
    )
    page.wait_for_selector("#audio-card:not([hidden])", timeout=WAIT)
    page.click("#audio-transcribe")
    wait_until(lambda: "browser" in page.inner_text("#notice").lower(), "plain sentence names the browser")
    expect(page.locator("#audio-progress").is_hidden(), "no spinner after the failure")


AUDIO = [test_audio_dictation_and_transcript, test_audio_aac_decoded_in_the_browser, test_coding_active_switch_guard]
