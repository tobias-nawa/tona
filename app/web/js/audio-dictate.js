// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Microphone dictation controller for the chat composer and notes editor.
import { audioApi } from "./api.js";
import { MicRecorder, canRecordAudio } from "./audio-wav.js";
import { onLocaleChange, t } from "./i18n.js";

function formatClock(ms) {
  const sec = Math.max(0, Math.floor(ms / 1000));
  const m = Math.floor(sec / 60);
  const s = String(sec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

export function insertAtCursor(el, text) {
  const clean = (text || "").trim();
  if (!el || !clean) {
    return;
  }
  const val = el.value || "";
  const start = typeof el.selectionStart === "number" ? el.selectionStart : val.length;
  const end = typeof el.selectionEnd === "number" ? el.selectionEnd : val.length;
  const before = val.slice(0, start);
  const after = val.slice(end);
  const lead = before.length > 0 && !/\s$/.test(before) ? " " : "";
  const trail = after.length > 0 && !/^\s/.test(after) ? " " : "";
  const inserted = `${lead}${clean}${trail}`;
  el.value = `${before}${inserted}${after}`;
  const pos = before.length + inserted.length;
  el.focus();
  if (typeof el.setSelectionRange === "function") {
    el.setSelectionRange(pos, pos);
  }
  el.dispatchEvent(new Event("input", { bubbles: true }));
}

export class DictationController {
  constructor(opts) {
    const { button, bar, statusEl, stopBtn, cancelBtn, target, onError } = opts;
    this.button = button;
    this.bar = bar;
    this.statusEl = statusEl;
    this.stopBtn = stopBtn;
    this.cancelBtn = cancelBtn;
    this.target = target;
    this.onError = onError;
    this.recorder = new MicRecorder();
    this.state = "idle"; // idle | starting | recording | transcribing
    this.startedAt = 0;
    this.timer = 0;
    this.seq = 0;
    this.abortController = null;
    this.wire();
  }

  wire() {
    if (!this.button) {
      return;
    }
    this.button.disabled = !canRecordAudio();
    this.button.addEventListener("click", () => this.toggle());
    this.stopBtn?.addEventListener("click", () => this.finish());
    this.cancelBtn?.addEventListener("click", () => this.cancel());
    onLocaleChange(() => this.paintAvailability());
  }

  paintAvailability() {
    if (!this.button || canRecordAudio()) {
      return;
    }
    this.button.disabled = true;
    this.button.title = t("audio.mic_unavailable");
  }

  async toggle() {
    if (this.state === "recording") {
      await this.finish();
    } else if (this.state === "idle") {
      await this.begin();
    }
  }

  async begin() {
    if (this.state !== "idle") {
      return;
    }
    const seq = ++this.seq;
    this.abortController?.abort();
    this.abortController = null;
    this.onError?.("");
    this.state = "starting";
    this.paint();
    try {
      await this.recorder.start();
    } catch (err) {
      if (seq === this.seq && this.state === "starting") {
        this.state = "idle";
        this.paint();
        this.onError?.(err.message || t("audio.err_start_recording"));
      }
      return;
    }
    if (seq !== this.seq) {
      this.recorder.cancel();
      return;
    }
    if (this.state !== "starting") {
      this.recorder.cancel();
      return;
    }
    this.state = "recording";
    this.startedAt = Date.now();
    this.paint();
    clearInterval(this.timer);
    this.timer = setInterval(() => this.paintClock(), 250);
  }

  async finish() {
    if (this.state !== "recording") {
      return;
    }
    const seq = ++this.seq;
    this.abortController?.abort();
    const controller = new AbortController();
    this.abortController = controller;
    clearInterval(this.timer);
    this.state = "transcribing";
    this.paint();
    try {
      const file = await this.recorder.stop();
      if (seq !== this.seq) {
        return;
      }
      const res = await audioApi.transcribe(file, { diarize: false, signal: controller.signal });
      if (seq !== this.seq) {
        return;
      }
      const text = (res && res.text) || "";
      if (!text.trim()) {
        this.onError?.(t("audio.no_speech"));
      } else {
        insertAtCursor(this.target, text);
      }
    } catch (err) {
      if (seq !== this.seq || err?.name === "AbortError") {
        return;
      }
      this.onError?.(err.message || t("audio.err_transcribe"));
    } finally {
      if (this.abortController === controller) {
        this.abortController = null;
      }
      if (seq !== this.seq) {
        return;
      }
      this.state = "idle";
      this.paint();
    }
  }

  cancel() {
    this.seq += 1;
    this.abortController?.abort();
    this.abortController = null;
    clearInterval(this.timer);
    this.recorder.cancel();
    this.state = "idle";
    this.paint();
  }

  paintClock() {
    if (this.state === "recording" && this.statusEl) {
      this.statusEl.textContent = t("audio.recording_clock", { time: formatClock(Date.now() - this.startedAt) });
    }
  }

  paint() {
    const rec = this.state === "recording";
    const starting = this.state === "starting";
    const busy = this.state === "transcribing";
    this.button.setAttribute("aria-pressed", String(rec));
    this.button.classList.toggle("is-recording", rec);
    this.button.disabled = starting || busy || !canRecordAudio();
    if (!canRecordAudio()) {
      this.button.title = t("audio.mic_unavailable");
    }
    this.bar.hidden = this.state === "idle" || starting;
    this.bar.dataset.state = this.state;
    if (this.stopBtn) {
      this.stopBtn.hidden = !rec;
    }
    if (this.cancelBtn) {
      this.cancelBtn.hidden = !rec;
    }
    if (rec) {
      this.paintClock();
    } else if (busy && this.statusEl) {
      this.statusEl.textContent = t("chat.transcribing");
    }
  }
}
