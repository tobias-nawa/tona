// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Audio recording transcription card: drop/attach audio, optional speaker identification, timestamped transcript,
// and Insert into chat / Save as note actions (strict CSP, DOM nodes only).
import { audioApi, notesApi } from "./api.js";
import { insertAtCursor } from "./audio-dictate.js";
import { t } from "./i18n.js";

const $ = (id) => document.getElementById(id);
const AUDIO_EXTS = /\.(wav|mp3|m4a|aac|aiff|aif|caf|ogg|opus|flac|mp4|webm)$/i;
const MAX_AUDIO_BYTES = 256 * 1024 * 1024;

export function isAudioFile(file) {
  if (!file) {
    return false;
  }
  const mime = (file.type || "").toLowerCase();
  return mime.startsWith("audio/") || mime === "video/mp4" || mime === "video/webm" || AUDIO_EXTS.test(file.name || "");
}

export function formatTimestamp(sec) {
  const total = Math.max(0, Math.floor(Number(sec) || 0));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = String(total % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

function formatSize(n) {
  if (!n || n <= 0) {
    return "";
  }
  if (n < 1024 * 1024) {
    return `${Math.max(1, Math.round(n / 1024))} KB`;
  }
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function noteTitleFrom(filename) {
  const prefix = t("audio.transcript_prefix");
  const base = (filename || prefix).replace(/\.[^.]+$/, "").replace(/[^a-zA-Z0-9 _.,()'-]+/g, " ").trim();
  const clean = base || prefix;
  return `${prefix} - ${clean}`.slice(0, 76);
}

export function formatTranscriptText(data) {
  const segs = Array.isArray(data?.segments) ? data.segments : [];
  if (segs.length === 0) {
    return (data?.text || "").trim();
  }
  const hasSpeakers = segs.some((s) => s.speaker);
  if (!hasSpeakers) {
    return (data?.text || segs.map((s) => (s.text || "").trim()).join(" ")).trim();
  }
  return segs
    .map((s) => {
      const who = s.speaker ? `${s.speaker} (${formatTimestamp(s.start)})` : formatTimestamp(s.start);
      return `${who}: ${(s.text || "").trim()}`;
    })
    .join("\n");
}

function formatTranscriptMarkdown(filename, data) {
  const title = noteTitleFrom(filename);
  const segs = Array.isArray(data?.segments) ? data.segments : [];
  const lines = [`# ${title}`, ""];
  if (segs.length > 0) {
    for (const s of segs) {
      const ts = formatTimestamp(s.start);
      const prefix = s.speaker ? `**${s.speaker}** (${ts}): ` : `(${ts}) `;
      lines.push(`- ${prefix}${(s.text || "").trim()}`);
    }
  } else {
    lines.push((data?.text || "").trim());
  }
  return lines.join("\n") + "\n";
}

export class AudioTranscriptPanel {
  constructor({ onInsertChat, onSavedNote, onError }) {
    this.onInsertChat = onInsertChat;
    this.onSavedNote = onSavedNote;
    this.onError = onError;
    this.file = null;
    this.result = null;
    this.diarize = false;
    this.busy = false;
    this.activeIdx = -1;
    this.runSeq = 0;
    this.card = $("audio-card");
    this.wire();
  }

  wire() {
    $("audio-close").addEventListener("click", () => this.clear());
    $("audio-diarize").addEventListener("click", () => this.toggleDiarize());
    $("audio-transcribe").addEventListener("click", () => this.run());
    $("audio-insert").addEventListener("click", () => this.insertChat());
    $("audio-save-note").addEventListener("click", () => this.saveNote());
  }

  openFile(file) {
    if (!file || file.size <= 0 || file.size > MAX_AUDIO_BYTES) {
      this.onError?.(t("audio.file_size_error", { name: file?.name || t("audio.default_file_name") }));
      return;
    }
    this.runSeq += 1;
    this.file = file;
    this.result = null;
    this.busy = false;
    this.activeIdx = -1;
    this.onError?.("");
    this.render();
  }

  toggleDiarize() {
    if (this.busy) {
      return;
    }
    this.diarize = !this.diarize;
    $("audio-diarize").setAttribute("aria-checked", String(this.diarize));
  }

  async run() {
    if (!this.file || this.busy) {
      return;
    }
    const seq = ++this.runSeq;
    const file = this.file;
    this.busy = true;
    this.onError?.("");
    this.abort?.abort();
    const controller = new AbortController();
    this.abort = controller;
    this.render();
    try {
      const result = await audioApi.transcribe(file, {
        diarize: this.diarize,
        signal: controller.signal,
        onProgress: (done) => this.showProgress(file, done),
      });
      if (seq !== this.runSeq || this.file !== file) {
        return;
      }
      this.result = result;
    } catch (err) {
      if (seq !== this.runSeq || this.file !== file) {
        return;
      }
      this.onError?.(err.message || t("audio.err_transcribe"));
    } finally {
      if (seq === this.runSeq && this.file === file) {
        this.busy = false;
        this.render();
      }
    }
  }

  // Shows how far the browser got while it reads a recording the engine could not (AAC on Linux).
  showProgress(file, done) {
    if (this.file !== file || !this.busy) {
      return;
    }
    $("audio-progress-text").textContent = t("audio.browser_decoding", { name: file.name, percent: Math.round(done * 100) });
  }

  insertChat() {
    if (!this.result) {
      return;
    }
    const text = formatTranscriptText(this.result);
    if (this.onInsertChat) {
      this.onInsertChat(text);
    } else {
      insertAtCursor($("input"), text);
    }
    this.clear();
  }

  async saveNote() {
    if (!this.result || !this.file) {
      return;
    }
    const seq = this.runSeq;
    const file = this.file;
    const btn = $("audio-save-note");
    btn.disabled = true;
    try {
      const title = noteTitleFrom(file.name);
      const md = formatTranscriptMarkdown(file.name, this.result);
      let page;
      try {
        page = await notesApi.create("", title, md);
      } catch (err) {
        if (err?.status !== 409) throw err;
        // Same name already exists: retry once with a time suffix, as chat-actions.js saveChatNote does.
        const stamp = new Date().toISOString().slice(11, 19).replaceAll(":", "");
        page = await notesApi.create("", `${title} ${stamp}`, md);
      }
      if (seq === this.runSeq && this.file === file) {
        this.onSavedNote?.(page.path);
      }
    } catch (err) {
      if (seq === this.runSeq && this.file === file) {
        this.onError?.(err.message || t("audio.err_save_note"));
      }
    } finally {
      btn.disabled = false;
    }
  }

  clear() {
    this.abort?.abort();
    this.runSeq += 1;
    this.file = null;
    this.result = null;
    this.busy = false;
    this.activeIdx = -1;
    this.render();
  }

  render() {
    this.card.hidden = !this.file;
    if (!this.file) {
      return;
    }
    $("audio-name").textContent = this.file.name;
    $("audio-meta").textContent = formatSize(this.file.size);
    $("audio-diarize").setAttribute("aria-checked", String(this.diarize));
    $("audio-setup").hidden = Boolean(this.result) || this.busy;
    $("audio-progress").hidden = !this.busy;
    $("audio-result").hidden = !this.result;
    if (this.busy) {
      $("audio-progress-text").textContent = t("audio.transcribing_file", { name: this.file.name });
    }
    if (this.result) {
      this.renderSegments();
    }
  }

  renderSegments() {
    const list = $("audio-segments");
    const segs = Array.isArray(this.result?.segments) ? this.result.segments : [];
    if (segs.length === 0) {
      const p = document.createElement("p");
      p.className = "audio-plain";
      p.textContent = (this.result?.text || "").trim();
      list.replaceChildren(p);
      return;
    }
    const rows = segs.map((seg, i) => {
      const row = document.createElement("div");
      row.className = i === this.activeIdx ? "audio-seg hit" : "audio-seg";
      const head = document.createElement("div");
      head.className = "audio-seg-head";
      if (seg.speaker) {
        const who = document.createElement("span");
        who.className = "audio-speaker";
        who.textContent = seg.speaker;
        head.append(who);
      }
      const ts = document.createElement("button");
      ts.type = "button";
      ts.className = "t";
      ts.textContent = formatTimestamp(seg.start);
      ts.addEventListener("click", () => {
        this.activeIdx = i;
        this.renderSegments();
      });
      head.append(ts);
      const txt = document.createElement("p");
      txt.className = "audio-seg-text";
      txt.textContent = (seg.text || "").trim();
      row.append(head, txt);
      return row;
    });
    list.replaceChildren(...rows);
  }
}
