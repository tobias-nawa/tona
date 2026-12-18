// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Image paste (Ctrl+V), file drag-and-drop, audio handoff, PDF/document/spreadsheet uploads, and attachment chips (strict CSP, DOM only).
import { sourcesApi } from "./api.js";
import { isAudioFile } from "./audio-transcript.js";
import { attachDropZone } from "./drop-overlay.js";
import { t } from "./i18n.js";
import { attachScopeButton } from "./scope.js";

const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";
const MAX_FILES = 4;
const MAX_IMAGE_BYTES = 8 * 1024 * 1024;
const MAX_TEXT_BYTES = 64 * 1024;
const MAX_SOURCE_BYTES = 50 * 1024 * 1024;
const IMAGE_MIMES = new Set(["image/png", "image/jpeg", "image/gif", "image/webp"]);
const SHEET_EXTS = /\.(xlsx|xlsm|ods|csv|tsv)$/i;
const SHEET_MIMES = new Set([
  "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
  "application/vnd.ms-excel.sheet.macroenabled.12",
  "application/vnd.oasis.opendocument.spreadsheet",
  "text/csv",
  "text/tab-separated-values",
]);
const DOC_EXTS = /\.(pdf|docx|odt|pptx|odp|rtf|eml|epub)$/i;
const DOC_MIMES = new Set([
  "application/pdf",
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  "application/vnd.oasis.opendocument.text",
  "application/vnd.openxmlformats-officedocument.presentationml.presentation",
  "application/vnd.oasis.opendocument.presentation",
  "application/rtf",
  "text/rtf",
  "message/rfc822",
  "application/epub+zip",
]);
const ARCHIVE_EXTS = /\.(zip|tar|tgz|gz|bz2|xz|7z|rar)$/i;
const TEXT_EXTS = /\.(txt|md|markdown|json|jsonl|ya?ml|toml|ini|conf|xml|ics|vcf|log|go|rs|py|jsx?|tsx?|c|h|cpp|hpp|sh|sql|java|cs|html?|css|rb|php|kt|swift|vue|proto|ps1|tex|cmake)$/i;
const TEXT_NAMES = /^(makefile|dockerfile|cmakelists\.txt|justfile|gemfile|rakefile|procfile)$/i;

function makeIcon(paths, cls = "ic ic-xs") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", cls);
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  for (const [tag, attrs] of paths) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, v);
    }
    svg.append(node);
  }
  return svg;
}

function kindIcon(kind) {
  if (kind === "image") {
    return makeIcon([
      ["rect", { x: "3", y: "3", width: "18", height: "18", rx: "2" }],
      ["circle", { cx: "8.5", cy: "8.5", r: "1.5" }],
      ["path", { d: "m21 15-5-5L5 21" }],
    ]);
  }
  if (kind === "spreadsheet") {
    return makeIcon([
      ["rect", { x: "3", y: "3", width: "18", height: "18", rx: "2" }],
      ["path", { d: "M3 9h18M3 15h18M9 3v18" }],
    ]);
  }
  if (kind === "document") {
    return makeIcon([
      ["path", { d: "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" }],
      ["path", { d: "M14 2v6h6" }],
      ["path", { d: "M8 13h8M8 17h5" }],
    ]);
  }
  return makeIcon([
    ["path", { d: "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" }],
    ["path", { d: "M14 2v6h6" }],
  ]);
}

function closeIcon() {
  return makeIcon([["path", { d: "M18 6 6 18M6 6l12 12" }]]);
}

function formatBytes(n) {
  if (!n || n <= 0) {
    return "";
  }
  if (n < 1024) {
    return `${n} B`;
  }
  if (n < 1024 * 1024) {
    return `${Math.round(n / 1024)} KB`;
  }
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function readDataURL(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error(t("attach.err_read", { name: file.name || t("attach.default_image") })));
    reader.readAsDataURL(file);
  });
}

async function readImageFile(file, mime) {
  if (file.size === 0 || file.size > MAX_IMAGE_BYTES) {
    throw new Error(t("attach.err_image_size", { name: file.name || t("attach.default_image_cap") }));
  }
  const data_url = await readDataURL(file);
  const ext = mime.split("/")[1] || "png";
  return { name: file.name || `pasted-image.${ext}`, kind: "image", mime, size: file.size, data_url };
}

async function readTextFile(file, mime) {
  if (file.size === 0 || file.size > MAX_TEXT_BYTES) {
    throw new Error(t("attach.err_text_size", { name: file.name || t("attach.default_file") }));
  }
  // file.text() replaces invalid bytes with U+FFFD and would store corrupted text; a fatal decoder refuses instead.
  let text;
  try {
    text = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
  } catch {
    text = null;
  }
  if (text === null || text.includes("\0")) {
    throw new Error(t("attach.err_not_utf8", { name: file.name || t("attach.default_file") }));
  }
  if (new TextEncoder().encode(text).length > MAX_TEXT_BYTES) {
    throw new Error(t("attach.err_text_size", { name: file.name || t("attach.default_file") }));
  }
  return { name: file.name || "attachment.txt", kind: "text", mime: mime || "text/plain", size: file.size, text };
}

function readSourceFile(file, mime, kind) {
  if (file.size === 0 || file.size > MAX_SOURCE_BYTES) {
    throw new Error(t("attach.err_source_size", { name: file.name || t("attach.default_file") }));
  }
  return {
    name: file.name || "attachment",
    kind,
    mime: mime || "application/octet-stream",
    size: file.size,
    pendingFile: file,
  };
}

function wireAttachment(att) {
  const base = att.scope === "local"
    ? { name: att.name, kind: att.kind, mime: att.mime, scope: "local" }
    : { name: att.name, kind: att.kind, mime: att.mime };
  if (att.kind === "image") {
    return { ...base, data_url: att.data_url };
  }
  if (att.kind === "spreadsheet" || att.kind === "document") {
    return { ...base, source_id: att.source_id };
  }
  return { ...base, text: att.text };
}

// uploadPendingAttachments uploads staged source files atomically with their chosen scope/scopeOwner on send.
export async function uploadPendingAttachments(attachments, chatId, upload = sourcesApi.upload) {
  const wire = [];
  for (let i = 0; i < attachments.length; i++) {
    const att = attachments[i];
    if (!att?.pendingFile) {
      wire.push(wireAttachment(att));
      continue;
    }
    const opts = att.scope === "local" && chatId ? { scope: "local", scopeOwner: chatId } : {};
    const src = await upload(att.pendingFile, opts);
    const uploaded = {
      name: src.name || att.name || "attachment",
      kind: att.kind,
      mime: att.mime || "application/octet-stream",
      size: src.size || att.size,
      source_id: src.id,
    };
    if (att.scope === "local") {
      uploaded.scope = "local";
    }
    attachments[i] = uploaded;
    wire.push(wireAttachment(uploaded));
  }
  return wire;
}

function isTextAttachment(name, mime) {
  return mime.startsWith("text/") || mime === "application/json" || TEXT_EXTS.test(name) || TEXT_NAMES.test(name);
}

function isDocAttachment(name, mime) {
  return DOC_EXTS.test(name) || DOC_MIMES.has(mime) || ARCHIVE_EXTS.test(name);
}

async function readAttachment(file) {
  const mime = (file.type || "").toLowerCase();
  const name = file.name || "";
  if (IMAGE_MIMES.has(mime)) {
    return readImageFile(file, mime);
  }
  if (SHEET_EXTS.test(name) || SHEET_MIMES.has(mime)) {
    return readSourceFile(file, mime, "spreadsheet");
  }
  if (isDocAttachment(name, mime)) {
    return readSourceFile(file, mime, "document");
  }
  if (isTextAttachment(name, mime)) {
    if (file.size > MAX_TEXT_BYTES) {
      return readSourceFile(file, mime, "document");
    }
    return readTextFile(file, mime);
  }
  throw new Error(t("attach.err_unsupported", { kind: name || mime || t("common.unknown") }));
}

export function renderSentChips(attachments, onToggleScope = null) {
  const wrap = document.createElement("div");
  wrap.className = "msg-chips";
  attachments.forEach((att, attIdx) => {
    const isLocal = att.scope === "local";
    const hasSource = Boolean(att.source_id);
    const chip = document.createElement("span");
    chip.className = `attach-chip sent${isLocal ? " is-local" : ""}${hasSource ? " attach-link" : ""}`;
    if (hasSource) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "attach-dl-btn";
      const dlLabel = t("attach.download_name", { name: att.name });
      btn.title = dlLabel;
      btn.setAttribute("aria-label", dlLabel);
      btn.addEventListener("click", () => sourcesApi.download(att.source_id, att.name).catch(() => null));
      const name = document.createElement("span");
      name.className = "attach-name";
      name.textContent = att.name;
      btn.append(kindIcon(att.kind), name);
      chip.append(btn);
    } else {
      chip.append(kindIcon(att.kind));
      const name = document.createElement("span");
      name.className = "attach-name";
      name.textContent = att.name;
      chip.append(name);
    }
    if (onToggleScope) {
      chip.append(attachScopeButton(att.scope || "", (next) => onToggleScope(attIdx, next)));
    }
    wrap.append(chip);
  });
  return wrap;
}

export class ComposerAttachments {
  constructor({ onChange, onError, onAudioFile }) {
    this.onChange = onChange;
    this.onError = onError;
    this.onAudioFile = onAudioFile;
    this.items = [];
    this.parked = new Map(); // chat id -> files added but not sent, kept while another chat is open
    this.chips = $("attach-chips");
    this.compose = $("compose");
    this.input = $("attach-input");
    this.wire();
  }

  wire() {
    $("attach-btn").addEventListener("click", () => this.input.click());
    this.input.addEventListener("change", () => {
      const files = [...(this.input.files || [])];
      this.input.value = "";
      this.addFiles(files);
    });
    $("input").addEventListener("paste", (ev) => this.onPaste(ev));
    const zone = this.compose.closest(".chat") || this.compose;
    attachDropZone(zone, {
      title: () => t("attach.drop_title"),
      subtitle: () => t("attach.drop_subtitle"),
      onDrop: (files) => this.addFiles(files),
      onActiveChange: (on) => this.compose.classList.toggle("drop-active", on),
    });
  }

  onPaste(ev) {
    const items = [...(ev.clipboardData?.items || [])];
    const imgs = items.filter((it) => it.kind === "file" && IMAGE_MIMES.has((it.type || "").toLowerCase()));
    if (imgs.length === 0) {
      return;
    }
    ev.preventDefault();
    const files = imgs.map((it) => it.getAsFile()).filter(Boolean);
    this.addFiles(files);
  }

  async addFiles(files) {
    for (const file of files) {
      if (isAudioFile(file) && this.onAudioFile) {
        this.onAudioFile(file);
        continue;
      }
      if (this.items.length >= MAX_FILES) {
        this.onError?.(t("attach.err_max_files", { max: MAX_FILES }));
        break;
      }
      try {
        this.items.push(await readAttachment(file));
      } catch (err) {
        this.onError?.(err.message);
      }
    }
    this.render();
  }

  hasItems() {
    return this.items.length > 0;
  }

  take() {
    const out = this.items.map(({ name, kind, mime, size, data_url, text, source_id, pendingFile, scope }) => {
      const base = scope === "local" ? { name, kind, mime, size, scope } : { name, kind, mime, size };
      if (kind === "image") {
        return { ...base, data_url };
      }
      if (kind === "spreadsheet" || kind === "document") {
        return pendingFile ? { ...base, pendingFile } : { ...base, source_id };
      }
      return { ...base, text };
    });
    this.items = [];
    this.render();
    return out;
  }

  // switchChat parks the files under the chat they were added in and brings back those of the chat shown next; a new
  // chat (id null) starts clean. Untouched when there is nothing to move: take() redraws the composer, and measuring
  // its height while another view hides the chat would collapse the input.
  switchChat(fromId, toId) {
    if (this.hasItems()) {
      const left = this.take();
      if (fromId !== null) this.parked.set(fromId, left);
    }
    const back = toId === null ? [] : this.parked.get(toId) || [];
    this.parked.delete(toId);
    this.restore(back);
  }

  clear() {
    this.items = [];
    this.render();
  }

  restore(items) {
    if (!items?.length) {
      return;
    }
    this.items = [...this.items, ...items].slice(0, MAX_FILES);
    this.render();
  }

  render() {
    this.chips.hidden = this.items.length === 0;
    const nodes = this.items.map((att, idx) => {
      const isLocal = att.scope === "local";
      const chip = document.createElement("span");
      chip.className = isLocal ? "attach-chip is-local" : "attach-chip";
      chip.append(kindIcon(att.kind));
      const name = document.createElement("span");
      name.className = "attach-name";
      name.textContent = att.name;
      name.title = att.name;
      const size = document.createElement("span");
      size.className = "attach-size";
      size.textContent = formatBytes(att.size);
      const lock = attachScopeButton(att.scope || "", (next) => {
        att.scope = next;
        return true;
      });
      const rm = document.createElement("button");
      rm.type = "button";
      rm.className = "attach-remove";
      const rmLabel = t("attach.remove_name", { name: att.name });
      rm.setAttribute("aria-label", rmLabel);
      rm.title = rmLabel;
      rm.append(closeIcon());
      rm.addEventListener("click", () => {
        this.items.splice(idx, 1);
        this.render();
      });
      chip.append(name, size, lock, rm);
      return chip;
    });
    this.chips.replaceChildren(...nodes);
    this.onChange?.();
  }
}
