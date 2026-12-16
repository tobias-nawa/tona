// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Safe inline document/note Markdown deep-links and deterministic chat citation chips (#639; strict CSP, DOM only).
import { appendAll } from "./dom-append.js";
import { t } from "./i18n.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const DOC_LINK_RE = /^\/api\/documents\/([A-Za-z0-9_-]{1,64})(?:#page=(\d{1,5}))?$/;
const DOC_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;
const NOTE_API_RE = /^\/api\/notes\/page\?(.+)$/;
const NOTE_SCHEME_RE = /^note:(.+)$/;
const MAX_NOTE_PATH = 1024;
const MAX_NOTE_DEPTH = 8;
const MAX_NOTE_SEG = 80;

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) {
    node.className = cls;
  }
  if (text !== undefined) {
    node.textContent = text;
  }
  return node;
}

function svgIcon(paths) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "ic cite-ic");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  for (const d of paths) {
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", d);
    svg.append(path);
  }
  return svg;
}

function docIcon() {
  return svgIcon([
    "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z",
    "M14 2v6h6",
    "M8 13h8",
    "M8 17h5",
  ]);
}

function noteIcon() {
  return svgIcon([
    "M12 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7",
    "M18.375 2.625a2.121 2.121 0 1 1 3 3L12 15l-4 1 1-4z",
  ]);
}

function isValidNoteSegment(seg) {
  if (!seg || seg.length > MAX_NOTE_SEG || seg.includes("..")) {
    return false;
  }
  return !/^[. ]|[. ]$/.test(seg);
}

// safeNotePath validates a local note path (no traversal, control chars, or forbidden separators).
export function safeNotePath(raw) {
  if (typeof raw !== "string" || !raw || raw.length > MAX_NOTE_PATH) {
    return null;
  }
  if (/[\x00-\x1f\x7f\\?#:]/.test(raw) || raw.startsWith("/") || raw.endsWith("/")) {
    return null;
  }
  const segs = raw.split("/");
  if (segs.length === 0 || segs.length > MAX_NOTE_DEPTH) {
    return null;
  }
  return segs.every(isValidNoteSegment) ? segs.join("/") : null;
}

// parseDocLink parses a safe local document link (/api/documents/<id>#page=<n>).
export function parseDocLink(dest) {
  if (typeof dest !== "string") {
    return null;
  }
  const m = DOC_LINK_RE.exec(dest);
  if (!m) {
    return null;
  }
  const page = m[2] ? Math.max(1, Number.parseInt(m[2], 10)) : null;
  return { id: m[1], page };
}

// parseNoteLink parses a safe local note link (/api/notes/page?path=<p> or note:<p>).
export function parseNoteLink(dest) {
  if (typeof dest !== "string" || dest.length > 2048) {
    return null;
  }
  const apiMatch = NOTE_API_RE.exec(dest);
  if (apiMatch) {
    const params = new URLSearchParams(apiMatch[1]);
    return safeNotePath(params.get("path"));
  }
  const schemeMatch = NOTE_SCHEME_RE.exec(dest);
  if (schemeMatch) {
    try {
      return safeNotePath(decodeURIComponent(schemeMatch[1]));
    } catch {
      return null;
    }
  }
  return null;
}

// buildDocLinkChip builds an inline clickable document deep-link button inside Markdown prose.
export function buildDocLinkChip(innerNodes, target, onOpenDocument) {
  const btn = el("button", "doc-link-chip");
  btn.type = "button";
  btn.dataset.docId = target.id;
  if (target.page) {
    btn.dataset.docPage = String(target.page);
  }
  btn.title = target.page ? t("citations.open_doc_page", { page: target.page }) : t("citations.open_doc");
  const label = el("span", "inline-cite-text");
  appendAll(label, innerNodes);
  btn.append(docIcon(), label);
  btn.addEventListener("click", () => onOpenDocument(target.id, target.page));
  return btn;
}

// buildNoteLinkChip builds an inline clickable note deep-link button inside Markdown prose.
export function buildNoteLinkChip(innerNodes, notePath, onOpenNote) {
  const btn = el("button", "note-link-chip");
  btn.type = "button";
  btn.dataset.notePath = notePath;
  btn.title = t("citations.open_note", { path: notePath });
  const label = el("span", "inline-cite-text");
  appendAll(label, innerNodes);
  btn.append(noteIcon(), label);
  btn.addEventListener("click", () => onOpenNote(notePath));
  return btn;
}

function buildDocCitationChip(c, onOpenDocument) {
  if (!DOC_ID_RE.test(c.id || "")) {
    return null;
  }
  const page = Number.isInteger(c.page) && c.page > 0 ? c.page : null;
  const title = (c.title || c.id).trim();
  const btn = el("button", "cite-chip cite-doc");
  btn.type = "button";
  btn.dataset.citeKind = "document";
  btn.dataset.docId = c.id;
  if (page) {
    btn.dataset.docPage = String(page);
  }
  const pageText = page ? t("citations.page_short", { page }) : "";
  btn.title = page ? `${title} · ${pageText}` : title;
  btn.append(docIcon(), el("span", "cite-title", title));
  if (page) {
    const sep = el("span", "cite-sep", "·");
    sep.setAttribute("aria-hidden", "true");
    btn.append(sep, el("span", "cite-page", pageText));
  }
  btn.addEventListener("click", () => onOpenDocument?.(c.id, page));
  return btn;
}

function buildNoteCitationChip(c, onOpenNote) {
  const path = safeNotePath(c.id || "");
  if (!path) {
    return null;
  }
  const label = (c.title || path).trim();
  const btn = el("button", "cite-chip cite-note");
  btn.type = "button";
  btn.dataset.citeKind = "note";
  btn.dataset.notePath = path;
  btn.title = t("citations.open_note", { path });
  btn.append(noteIcon(), el("span", "cite-title", label));
  btn.addEventListener("click", () => onOpenNote?.(path));
  return btn;
}

// renderCitations builds a calm horizontal-wrap strip of clickable document and note chips below an assistant message.
export function renderCitations(citations, { onOpenDocument, onOpenNote } = {}) {
  const wrap = el("div", "chat-citations");
  wrap.setAttribute("aria-label", t("citations.aria"));
  let count = 0;
  for (const c of citations || []) {
    let chip = null;
    if (c.kind === "document") {
      chip = buildDocCitationChip(c, onOpenDocument);
    } else if (c.kind === "note") {
      chip = buildNoteCitationChip(c, onOpenNote);
    }
    if (chip) {
      wrap.append(chip);
      count++;
    }
  }
  return count > 0 ? wrap : null;
}
