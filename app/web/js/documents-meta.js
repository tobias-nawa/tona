// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared DOM/SVG helpers, folder-tree builder, line items table, and cited-page focus for Documents.
import { t } from "./i18n.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);

export function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

export function svgIcon(paths, cls = "ic ic-sm") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", cls);
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  for (const d of paths) {
    const p = document.createElementNS(SVG_NS, "path");
    p.setAttribute("d", d);
    svg.append(p);
  }
  return svg;
}

export const FOLDER_ICON = ["M2.5 4.5a1.5 1.5 0 0 1 1.5-1.5h3l1.5 1.5H12a1.5 1.5 0 0 1 1.5 1.5v6a1.5 1.5 0 0 1-1.5 1.5H4a1.5 1.5 0 0 1-1.5-1.5v-7.5Z"];
export const CHEVRON_ICON = ["M4 6l4 4 4-4"];

export function formatFolderLabel(folder) {
  return folder ? folder.replaceAll("/", " / ") : t("docs.unsorted");
}

export function docNeedsAttention(d) {
  if (!d) return false;
  if (d.state === "failed" || d.duplicate_of || d.version_of || d.line_sum_error) return true;
  if ((d.uncertain || []).includes("ocr")) return true;
  const ocr = (d.ocr_status || "").toLowerCase();
  return Boolean(ocr) && !ocr.includes("completed");
}

// Stored reasons for a missing document reader: documents.ReaderNotRunning (Go) and the text older versions stored.
// Both are shown as one localized sentence.
const READER_NOT_RUNNING = new Set([
  "the document reader is not running",
  "document reader (tona-parse) is not available",
]);

// docAttentionReason names, in short plain words, why a failed or scanned document needs attention; the card and the
// detail banner both show it. Duplicates, versions, and sum mismatches already name themselves.
export function docAttentionReason(d) {
  if (!d) return "";
  if (d.state === "failed") {
    if (READER_NOT_RUNNING.has(d.error_reason)) return t("docs.reason_reader_down");
    return d.error_reason || t("docs.read_failed");
  }
  const ocr = (d.ocr_status || "").trim().toLowerCase();
  if (!ocr || ocr.includes("completed")) return "";
  return ocr.includes("not loaded") ? t("docs.reason_needs_vision") : t("docs.ocr_scan_pending");
}

export function buildFolderTreeData(folders, folderCounts) {
  const root = { name: "", path: "", children: new Map(), count: 0 };
  for (const full of folders || []) {
    const parts = full.split("/").filter(Boolean);
    let node = root;
    let acc = "";
    for (const part of parts) {
      acc = acc ? `${acc}/${part}` : part;
      if (!node.children.has(part)) {
        node.children.set(part, {
          name: part,
          path: acc,
          children: new Map(),
          count: Number(folderCounts?.[acc] || 0),
        });
      }
      node = node.children.get(part);
    }
  }
  return root;
}

export function renderLineItems(doc) {
  const errEl = $("doc-line-sum-err");
  if (errEl) {
    errEl.textContent = doc.line_sum_error || "";
    errEl.hidden = !doc.line_sum_error;
  }
  const box = $("doc-line-items");
  if (!box) return false;
  const items = doc.line_items || [];
  if (!items.length) {
    box.replaceChildren();
    box.hidden = true;
    return false;
  }
  box.hidden = false;
  box.replaceChildren();
  const head = el("div", "doc-lines-head");
  const label = el("span", "", t("docs.line_items_count", { count: items.length }));
  const badge = el("span", doc.line_sum_error ? "doc-sum-err" : "doc-sum-ok", t(doc.line_sum_error ? "docs.sum_mismatch" : "docs.sum_verified"));
  head.append(label, badge);
  box.append(head, buildLineItemsTable(items));
  return true;
}

function buildLineItemsTable(items) {
  const tbl = el("table", "doc-lines-table");
  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  for (const [key, cls] of [["docs.col_description", ""], ["docs.col_region", ""], ["docs.field_amount", "num"], ["docs.col_page", "num"]]) {
    hr.append(el("th", cls, t(key)));
  }
  thead.append(hr);
  const tbody = document.createElement("tbody");
  for (const it of items.slice(0, 100)) {
    const tr = document.createElement("tr");
    const desc = [it.service, it.cost_type].filter(Boolean).join(" · ") || t("docs.item_fallback");
    const amt = `${Number(it.amount || 0).toFixed(2)} ${it.currency || ""}`.trim();
    for (const [val, cls] of [[desc, ""], [it.region || "", ""], [amt, "num"], [t("docs.page_short", { page: it.page || 1 }), "num"]]) {
      tr.append(el("td", cls, val));
    }
    tbody.append(tr);
  }
  tbl.append(thead, tbody);
  return tbl;
}

export function buildRowRightCue(d, amt) {
  if (d.duplicate_of) return el("span", "doc-row-meta-right is-accent", t("docs.badge_duplicate"));
  if (d.version_of) return el("span", "doc-row-meta-right is-accent", t("docs.possible_version"));
  if (d.state === "failed") return el("span", "doc-row-meta-right is-danger", t("docs.badge_failed"));
  if (d.line_sum_error) return el("span", "doc-row-meta-right is-accent", t("docs.sum_mismatch"));
  if (docNeedsAttention(d)) return el("span", "doc-row-meta-right is-accent", t("docs.needs_attention"));
  if (d.deadline) {
    const days = Math.floor((Date.parse(`${d.deadline}T00:00:00Z`) - Date.now()) / 86400000);
    const cls = days < 0 ? "doc-row-meta-right mono is-danger" : days <= 14 ? "doc-row-meta-right mono is-accent" : "doc-row-meta-right mono";
    return el("span", cls, t("docs.due_date", { date: d.deadline }));
  }
  if (d.doc_date && amt) return el("span", "doc-row-meta-right mono", d.doc_date);
  return null;
}

// focusCitedPage scrolls the cited document page card into view inside the Documents detail pane (#639).
export function focusCitedPage(box, page) {
  if (!box || !page) return;
  const target = box.querySelector(`.doc-page[data-page="${Number(page)}"]`) || box.querySelector(".doc-page");
  if (!target || typeof target.scrollIntoView !== "function") return;
  const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
  target.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "nearest" });
}

export function buildDocMoreRow(remaining, onMore) {
  const li = el("li", "doc-row-more");
  const btn = el("button", "ghost sm", t("common.show_more_count", { remaining }));
  btn.type = "button";
  btn.addEventListener("click", onMore);
  li.append(btn);
  return li;
}

export function buildFolderTreeRow(child, opts) {
  const { hasKids, isExp, isCurrent, onToggle, onOpen, onDrop } = opts;
  const row = el("div", "doc-folder-row");
  if (hasKids) {
    const chev = el("button", "doc-chev-btn");
    chev.type = "button";
    chev.dataset.folderToggle = child.path;
    chev.setAttribute("aria-expanded", String(isExp));
    chev.setAttribute("aria-label", t(isExp ? "docs.collapse_folder" : "docs.expand_folder", { name: child.name }));
    chev.append(svgIcon(CHEVRON_ICON, "ic ic-xs"));
    chev.addEventListener("click", () => onToggle(child.path));
    row.append(chev);
  } else {
    const spacer = el("span", "doc-chev-spacer");
    spacer.setAttribute("aria-hidden", "true");
    row.append(spacer);
  }
  const btn = el("button", "doc-tree-btn doc-folder-btn");
  btn.type = "button";
  btn.dataset.folderPath = child.path;
  btn.setAttribute("aria-current", isCurrent ? "true" : "false");
  btn.append(svgIcon(FOLDER_ICON), el("span", "doc-tree-name", child.name), el("span", "doc-tree-count", String(child.count)));
  btn.addEventListener("click", () => onOpen(child.path));
  row.addEventListener("dragover", (ev) => {
    if (ev.dataTransfer?.types.includes("text/tona-doc-id")) { ev.preventDefault(); row.classList.add("is-drop-target"); }
  });
  row.addEventListener("dragleave", () => row.classList.remove("is-drop-target"));
  row.addEventListener("drop", (ev) => {
    ev.preventDefault();
    row.classList.remove("is-drop-target");
    const docId = ev.dataTransfer?.getData("text/tona-doc-id");
    if (docId) onDrop(docId, child.path);
  });
  row.append(btn);
  return row;
}

function buildDocRowMeta(d, amt, view, folder) {
  const meta = el("div", "doc-row-meta");
  const left = el("span", "doc-row-meta-left");
  const parts = [];
  if (d.folder && (view !== "folder" || d.folder !== folder)) parts.push(el("span", "doc-meta-folder", formatFolderLabel(d.folder)));
  if (d.sender) parts.push(el("span", "", d.sender));
  parts.forEach((node, idx) => {
    if (idx > 0) left.append(el("span", "doc-meta-sep", "·"));
    left.append(node);
  });
  meta.append(left);
  const right = buildRowRightCue(d, amt);
  if (right) meta.append(right);
  return meta;
}

function buildDocRowReason(d) {
  if (d.duplicate_of || d.version_of) return null;
  const reason = docAttentionReason(d);
  if (!reason) return null;
  const node = el("div", `doc-row-reason${d.state === "failed" ? " is-danger" : ""}`, reason);
  node.title = reason;
  return node;
}

export function buildDocRow(d, opts) {
  const { selectedId, view, folder, onOpen } = opts;
  const li = el("li", "doc-row");
  li.draggable = true;
  li.tabIndex = 0;
  li.setAttribute("role", "button");
  li.dataset.docId = d.id;
  li.setAttribute("aria-current", selectedId === d.id ? "true" : "false");
  li.addEventListener("dragstart", (ev) => {
    ev.dataTransfer?.setData("text/tona-doc-id", d.id);
    li.classList.add("is-dragging");
  });
  li.addEventListener("dragend", () => li.classList.remove("is-dragging"));
  li.addEventListener("click", () => onOpen(d.id));
  li.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      onOpen(d.id);
    }
  });
  const top = el("div", "doc-row-top");
  top.append(el("span", "doc-row-title", d.title || d.orig_name));
  const amt = d.amount ? `${d.amount} ${d.currency || ""}`.trim() : "";
  top.append(el("span", "doc-row-right", amt || d.doc_date || ""));
  li.append(top, buildDocRowMeta(d, amt, view, folder));
  const reason = buildDocRowReason(d);
  if (reason) li.append(reason);
  return li;
}

// renderSearchLimit says so when search holds only the start of a very long file (the index caps one source).
export function renderSearchLimit(d) {
  const note = $("doc-search-limit");
  const bytes = Number(d.search_limit_bytes || 0);
  note.hidden = bytes <= 0;
  note.textContent = bytes > 0 ? t("docs.search_limit", { size: `${(bytes / 1e6).toFixed(1)} MB` }) : "";
}

// The OCR note under the attention banner; when no other banner shows, the banner carries the scan reason instead.
export function renderOcrStatus(d, box, textEl, retryActs) {
  const ocrEl = $("doc-ocr-status");
  const st = (d.ocr_status || "").trim();
  if (!st) {
    ocrEl.textContent = "";
    ocrEl.hidden = true;
    return;
  }
  if (st.toLowerCase().includes("completed")) {
    ocrEl.textContent = t("docs.ocr_completed");
    ocrEl.hidden = false;
    return;
  }
  ocrEl.textContent = t("docs.ocr_retry_hint", { status: st });
  ocrEl.hidden = false;
  if (box.hidden) {
    textEl.textContent = docAttentionReason(d);
    retryActs.hidden = false;
    box.hidden = false;
    // The banner already names the reason and offers Try again; a second note would repeat both.
    ocrEl.hidden = true;
  }
}
