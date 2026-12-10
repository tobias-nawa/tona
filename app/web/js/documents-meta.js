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
