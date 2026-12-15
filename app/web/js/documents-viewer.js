// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Visual Page-1 Preview card and full-viewport Built-In Document Viewer (PDF pages, images, and formatted reader).
// Strict CSP: zero inline styles, zero innerHTML; all DOM nodes built with createElement and textContent.
import { docsApi } from "./api.js";
import { setModalActive, trapFocusKeydown } from "./dialogs.js";
import { el, formatFolderLabel } from "./documents-meta.js";
import { onLocaleChange, t } from "./i18n.js";

const $ = (id) => document.getElementById(id);
const ZOOM_STEPS = [75, 100, 125, 150, 175, 200];
const IMAGE_EXTS = new Set(["png", "jpg", "jpeg", "webp"]);
const KV_RE = /^([A-Za-z][A-Za-z0-9 _-]{1,24}):\s+(.+)$/;
const HEADING_STRIP_RE = new RegExp("^#+\\s*");
const HEADING_MATCH_RE = new RegExp("^(#{1,3})\\s+(.+)$");

export class DocumentsViewer {
  constructor(cb) {
    this.cb = cb; // { onNotice(msg) }
    this.doc = null;
    this.version = null;
    this.page = 1;
    this.zoom = 100;
    this.mode = "reader"; // "pdf" | "image" | "reader"
    this.returnFocus = null;
    this.wire();
    onLocaleChange(() => this.isOpen() && this.renderViewer());
  }

  wire() {
    $("doc-vw-close")?.addEventListener("click", () => this.close());
    $("doc-viewer-modal")?.addEventListener("click", (ev) => {
      if (ev.target === $("doc-viewer-modal")) this.close();
    });
    $("doc-vw-prev")?.addEventListener("click", () => this.stepPage(-1));
    $("doc-vw-next")?.addEventListener("click", () => this.stepPage(1));
    $("doc-vw-zoom-out")?.addEventListener("click", () => this.stepZoom(-1));
    $("doc-vw-zoom-in")?.addEventListener("click", () => this.stepZoom(1));
    $("doc-vw-zoom-fit")?.addEventListener("click", () => this.setZoom(100));
    $("doc-vw-download")?.addEventListener("click", () => this.download(this.doc, this.version));
    document.addEventListener("keydown", (ev) => this.onKeydown(ev));
  }

  isOpen() {
    const modal = $("doc-viewer-modal");
    return Boolean(modal && !modal.hidden);
  }

  renderPreview(doc, version = null) {
    const wrap = $("doc-preview-wrap");
    if (!wrap || !doc) return;
    const viewDoc = docForVersion(doc, version);
    const imgWrap = $("doc-preview-img-wrap");
    const img = $("doc-preview-img");
    const paper = $("doc-preview-paper");
    const meta = $("doc-preview-meta");

    meta.textContent = previewMetaLabel(viewDoc, version);
    renderPaperCard(paper, viewDoc, 1, true);

    if (viewDoc.has_preview && viewDoc.state !== "failed") {
      const targetKey = `${doc.id}:${version?.version_num || doc.version_count || 1}`;
      const url = version && !version.is_current
        ? docsApi.versionPreviewUrl(doc.id, version.version_num, 1)
        : docsApi.previewUrl(doc.id, doc.version_count || 1);
      imgWrap.hidden = false;
      paper.hidden = true;
      img.dataset.docId = targetKey;
      img.alt = t("docs.preview_page1_named_alt", { name: viewDoc.title || viewDoc.orig_name });
      bindRasterImage(
        img,
        url,
        () => { if (img.dataset.docId === targetKey) { imgWrap.hidden = false; paper.hidden = true; } },
        () => { if (img.dataset.docId === targetKey) { imgWrap.hidden = true; paper.hidden = false; } },
      );
      return;
    }

    img.dataset.docId = "";
    img.removeAttribute("src");
    imgWrap.hidden = true;
    paper.hidden = false;
  }

  open(doc, initialPage = 1, version = null) {
    if (!doc) return;
    this.doc = doc;
    this.version = version && !version.is_current ? version : null;
    const viewDoc = docForVersion(doc, this.version);
    this.returnFocus = document.activeElement;
    this.zoom = 100;
    this.mode = viewerModeFor(viewDoc);
    this.page = clampPage(initialPage, totalPagesOf(viewDoc));

    $("doc-viewer-modal").hidden = false;
    setModalActive("doc-viewer", true);
    this.renderViewer();
    $("doc-vw-close")?.focus();
  }

  close() {
    const modal = $("doc-viewer-modal");
    if (!modal || modal.hidden) return;
    modal.hidden = true;
    const img = $("doc-vw-img");
    if (img) {
      img.dataset.loadKey = "";
      img.removeAttribute("src");
    }
    setModalActive("doc-viewer", false);
    const prev = this.returnFocus;
    this.returnFocus = null;
    if (prev && typeof prev.focus === "function") prev.focus();
  }

  stepPage(delta) {
    if (!this.doc) return;
    const total = totalPagesOf(docForVersion(this.doc, this.version));
    const next = clampPage(this.page + delta, total);
    if (next === this.page) return;
    this.page = next;
    this.renderViewer();
  }

  stepZoom(delta) {
    const idx = ZOOM_STEPS.indexOf(this.zoom);
    const cur = idx >= 0 ? idx : 1;
    const next = Math.max(0, Math.min(ZOOM_STEPS.length - 1, cur + delta));
    this.setZoom(ZOOM_STEPS[next]);
  }

  setZoom(pct) {
    this.zoom = ZOOM_STEPS.includes(pct) ? pct : 100;
    this.applyZoomClasses();
    $("doc-vw-zoom-label").textContent = `${this.zoom}%`;
    $("doc-vw-zoom-out").disabled = this.zoom <= ZOOM_STEPS[0];
    $("doc-vw-zoom-in").disabled = this.zoom >= ZOOM_STEPS[ZOOM_STEPS.length - 1];
  }

  applyZoomClasses() {
    const cls = `doc-vw-zoom-${this.zoom}`;
    for (const id of ["doc-vw-img-wrap", "doc-vw-reader"]) {
      const node = $(id);
      if (!node) continue;
      for (const z of ZOOM_STEPS) node.classList.remove(`doc-vw-zoom-${z}`);
      node.classList.add(cls);
    }
  }

  renderViewer() {
    const d = this.doc;
    if (!d) return;
    const viewDoc = docForVersion(d, this.version);
    const verTag = this.version ? `v${this.version.version_num} · ` : "";
    $("doc-vw-title").textContent = viewDoc.title || viewDoc.orig_name;
    $("doc-vw-folder").textContent = `${formatFolderLabel(d.folder)} · ${verTag}${viewDoc.orig_name}`;
    $("doc-vw-badge").textContent = docExtLabel(viewDoc);
    const total = totalPagesOf(viewDoc);
    this.page = clampPage(this.page, total);

    const showPaging = this.mode !== "image" && total > 1;
    $("doc-vw-page-group").hidden = !showPaging;
    $("doc-vw-page-sep").hidden = !showPaging;
    $("doc-vw-page-label").textContent = t("docs.viewer_page_of", { page: this.page, total });
    $("doc-vw-prev").disabled = this.page <= 1;
    $("doc-vw-next").disabled = this.page >= total;
    this.setZoom(this.zoom);

    const stage = $("doc-vw-stage");
    if (stage) stage.scrollTop = 0;

    if (this.mode === "pdf") {
      const url = this.version
        ? docsApi.versionPreviewUrl(d.id, this.version.version_num, this.page)
        : docsApi.pageUrl(d.id, this.page, d.version_count || 1);
      this.renderRasterPage(url, t("docs.viewer_page_named_alt", { name: viewDoc.title || viewDoc.orig_name, page: this.page, total }));
    } else if (this.mode === "image") {
      const url = this.version
        ? docsApi.versionPreviewUrl(d.id, this.version.version_num, 1)
        : docsApi.previewUrl(d.id, d.version_count || 1);
      this.renderRasterPage(url, viewDoc.title || viewDoc.orig_name);
    } else {
      this.renderReaderPage(viewDoc, this.page);
    }
  }

  renderRasterPage(url, altText) {
    const img = $("doc-vw-img");
    const loading = $("doc-vw-loading");
    const key = `${this.doc.id}:${this.page}:${url}`;
    $("doc-vw-reader").hidden = true;
    $("doc-vw-img-wrap").hidden = false;
    loading.hidden = false;
    img.dataset.loadKey = key;
    img.alt = altText;
    bindRasterImage(
      img,
      url,
      () => { if (img.dataset.loadKey === key) loading.hidden = true; },
      () => {
        if (img.dataset.loadKey !== key) return;
        loading.hidden = true;
        this.renderReaderPage(docForVersion(this.doc, this.version), this.page);
      },
    );
  }

  renderReaderPage(doc, pageNum) {
    const imgWrap = $("doc-vw-img-wrap");
    const reader = $("doc-vw-reader");
    $("doc-vw-loading").hidden = true;
    imgWrap.hidden = true;
    reader.hidden = false;
    renderFormattedReader(reader, doc, pageNum);
  }

  onKeydown(ev) {
    if (!this.isOpen()) return;
    if (ev.key === "Tab") { trapFocusKeydown(ev, $("doc-viewer-modal")); return; }
    if (ev.key === "Escape") { ev.preventDefault(); this.close(); return; }
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    const act = {
      ArrowLeft: () => this.stepPage(-1),
      ArrowRight: () => this.stepPage(1),
      "+": () => this.stepZoom(1),
      "=": () => this.stepZoom(1),
      "-": () => this.stepZoom(-1),
      _: () => this.stepZoom(-1),
      0: () => this.setZoom(100),
    }[ev.key];
    if (act) { ev.preventDefault(); act(); }
  }

  async download(doc, version = null) {
    if (!doc) return;
    try {
      if (version && !version.is_current) {
        await docsApi.downloadVersion(doc.id, version.version_num, version.orig_name || doc.orig_name || "document");
        return;
      }
      await docsApi.download(doc.id, doc.orig_name || doc.title || "document");
    } catch (err) {
      this.cb.onNotice?.(err.message);
    }
  }
}

// Browser <img> skips load/error when src is reassigned to the same settled URL, so resolve already-complete images directly.
function bindRasterImage(img, url, onLoad, onError) {
  img.onload = onLoad;
  img.onerror = onError;
  if (img.getAttribute("src") === url && img.complete) {
    if (img.naturalWidth > 0) onLoad();
    else onError();
    return;
  }
  img.src = url;
}

function docForVersion(doc, version) {
  if (!version || version.is_current) return doc;
  return {
    ...doc,
    orig_name: version.orig_name || doc.orig_name,
    file_ext: version.file_ext || doc.file_ext,
    page_count: version.page_count || 0,
    has_preview: Boolean(version.has_preview),
    pages: version.pages || [],
    summary: version.summary || doc.summary,
  };
}

function docExt(doc) {
  if (doc?.file_ext) return String(doc.file_ext).toLowerCase();
  const name = doc?.orig_name || "";
  const dot = name.lastIndexOf(".");
  return dot > 0 ? name.slice(dot + 1).toLowerCase() : "txt";
}

function docExtLabel(doc) {
  return docExt(doc).toUpperCase();
}

function totalPagesOf(doc) {
  const pc = Number(doc?.page_count || 0);
  const pl = Array.isArray(doc?.pages) ? doc.pages.length : 0;
  return Math.max(1, pc, pl);
}

function clampPage(page, total) {
  return Math.max(1, Math.min(Math.max(1, total), Number(page) || 1));
}

function viewerModeFor(doc) {
  if (!doc || doc.state === "failed") return "reader";
  const ext = docExt(doc);
  if (ext === "pdf" && doc.has_preview) return "pdf";
  if (IMAGE_EXTS.has(ext) && doc.has_preview) return "image";
  return "reader";
}

function previewMetaLabel(doc, version = null) {
  const fmt = docExtLabel(doc);
  const verPrefix = version && !version.is_current ? `v${version.version_num} · ` : "";
  if (IMAGE_EXTS.has(docExt(doc))) return verPrefix + t("docs.preview_image_meta", { format: fmt });
  return verPrefix + t("docs.preview_page_meta", { total: totalPagesOf(doc), format: fmt });
}

function pageTextAt(doc, pageNum) {
  const pages = doc?.pages || [];
  const exact = pages.find((p) => Number(p.n) === pageNum);
  if (exact) return exact.text || "";
  return pages[pageNum - 1]?.text || "";
}

function renderPaperCard(container, doc, pageNum, compact) {
  container.replaceChildren();
  const top = el("div", "doc-paper-top");
  const col = el("div", "doc-paper-meta-col");
  col.append(
    el("span", "doc-paper-brand", doc.sender || doc.title || t("docs.document")),
    el("span", "doc-paper-file", doc.orig_name || ""),
  );
  top.append(col, el("span", "doc-paper-tag", docExtLabel(doc)));
  container.append(top);

  const body = el("div", "doc-paper-body");
  const text = pageTextAt(doc, pageNum).trim();
  if (!text) {
    body.append(el("p", "doc-paper-p", doc.summary || doc.error_reason || t("docs.preview_no_text")));
  } else {
    appendCompactPreviewBlocks(body, text, compact ? 5 : 16);
  }
  container.append(body);
}

function appendCompactPreviewBlocks(body, text, maxLines) {
  const lines = text.split("\n").map((l) => l.trim()).filter(Boolean).slice(0, maxLines);
  for (const line of lines) {
    if (line.startsWith("#")) {
      body.append(el("p", "doc-paper-h", line.replace(HEADING_STRIP_RE, "")));
      continue;
    }
    const kv = KV_RE.exec(line);
    if (kv) {
      const row = el("div", "doc-paper-kv");
      row.append(el("span", "doc-paper-k", kv[1]), el("span", "doc-paper-v", kv[2]));
      body.append(row);
      continue;
    }
    body.append(el("p", "doc-paper-p", line));
  }
}

function renderFormattedReader(container, doc, pageNum) {
  container.replaceChildren();
  const top = el("div", "doc-paper-top");
  const col = el("div", "doc-paper-meta-col");
  col.append(
    el("span", "doc-paper-brand", doc.title || doc.orig_name),
    el("span", "doc-paper-file", doc.orig_name || ""),
  );
  const badge = totalPagesOf(doc) > 1 ? t("docs.viewer_page_of", { page: pageNum, total: totalPagesOf(doc) }) : docExtLabel(doc);
  top.append(col, el("span", "doc-paper-tag", badge));
  container.append(top);

  const text = pageTextAt(doc, pageNum).trim();
  if (!text) {
    container.append(el("p", "", doc.summary || doc.error_reason || t("docs.viewer_no_content")));
    return;
  }
  appendReaderBlocks(container, text);
}

function appendReaderBlocks(container, text) {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  let i = 0;
  while (i < lines.length) {
    const line = lines[i].trim();
    if (!line) {
      i++;
      continue;
    }
    if (line.startsWith("#")) {
      const m = HEADING_MATCH_RE.exec(line);
      const tag = m ? `h${m[1].length}` : "h2";
      container.append(el(tag, "", m ? m[2] : line.replace(HEADING_STRIP_RE, "")));
      i++;
      continue;
    }
    if (isTableRow(line)) {
      i = appendTableBlock(container, lines, i);
      continue;
    }
    if (isBulletLine(line)) {
      i = appendListBlock(container, lines, i, false);
      continue;
    }
    if (isOrderedLine(line)) {
      i = appendListBlock(container, lines, i, true);
      continue;
    }
    if (KV_RE.test(line)) {
      i = appendKVBlock(container, lines, i);
      continue;
    }
    i = appendParagraphBlock(container, lines, i);
  }
}

function isTableRow(line) {
  return line.startsWith("|") && line.endsWith("|") && line.split("|").length >= 3;
}

function isTableSep(line) {
  return /^\|[\s:|-]+\|$/.test(line);
}

function isBulletLine(line) {
  return /^[-*•]\s+/.test(line);
}

function isOrderedLine(line) {
  return /^\d+[.)]\s+/.test(line);
}

function splitTableCells(line) {
  return line.slice(1, -1).split("|").map((c) => c.trim());
}

function appendTableBlock(container, lines, start) {
  const rows = [];
  let i = start;
  while (i < lines.length && isTableRow(lines[i].trim())) {
    const trimmed = lines[i].trim();
    if (!isTableSep(trimmed)) rows.push(splitTableCells(trimmed));
    i++;
  }
  if (!rows.length) return i;
  const wrap = el("div", "doc-vw-table-wrap");
  const tbl = el("table", "doc-vw-table");
  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  for (const h of rows[0]) hr.append(el("th", "", h));
  thead.append(hr);
  const tbody = document.createElement("tbody");
  for (const r of rows.slice(1)) {
    const tr = document.createElement("tr");
    for (const c of r) tr.append(el("td", "", c));
    tbody.append(tr);
  }
  tbl.append(thead, tbody);
  wrap.append(tbl);
  container.append(wrap);
  return i;
}

function appendListBlock(container, lines, start, ordered) {
  const list = document.createElement(ordered ? "ol" : "ul");
  const match = ordered ? isOrderedLine : isBulletLine;
  const strip = ordered ? /^\d+[.)]\s+/ : /^[-*•]\s+/;
  let i = start;
  while (i < lines.length && match(lines[i].trim())) {
    list.append(el("li", "", lines[i].trim().replace(strip, "")));
    i++;
  }
  container.append(list);
  return i;
}

function appendKVBlock(container, lines, start) {
  const grid = el("div", "doc-vw-reader-meta");
  let i = start;
  while (i < lines.length) {
    const m = KV_RE.exec(lines[i].trim());
    if (!m) break;
    grid.append(el("span", "doc-vw-reader-k", m[1]), el("span", "doc-vw-reader-v", m[2]));
    i++;
  }
  container.append(grid);
  return i;
}

function appendParagraphBlock(container, lines, start) {
  const parts = [];
  let i = start;
  while (i < lines.length) {
    const trimmed = lines[i].trim();
    if (!trimmed || trimmed.startsWith("#") || isTableRow(trimmed) || isBulletLine(trimmed) || isOrderedLine(trimmed) || KV_RE.test(trimmed)) {
      break;
    }
    parts.push(trimmed);
    i++;
  }
  container.append(el("p", "", parts.join(" ")));
  return i;
}
