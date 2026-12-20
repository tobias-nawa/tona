// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Read-first document detail inspector: folder breadcrumb popover, overflow menu, attention banner,
// click-to-edit metadata strip, extracted line items or summary, and page text with search highlighting.
import { docsApi } from "./api.js";
import { onLocaleChange, t } from "./i18n.js";
import { docAttentionReason, el, focusCitedPage, formatFolderLabel, renderLineItems } from "./documents-meta.js";
import { datePatch } from "./documents-dates.js";
import { DocumentsVersions } from "./documents-versions.js";
import { DocumentsViewer } from "./documents-viewer.js";
import { syncScopeButton } from "./scope.js";

const $ = (id) => document.getElementById(id);

export class DocumentsDetail {
  constructor(cb) {
    this.cb = cb; // { getFolders(), onMove(id, folder), onChanged(toast), onOpenDoc(id, toast), onDeleted(), onBack(), onNotice(msg), onChatRender(doc) }
    this.doc = null;
    this.versions = [];
    this.editing = false;
    this.showExtracted = false;
    this.highlight = "";
    this.citedPage = null;
    this.viewer = new DocumentsViewer({ onNotice: (msg) => this.cb.onNotice(msg) });
    this.versionUI = new DocumentsVersions({
      onSelectVersion: (fv) => this.onVersionSelected(fv),
      onChanged: (toast) => this.cb.onChanged(toast),
      onOpenDoc: (id, msg) => this.cb.onOpenDoc?.(id, msg),
      onNotice: (msg) => this.cb.onNotice(msg),
    });
    this.wire();
    this.wireViewerAndActions();
    onLocaleChange(() => this.doc && this.render());
  }

  wire() {
    $("doc-back")?.addEventListener("click", () => this.cb.onBack());
    $("doc-scope")?.addEventListener("click", () => this.toggleScope());
    $("doc-folder-crumb")?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      this.toggleFolderPopover();
    });
    $("doc-more-btn")?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      $("doc-folder-popover").hidden = true;
      const menu = $("doc-more-menu");
      menu.hidden = !menu.hidden;
      $("doc-more-btn").setAttribute("aria-expanded", String(!menu.hidden));
    });
    document.addEventListener("click", () => this.closePopovers());
    $("doc-act-edit")?.addEventListener("click", () => this.startEdit("doc-f-title"));
    $("doc-act-undo")?.addEventListener("click", () => this.undo());
    $("doc-act-delete")?.addEventListener("click", () => this.remove());
    $("doc-edit-cancel")?.addEventListener("click", () => {
      this.editing = false;
      this.render();
    });
    $("doc-form")?.addEventListener("submit", (ev) => this.saveFields(ev));
    $("doc-detail-retry")?.addEventListener("click", () => this.retry());
    $("doc-dup-keep-existing")?.addEventListener("click", () => this.resolveDuplicate("keep_existing"));
    $("doc-dup-keep-new")?.addEventListener("click", () => this.resolveDuplicate("keep_new"));
    $("doc-dup-keep-both")?.addEventListener("click", () => this.resolveDuplicate("keep_both"));
    for (const id of ["doc-f-title", "doc-f-sender", "doc-f-date", "doc-f-amount", "doc-f-deadline"]) {
      const inp = $(id);
      inp?.addEventListener("focus", () => this.setHighlight(inp.value));
      inp?.addEventListener("blur", () => this.setHighlight(""));
    }
  }

  wireViewerAndActions() {
    $("doc-download-btn")?.addEventListener("click", () => this.viewer.download(this.doc, this.versionUI.activeVersion()));
    $("doc-act-download")?.addEventListener("click", () => {
      this.closePopovers();
      this.viewer.download(this.doc, this.versionUI.activeVersion());
    });
    $("doc-act-viewer")?.addEventListener("click", () => this.openViewer());
    $("doc-open-viewer")?.addEventListener("click", () => this.openViewer());
    $("doc-preview-card")?.addEventListener("click", () => this.openViewer());
    $("doc-preview-card")?.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        this.openViewer();
      }
    });
    $("doc-act-text")?.addEventListener("click", () => this.toggleExtractedText());
    $("doc-extracted-close")?.addEventListener("click", () => this.toggleExtractedText(false));
  }

  onVersionSelected(fv) {
    if (!this.doc) return;
    this.viewer.renderPreview(this.doc, fv);
    this.renderPages(fv);
  }

  openViewer() {
    if (!this.doc) return;
    this.closePopovers();
    this.viewer.open(this.doc, this.citedPage || 1, this.versionUI.activeVersion());
  }

  toggleExtractedText(force = null) {
    this.closePopovers();
    this.showExtracted = force === null ? !this.showExtracted : Boolean(force);
    this.syncExtractedVisibility();
    if (this.showExtracted) {
      $("doc-extracted-wrap")?.scrollIntoView({ behavior: "auto", block: "nearest" });
    }
  }

  syncExtractedVisibility() {
    const wrap = $("doc-extracted-wrap");
    if (wrap) wrap.hidden = !this.showExtracted;
    const item = $("doc-act-text");
    if (item) item.textContent = t(this.showExtracted ? "docs.hide_extracted_text" : "docs.view_extracted_text");
  }

  closePopovers() {
    const pop = $("doc-folder-popover");
    const menu = $("doc-more-menu");
    if (pop) pop.hidden = true;
    if (menu) menu.hidden = true;
    $("doc-folder-crumb")?.setAttribute("aria-expanded", "false");
    $("doc-more-btn")?.setAttribute("aria-expanded", "false");
  }

  setDocument(doc, versions, citedPage = null, fileVersions = null) {
    const sameDoc = this.doc?.id === doc?.id;
    this.doc = doc;
    this.versions = versions || [];
    this.citedPage = citedPage ? Number(citedPage) : null;
    this.editing = sameDoc && this.editing;
    this.showExtracted = this.citedPage ? true : sameDoc && this.showExtracted;
    this.versionUI.setDocument(doc, fileVersions);
    this.render();
    if (this.citedPage) focusCitedPage($("doc-pages"), this.citedPage);
  }

  clear() {
    this.doc = null;
    this.versions = [];
    this.editing = false;
    this.showExtracted = false;
    this.versionUI.clear();
    this.viewer.close();
    $("doc-detail-empty").hidden = false;
    $("doc-detail-body").hidden = true;
    this.cb.onChatRender(null);
  }

  startEdit(focusId) {
    if (!this.doc) return;
    this.closePopovers();
    this.editing = true;
    this.fillEditForm(this.doc);
    this.render();
    if (focusId) $(focusId)?.focus();
  }

  render() {
    const d = this.doc;
    if (!d) return this.clear();
    $("doc-detail-empty").hidden = true;
    $("doc-detail-body").hidden = false;
    $("doc-folder-label").textContent = formatFolderLabel(d.folder);
    $("doc-detail-title").textContent = d.title || d.orig_name;
    $("doc-detail-path").textContent = d.rel_path || d.orig_name;
    syncScopeButton("doc-scope", "doc-scope-label", d.scope === "local", "document");
    $("doc-act-undo").disabled = this.versions.length < 2;
    $("doc-detail-ver").textContent = t("docs.version_saved_count", { version: d.version, count: this.versions.length });

    const activeVer = this.versionUI.activeVersion();
    this.renderAttention(d);
    this.renderMetadata(d);
    this.versionUI.render();
    this.viewer.renderPreview(d, activeVer);
    this.renderBodySections(d);
    this.renderPages(activeVer);
    this.syncExtractedVisibility();
    this.cb.onChatRender(d);
  }

  renderAttention(d) {
    const box = $("doc-attention-box");
    const textEl = $("doc-attention-text");
    const retryActs = $("doc-retry-actions");
    this.hideAttentionActions();
    box.hidden = !this.applyAttentionMessage(d, textEl, retryActs);
    this.renderOCRStatus(d, box, textEl, retryActs);
  }

  hideAttentionActions() {
    for (const id of ["doc-dup-actions", "doc-retry-actions", "doc-cand-ver-actions", "doc-auto-ver-actions"]) {
      const node = $(id);
      if (node) node.hidden = true;
    }
  }

  applyAttentionMessage(d, textEl, retryActs) {
    if (d.version_of) {
      textEl.textContent = t("docs.ver_possible_new", { title: d.version_of_title || d.version_of });
      $("doc-ver-attach").textContent = t("docs.ver_attach_num", { num: d.version_of_next || 2 });
      $("doc-cand-ver-actions").hidden = false;
      return true;
    }
    if (d.duplicate_of) {
      const dupKey = d.duplicate_kind === "exact_hash" ? "docs.dup_exact" : "docs.dup_near";
      textEl.textContent = t(dupKey, { id: d.duplicate_of });
      $("doc-dup-actions").hidden = false;
      return true;
    }
    if (d.state === "failed") {
      textEl.textContent = docAttentionReason(d);
      retryActs.hidden = false;
      return true;
    }
    if (d.line_sum_error) {
      textEl.textContent = d.line_sum_error;
      return true;
    }
    if (d.auto_attached_version > 0 && d.auto_attached_version === d.version_count && d.version_count > 1) {
      textEl.textContent = t("docs.ver_auto_attached_detail", { current: d.version_count, previous: d.version_count - 1 });
      $("doc-auto-ver-actions").hidden = false;
      return true;
    }
    return false;
  }

  renderOCRStatus(d, box, textEl, retryActs) {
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

  renderMetadata(d) {
    const strip = $("doc-meta-strip");
    const form = $("doc-form");
    strip.hidden = this.editing;
    form.hidden = !this.editing;
    if (!this.editing) {
      this.renderMetadataStrip(strip, d);
      return;
    }
    this.renderEditFormNotes(d);
  }

  renderMetadataStrip(strip, d) {
    strip.replaceChildren();
    const isManual = (d.doc_type || "").toLowerCase() === "manual";
    const amtText = d.amount ? `${d.amount} ${d.currency || ""}`.trim() : "";
    const fields = [
      [t("docs.field_sender"), d.sender, false, "doc-f-sender", true],
      [t("docs.field_date"), d.doc_date, true, "doc-f-date", true],
      [t("docs.field_amount"), amtText, true, "doc-f-amount", !isManual || Boolean(amtText)],
      [t("docs.field_deadline"), d.deadline, true, "doc-f-deadline", !isManual || Boolean(d.deadline)],
    ];
    for (const [label, val, mono, targetId, show] of fields) {
      if (!show) continue;
      const cell = el("div", "doc-meta-cell");
      cell.append(el("span", "doc-meta-k", label));
      const cls = `doc-meta-v${mono ? " mono" : ""}${val ? "" : " is-empty"}`;
      const btn = el("button", cls, val || "—");
      btn.type = "button";
      btn.addEventListener("click", () => this.startEdit(targetId));
      cell.append(btn);
      strip.append(cell);
    }
  }

  fillEditForm(d) {
    $("doc-f-title").value = d.title || "";
    $("doc-f-sender").value = d.sender || "";
    $("doc-f-date").value = d.doc_date || "";
    $("doc-f-amount").value = d.amount || "";
    $("doc-f-deadline").value = d.deadline || "";
    $("doc-f-tags").value = (d.tags || []).join(", ");
    this.renderEditFormNotes(d);
  }

  renderEditFormNotes(d) {
    const calcEl = $("doc-deadline-calc");
    calcEl.textContent = d.deadline_calc ? t("docs.deadline_calc", { value: d.deadline_calc }) : "";
    calcEl.hidden = !d.deadline_calc;
    const retEl = $("doc-retain-note");
    const retNote = d.past_retention
      ? t("docs.retention_past", { date: d.retain_until })
      : t("docs.retention_until", { date: d.retain_until });
    retEl.textContent = d.retain_until ? retNote : "";
    retEl.hidden = !d.retain_until;
  }

  renderBodySections(d) {
    const hasLines = renderLineItems(d);
    const sumWrap = $("doc-summary-wrap");
    if (!hasLines && d.summary) {
      sumWrap.hidden = false;
      $("doc-detail-summary").textContent = d.summary;
    } else {
      sumWrap.hidden = true;
    }
  }

  setHighlight(term) {
    const clean = (term || "").trim();
    if (clean === this.highlight) return;
    this.highlight = clean;
    this.renderPages(this.versionUI.activeVersion());
  }

  renderPages(version = null) {
    const box = $("doc-pages");
    box.replaceChildren();
    const pages = version && !version.is_current ? version.pages || [] : this.doc?.pages || [];
    if (!pages.length) {
      box.append(el("p", "muted", t("docs.no_extracted_text")));
      return;
    }
    const needle = this.highlight.toLowerCase();
    for (const p of pages) {
      const cited = this.citedPage === p.n;
      const head = el("h4", cited ? "is-cited" : "", t("docs.page_number", { num: p.n }));
      head.dataset.page = String(p.n);
      const pre = el("div", cited ? "doc-page is-cited" : "doc-page");
      pre.dataset.page = String(p.n);
      renderHighlightedText(pre, p.text || "", needle);
      box.append(head, pre);
    }
  }

  toggleFolderPopover() {
    const pop = $("doc-folder-popover");
    $("doc-more-menu").hidden = true;
    if (!pop.hidden) {
      pop.hidden = true;
      $("doc-folder-crumb").setAttribute("aria-expanded", "false");
      return;
    }
    if (!this.doc) return;
    pop.replaceChildren();
    const list = el("div", "doc-pop-list");
    for (const f of this.cb.getFolders()) {
      const btn = el("button", `doc-pop-item${this.doc.folder === f ? " is-active" : ""}`, formatFolderLabel(f));
      btn.type = "button";
      btn.setAttribute("role", "menuitem");
      btn.addEventListener("click", () => {
        pop.hidden = true;
        if (f !== this.doc.folder) this.cb.onMove(this.doc.id, f);
      });
      list.append(btn);
    }
    pop.append(list, el("div", "doc-pop-sep"));
    const row = el("div", "doc-pop-input-row");
    const inp = document.createElement("input");
    inp.placeholder = t("docs.new_folder_path_placeholder");
    inp.addEventListener("click", (ev) => ev.stopPropagation());
    const ok = el("button", "doc-btn-sm primary", t("common.move"));
    ok.type = "button";
    const commit = () => {
      const target = inp.value.trim().replace(/^\/+|\/+$/g, "");
      if (!target) return;
      pop.hidden = true;
      this.cb.onMove(this.doc.id, target);
    };
    ok.addEventListener("click", (ev) => {
      ev.stopPropagation();
      commit();
    });
    inp.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        commit();
      }
    });
    row.append(inp, ok);
    pop.append(row);
    pop.hidden = false;
    $("doc-folder-crumb").setAttribute("aria-expanded", "true");
    inp.focus();
  }

  async saveFields(ev) {
    ev.preventDefault();
    if (!this.doc) return;
    const docId = this.doc.id;
    const tags = $("doc-f-tags").value.split(",").map((s) => s.trim()).filter(Boolean);
    try {
      const patch = {
        title: $("doc-f-title").value,
        sender: $("doc-f-sender").value,
        amount: $("doc-f-amount").value,
        tags,
        uncertain: [],
      };
      Object.assign(patch, datePatch(this.doc, { doc_date: $("doc-f-date").value, deadline: $("doc-f-deadline").value }));
      await docsApi.patch(docId, patch);
      if (this.doc?.id === docId) this.editing = false;
      this.cb.onChanged({ msg: t("docs.toast_details_saved"), undoDocId: docId });
    } catch (err) {
      this.cb.onNotice(err.message);
    }
  }

  async toggleScope() {
    if (!this.doc) return;
    const docId = this.doc.id;
    const next = this.doc.scope === "local" ? "shared" : "local";
    const owner = this.doc.scope_owner || "";
    try {
      const res = await docsApi.setScope(docId, next, owner);
      if (this.doc?.id === docId) {
        this.doc = res.document;
        this.render();
      }
      this.cb.onChanged({ msg: t(next === "local" ? "docs.toast_scope_local" : "docs.toast_scope_shared") });
    } catch (err) {
      this.cb.onNotice(err.message);
    }
  }

  async undo() {
    if (!this.doc) return;
    this.closePopovers();
    try {
      await docsApi.undo(this.doc.id);
      this.cb.onChanged({ msg: t("docs.toast_undid") });
    } catch (err) {
      this.cb.onNotice(err.message);
    }
  }

  async retry() {
    if (!this.doc) return;
    try {
      await docsApi.retry(this.doc.id);
      this.cb.onChanged({ msg: t("docs.toast_retried") });
    } catch (err) {
      this.cb.onNotice(err.message);
    }
  }

  async resolveDuplicate(action) {
    if (!this.doc) return;
    const docId = this.doc.id;
    try {
      const res = await docsApi.resolveDuplicate(docId, action);
      if (this.doc?.id === docId) this.doc = res.document || null;
      this.cb.onChanged({ msg: t("docs.toast_duplicate_resolved") });
    } catch (err) {
      this.cb.onNotice(err.message);
    }
  }

  async remove() {
    if (!this.doc) return;
    const docId = this.doc.id;
    const title = this.doc.title || this.doc.orig_name;
    this.closePopovers();
    try {
      await docsApi.remove(docId);
      if (this.doc?.id === docId) this.clear();
      this.cb.onDeleted(title, docId);
    } catch (err) {
      this.cb.onNotice(err.message);
    }
  }
}

function renderHighlightedText(pre, text, needle) {
  if (!needle || !text.toLowerCase().includes(needle)) {
    pre.textContent = text || t("docs.empty_page");
    return;
  }
  const low = text.toLowerCase();
  let pos = 0;
  let idx = low.indexOf(needle, pos);
  while (idx >= 0) {
    if (idx > pos) pre.append(document.createTextNode(text.slice(pos, idx)));
    pre.append(el("mark", "", text.slice(idx, idx + needle.length)));
    pos = idx + needle.length;
    idx = low.indexOf(needle, pos);
  }
  if (pos < text.length) pre.append(document.createTextNode(text.slice(pos)));
}
