// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Documents tab & inbox: list, side views, file upload/drop, inline File/Edit/Retry/Undo, and page-position highlight.
import { docsApi } from "./api.js";
import { DocRulesDialog, focusCitedPage, renderLineItems } from "./documents-meta.js";
import { attachDropZone } from "./drop-overlay.js";
import { syncScopeButton } from "./scope.js";

const $ = (id) => document.getElementById(id);

const DOC_TYPES = ["Invoice", "Tax", "Contract", "Letter", "Insurance", "Health", "Receipt", "Other"];
const STATE_LABELS = { reading: "Reading", needs_you: "Needs you", filed: "Filed", failed: "Failed" };

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

export class Documents {
  constructor(setScreen) {
    this.setScreen = setScreen;
    this.view = "inbox";
    this.docType = "";
    this.docs = [];
    this.selected = null;
    this.versions = [];
    this.highlight = "";
    this.citedPage = null;
    this._refreshing = null;
    this.loaded = false;
    this.rulesDialog = new DocRulesDialog(() => this.refresh());
    this.wire();
  }

  wire() {
    $("doc-add").addEventListener("click", () => $("doc-file-input").click());
    $("doc-file-input").addEventListener("change", (ev) => this.handleFiles(ev.target.files));
    $("doc-back").addEventListener("click", () => this.setScreen("documents"));
    $("doc-auto-file").addEventListener("click", () => {
      const next = $("doc-auto-file").getAttribute("aria-checked") !== "true";
      this.toggleAutoFile(next);
    });
    $("doc-form").addEventListener("submit", (ev) => this.saveFields(ev));
    $("doc-detail-file").addEventListener("click", () => this.fileDoc(this.selected?.id));
    $("doc-scope")?.addEventListener("click", () => this.toggleScope());
    $("doc-detail-undo").addEventListener("click", () => this.undoDoc(this.selected?.id));
    $("doc-detail-retry").addEventListener("click", () => this.retryDoc(this.selected?.id));
    $("doc-export-ics").addEventListener("click", () => docsApi.exportICS().catch((err) => this.notice(err.message)));
    $("doc-dup-keep-new").addEventListener("click", () => this.resolveDuplicate("keep_new"));
    $("doc-dup-keep-existing").addEventListener("click", () => this.resolveDuplicate("keep_existing"));
    $("doc-dup-keep-both").addEventListener("click", () => this.resolveDuplicate("keep_both"));
    for (const btn of document.querySelectorAll("[data-doc-view]")) {
      btn.addEventListener("click", () => {
        this.view = btn.dataset.docView;
        this.docType = "";
        this.refresh();
      });
    }
    $("doc-drop").addEventListener("click", () => $("doc-file-input").click());
    const docDropOpts = {
      title: "Drop files to add to Documents",
      subtitle: "PDFs, scans, invoices, Office docs, emails, or text",
      onDrop: (files) => this.handleFiles(files),
    };
    attachDropZone($("doc-list-main"), docDropOpts);
    attachDropZone($("panel-documents"), { ...docDropOpts, compact: true });
    for (const id of ["doc-f-title", "doc-f-sender", "doc-f-date", "doc-f-amount", "doc-f-deadline"]) {
      const input = $(id);
      input.addEventListener("mouseenter", () => this.setHighlight(input.value));
      input.addEventListener("focus", () => this.setHighlight(input.value));
      input.addEventListener("mouseleave", () => this.setHighlight(""));
    }
  }

  async show() {
    this.loaded = true;
    await this.refresh();
  }

  notice(msg) {
    const n = $("doc-notice");
    n.textContent = msg || "";
    n.hidden = !msg;
  }

  refresh() {
    if (this._refreshing) return this._refreshing;
    this._refreshing = this.doRefresh().finally(() => { this._refreshing = null; });
    return this._refreshing;
  }

  async doRefresh() {
    try {
      this.notice("");
      const data = await docsApi.list(this.view, this.docType);
      this.docs = data.documents || [];
      this.renderCounts(data.counts || {});
      $("doc-auto-file").setAttribute("aria-checked", String(Boolean(data.settings?.auto_file_when_sure)));
      this.renderHeading();
      this.renderList();
      if (this.selected) {
        const still = this.docs.find((d) => d.id === this.selected.id);
        if (still) await this.open(still.id, false, this.citedPage);
        else this.clearDetail();
      }
    } catch (err) {
      this.notice(err.message);
    }
  }

  renderHeading() {
    const labels = {
      inbox: "Inbox",
      deadlines: "Deadlines",
      all: "All documents",
      unpaid_month: "Unpaid this month",
      tax_2025: "Tax 2025",
      past_retention: "Past retention",
    };
    $("doc-list-title").textContent = this.docType || labels[this.view] || "Documents";
    $("doc-export-ics").hidden = this.view !== "deadlines";
  }

  renderCounts(counts) {
    $("doc-count-inbox").textContent = String(counts.inbox || 0);
    $("doc-count-deadlines").textContent = String(counts.deadlines || 0);
    $("doc-count-all").textContent = String(counts.all || 0);
    $("doc-count-retention").textContent = String(counts.past_retention || 0);
    for (const btn of document.querySelectorAll("[data-doc-view]")) {
      const active = !this.docType && btn.dataset.docView === this.view;
      btn.setAttribute("aria-current", active ? "true" : "false");
    }
    const list = $("doc-types");
    list.replaceChildren();
    const byType = counts.by_type || {};
    for (const name of Object.keys(byType).sort()) {
      const li = document.createElement("li");
      const btn = el("button", "doc-nav-btn");
      btn.type = "button";
      btn.setAttribute("aria-current", this.docType === name ? "true" : "false");
      btn.append(el("span", "", name), el("span", "doc-count", String(byType[name])));
      btn.addEventListener("click", () => {
        this.view = "all";
        this.docType = name;
        this.refresh();
      });
      li.append(btn);
      list.append(li);
    }
  }

  renderList() {
    const ul = $("doc-rows");
    ul.replaceChildren();
    $("doc-list-empty").hidden = this.docs.length > 0;
    for (const d of this.docs) {
      ul.append(this.buildRow(d));
    }
  }

  buildRow(d) {
    const li = el("li", "doc-row");
    li.setAttribute("aria-current", this.selected?.id === d.id ? "true" : "false");
    li.addEventListener("click", () => this.open(d.id, true));

    const top = el("div", "doc-row-top");
    const title = el("span", "doc-row-title", d.title || d.orig_name);
    if ((d.uncertain || []).includes("title")) title.append(el("span", "doc-q", "?"));
    top.append(title, el("span", `doc-state ${d.state}`, STATE_LABELS[d.state] || d.state));
    li.append(top, this.buildRowMeta(d));

    if (d.state === "failed" && d.error_reason) {
      li.append(el("p", "doc-err", d.error_reason));
    }
    li.append(this.buildRowActions(d));
    return li;
  }

  buildRowMeta(d) {
    const meta = el("div", "doc-meta");
    const uncert = new Set(d.uncertain || []);
    const addMeta = (label, val, key) => {
      if (!val && !uncert.has(key)) return;
      const span = el("span", "", val ? `${label}: ${val}` : `${label}: unknown`);
      if (uncert.has(key)) span.append(el("span", "doc-q", "?"));
      meta.append(span);
    };
    addMeta("Sender", d.sender, "sender");
    addMeta("Type", d.doc_type, "doc_type");
    addMeta("Date", d.doc_date, "doc_date");
    addMeta("Amount", d.amount ? `${d.amount} ${d.currency || ""}`.trim() : "", "amount");
    if (d.deadline) {
      addMeta("Deadline", d.deadline, "deadline");
      const days = Math.floor((Date.parse(`${d.deadline}T00:00:00Z`) - Date.now()) / 86400000);
      if (days < 0) meta.append(el("span", "doc-badge-overdue", "Overdue"));
      else if (days <= 14) meta.append(el("span", "doc-badge-soon", "Soon"));
    }
    if (d.duplicate_of) meta.append(el("span", "doc-badge-soon", "Duplicate"));
    if (d.past_retention) meta.append(el("span", "doc-badge-soon", "Past retention"));
    if ((d.tags || []).length) meta.append(el("span", "", `Tags: ${d.tags.join(", ")}`));
    return meta;
  }

  buildRowActions(d) {
    const actions = el("div", "doc-row-actions");
    if (d.state === "failed") {
      const retry = el("button", "doc-btn primary", "Try again");
      retry.type = "button";
      retry.addEventListener("click", (ev) => {
        ev.stopPropagation();
        this.retryDoc(d.id);
      });
      actions.append(retry);
    } else if (d.state !== "filed") {
      const fileBtn = el("button", "doc-btn primary", "File");
      fileBtn.type = "button";
      fileBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        this.fileDoc(d.id);
      });
      actions.append(fileBtn);
    }
    const editBtn = el("button", "doc-btn", "Edit");
    editBtn.type = "button";
    editBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      this.open(d.id, true);
    });
    actions.append(editBtn);
    return actions;
  }

  async open(id, switchPhone, page = null) {
    try {
      const res = await docsApi.get(id);
      this.selected = res.document;
      this.versions = res.versions || [];
      this.citedPage = page ? Number(page) : null;
      this.renderList();
      this.renderDetail();
      if (switchPhone) this.setScreen("document");
      if (this.citedPage) focusCitedPage($("doc-pages"), this.citedPage);
    } catch (err) {
      this.notice(err.message);
    }
  }

  async toggleScope() {
    if (!this.selected) return;
    try {
      const res = await docsApi.setScope(this.selected.id, this.selected.scope === "local" ? "shared" : "local", this.selected.scope_owner || "");
      this.selected = res.document;
      this.renderDetail();
    } catch (err) { this.notice(err.message); }
  }

  clearDetail() {
    this.selected = null;
    this.versions = [];
    $("doc-detail-empty").hidden = false;
    $("doc-detail-body").hidden = true;
    if ($("app").dataset.screen === "document") {
      this.setScreen("documents");
    }
  }

  renderDetail() {
    const d = this.selected;
    if (!d) return this.clearDetail();
    $("doc-detail-empty").hidden = true;
    $("doc-detail-body").hidden = false;
    $("doc-detail-title").textContent = d.title || d.orig_name;
    syncScopeButton("doc-scope", "doc-scope-label", d.scope === "local", "document");
    const stateEl = $("doc-detail-state");
    stateEl.className = `doc-state ${d.state}`;
    stateEl.textContent = STATE_LABELS[d.state] || d.state;
    $("doc-detail-path").textContent = d.rel_path;
    const errEl = $("doc-detail-error");
    errEl.textContent = d.error_reason || "";
    errEl.hidden = !d.error_reason;
    this.renderDetailNotes(d);

    const uncert = new Set(d.uncertain || []);
    const setField = (id, labelId, baseLabel, val, key) => {
      $(id).value = val || "";
      const lbl = $(labelId);
      lbl.textContent = baseLabel;
      if (uncert.has(key)) lbl.append(el("span", "doc-q", "?"));
    };
    setField("doc-f-title", "doc-l-title", "Title", d.title, "title");
    setField("doc-f-sender", "doc-l-sender", "Sender", d.sender, "sender");
    setField("doc-f-date", "doc-l-date", "Date", d.doc_date, "doc_date");
    setField("doc-f-amount", "doc-l-amount", "Amount", d.amount, "amount");
    setField("doc-f-deadline", "doc-l-deadline", "Deadline", d.deadline, "deadline");
    $("doc-f-tags").value = (d.tags || []).join(", ");

    const sel = $("doc-f-type");
    sel.replaceChildren();
    for (const t of DOC_TYPES) {
      const opt = document.createElement("option");
      opt.value = t;
      opt.textContent = t;
      sel.append(opt);
    }
    sel.value = DOC_TYPES.includes(d.doc_type) ? d.doc_type : "Other";
    const typeLbl = $("doc-l-type");
    typeLbl.textContent = "Type";
    if (uncert.has("doc_type")) typeLbl.append(el("span", "doc-q", "?"));

    $("doc-detail-file").hidden = d.state === "filed" || d.state === "failed";
    $("doc-detail-retry").hidden = d.state !== "failed";
    $("doc-detail-undo").disabled = this.versions.length < 2;
    $("doc-detail-ver").textContent = `v${d.version} (${this.versions.length} saved)`;
    this.renderPages();
  }

  renderDetailNotes(d) {
    renderLineItems(d);
    const ocrEl = $("doc-ocr-status");
    if (ocrEl) {
      const st = (d.ocr_status || "").trim();
      if (!st) {
        ocrEl.textContent = "";
        ocrEl.hidden = true;
      } else if (st.toLowerCase().includes("completed")) {
        ocrEl.textContent = "OCR completed: text was extracted from scanned pages.";
        ocrEl.hidden = false;
      } else {
        ocrEl.textContent = `${st}. Load a vision OCR model and click Try again to extract text.`;
        ocrEl.hidden = false;
      }
    }
    const dupBanner = $("doc-dup-banner");
    dupBanner.hidden = !d.duplicate_of;
    if (d.duplicate_of) {
      const kind = d.duplicate_kind === "exact_hash" ? "Exact content duplicate" : "Near-duplicate text";
      $("doc-dup-text").textContent = `${kind} of ${d.duplicate_of}. Choose which version stays.`;
    }
    const calcEl = $("doc-deadline-calc");
    calcEl.textContent = d.deadline_calc ? `Deadline calculation: ${d.deadline_calc}` : "";
    calcEl.hidden = !d.deadline_calc;
    const retEl = $("doc-retain-note");
    if (!d.retain_until) {
      retEl.textContent = "";
      retEl.hidden = true;
      return;
    }
    retEl.textContent = d.past_retention
      ? `Past suggested retention (${d.retain_until}). Tona never auto-deletes.`
      : `Suggested retention until ${d.retain_until}.`;
    retEl.hidden = false;
  }

  setHighlight(term) {
    const clean = (term || "").trim();
    if (clean === this.highlight) return;
    this.highlight = clean;
    this.renderPages();
  }

  renderPages() {
    const box = $("doc-pages");
    box.replaceChildren();
    const pages = this.selected?.pages || [];
    if (!pages.length) {
      box.append(el("p", "muted", "No extracted page text yet."));
      return;
    }
    const needle = this.highlight.toLowerCase();
    for (const p of pages) {
      const cited = this.citedPage === p.n;
      const head = el("h4", cited ? "is-cited" : "", `Page ${p.n} (${(p.words || []).length} words)`);
      head.dataset.page = String(p.n);
      box.append(head);
      const pre = el("div", cited ? "doc-page is-cited" : "doc-page");
      pre.dataset.page = String(p.n);
      const text = p.text || "";
      if (!needle || !text.toLowerCase().includes(needle)) {
        pre.textContent = text || "(empty page)";
      } else {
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
      box.append(pre);
    }
  }

  async handleFiles(files) {
    if (!files || !files.length) return;
    try {
      this.notice("");
      let lastId = null;
      for (const file of files) {
        const res = await docsApi.uploadFile(file);
        lastId = res.document?.id || lastId;
      }
      $("doc-file-input").value = "";
      await this.refresh();
      if (lastId) await this.open(lastId, false);
    } catch (err) {
      this.notice(err.message);
    }
  }

  async saveFields(ev) {
    ev.preventDefault();
    if (!this.selected) return;
    const tags = $("doc-f-tags").value.split(",").map((s) => s.trim()).filter(Boolean);
    try {
      this.notice("");
      await docsApi.patch(this.selected.id, {
        title: $("doc-f-title").value,
        sender: $("doc-f-sender").value,
        doc_type: $("doc-f-type").value,
        doc_date: $("doc-f-date").value,
        amount: $("doc-f-amount").value,
        deadline: $("doc-f-deadline").value,
        tags,
        uncertain: [],
      });
      await this.refresh();
    } catch (err) {
      this.notice(err.message);
    }
  }

  async fileDoc(id) {
    if (!id) return;
    try {
      this.notice("");
      await docsApi.file(id);
      await this.refresh();
    } catch (err) {
      this.notice(err.message);
    }
  }

  async retryDoc(id) {
    if (!id) return;
    try {
      this.notice("");
      await docsApi.retry(id);
      await this.refresh();
    } catch (err) {
      this.notice(err.message);
    }
  }

  async undoDoc(id) {
    if (!id) return;
    try {
      this.notice("");
      await docsApi.undo(id);
      await this.refresh();
    } catch (err) {
      this.notice(err.message);
    }
  }

  async toggleAutoFile(next) {
    const btn = $("doc-auto-file");
    btn.setAttribute("aria-checked", String(next));
    try {
      this.notice("");
      await docsApi.updateSettings({ auto_file_when_sure: next });
    } catch (err) {
      btn.setAttribute("aria-checked", String(!next));
      this.notice(err.message);
    }
  }

  async resolveDuplicate(action) {
    if (!this.selected) return;
    try {
      this.notice("");
      const res = await docsApi.resolveDuplicate(this.selected.id, action);
      this.selected = res.document || null;
      await this.refresh();
    } catch (err) {
      this.notice(err.message);
    }
  }
}
