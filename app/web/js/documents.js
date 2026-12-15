// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// AI-native Documents workspace: smart views, collapsible hierarchical folder tree with drag-and-drop,
// calm hairline document list, read-first detail inspector, inline Reorganize, and per-document chat.
import { docsApi } from "./api.js";
import { DocumentsChat } from "./documents-chat.js";
import { DocumentsDetail } from "./documents-detail.js";
import {
  CHEVRON_ICON, FOLDER_ICON, buildDocMoreRow, buildFolderTreeData,
  buildRowRightCue, docNeedsAttention, el, formatFolderLabel, svgIcon,
} from "./documents-meta.js";
import { DocumentsReorg } from "./documents-reorg.js";
import { onLocaleChange, t } from "./i18n.js";
import { attachDropZone } from "./drop-overlay.js";

const $ = (id) => document.getElementById(id);
const DOC_PAGE_SIZE = 100;

export class Documents {
  constructor(setScreen, openChat = null) {
    this.setScreen = setScreen;
    this.openChat = openChat;
    this.view = "all"; // "all" | "deadlines" | "attention" | "folder" | "reorganize"
    this.folder = "";
    this.docType = "";
    this.filter = "";
    this.filterTimer = null;
    this.visibleLimit = DOC_PAGE_SIZE;
    this.docs = [];
    this.folders = [];
    this.counts = {};
    this.expanded = new Set();
    this.expandedInit = false;
    this.selected = null;
    this.openSeq = 0;
    this._refreshing = null;
    this._refreshQueued = false;
    this.loaded = false;
    this.toastTimer = null;
    this.undoAction = null;

    this.chat = new DocumentsChat({
      getDoc: () => this.detail.doc,
      openChat: (chatId) => this.openChat?.(chatId),
      onNotice: (msg) => this.notice(msg),
    });
    this.detail = new DocumentsDetail({
      getFolders: () => this.folders,
      onMove: (id, folder) => this.moveDocument(id, folder),
      onChanged: (toast) => this.afterMutation(toast),
      onOpenDoc: (id, msg) => this.openAfterVersion(id, msg),
      onDeleted: (title, id) => this.afterDelete(title, id),
      onBack: () => this.setScreen("documents"),
      onNotice: (msg) => this.notice(msg),
      onChatRender: (doc) => this.chat.render(doc),
    });
    this.reorg = new DocumentsReorg({
      onClose: () => {
        this.view = "all";
        this.folder = "";
        this.syncModeVisibility();
        this.refresh();
      },
      onApplied: (res) => this.afterReorgApplied(res),
      onNotice: (msg) => this.notice(msg),
    });
    this.wire();
    onLocaleChange(() => this.loaded && this.render());
  }

  wire() {
    $("doc-add").addEventListener("click", () => $("doc-file-input").click());
    $("doc-file-input").addEventListener("change", (ev) => {
      const files = [...(ev.target.files || [])];
      ev.target.value = "";
      this.handleFiles(files);
    });
    $("doc-export-ics").addEventListener("click", () => docsApi.exportICS().catch((err) => this.notice(err.message)));
    $("doc-filter-input").addEventListener("input", (ev) => {
      this.filter = ev.target.value;
      clearTimeout(this.filterTimer);
      this.filterTimer = setTimeout(() => { this.visibleLimit = DOC_PAGE_SIZE; this.renderHeading(); this.renderList(); }, 120);
    });
    $("doc-reorg-btn").addEventListener("click", () => this.openReorganize());
    $("doc-new-folder-btn").addEventListener("click", () => this.toggleNewFolderForm());
    $("doc-new-folder-form").addEventListener("submit", (ev) => this.createFolder(ev));
    $("doc-toast-undo").addEventListener("click", () => this.runToastUndo());
    for (const btn of document.querySelectorAll("[data-doc-view]")) {
      btn.addEventListener("click", () => {
        this.view = btn.dataset.docView;
        this.folder = "";
        this.docType = "";
        this.syncModeVisibility();
        this.refresh();
      });
    }
    const dropOpts = {
      title: () => t("docs.drop_title"),
      subtitle: () => t("docs.drop_subtitle"),
      onDrop: (files) => this.handleFiles(files),
    };
    attachDropZone($("doc-list-main"), dropOpts);
    attachDropZone($("panel-documents"), { ...dropOpts, compact: true });
  }

  async show() {
    this.loaded = true;
    this.syncModeVisibility();
    await this.refresh();
  }

  notice(msg) { const n = $("doc-notice"); n.textContent = msg || ""; n.hidden = !msg; }
  showToast(msg, undoAction = null) {
    const t = $("doc-toast");
    $("doc-toast-msg").textContent = msg;
    this.undoAction = undoAction;
    $("doc-toast-undo").hidden = !undoAction;
    t.hidden = false;
    clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => { t.hidden = true; }, 6500);
  }
  async runToastUndo() {
    const act = this.undoAction;
    this.undoAction = null;
    $("doc-toast").hidden = true;
    if (!act) return;
    try {
      await act();
      await this.refresh();
      this.showToast(t("docs.toast_undid"));
    } catch (err) {
      this.notice(err.message);
    }
  }

  syncModeVisibility() {
    const isReorg = this.view === "reorganize";
    if (isReorg) this.chat.abort(false); else this.reorg.close();
    $("doc-reorg-workspace").hidden = !isReorg;
    $("doc-list-main").hidden = isReorg;
    $("doc-detail-main").hidden = isReorg;
    $("doc-reorg-btn").setAttribute("aria-current", isReorg ? "true" : "false");
  }

  async openReorganize() {
    this.view = "reorganize";
    this.folder = "";
    this.syncModeVisibility();
    this.renderSidebarActive();
    await this.reorg.open();
  }

  refresh() {
    if (this._refreshing) {
      this._refreshQueued = true;
      return this._refreshing.then(() => (this._refreshQueued ? this.refresh() : undefined));
    }
    this._refreshQueued = false;
    this._refreshing = this.doRefresh().finally(() => { this._refreshing = null; });
    return this._refreshing;
  }

  applyListData(data) {
    this.docs = data.documents || [];
    this.folders = data.folders || [];
    this.counts = data.counts || {};
    if (!this.expandedInit) {
      for (const f of this.folders) {
        const top = f.split("/")[0];
        if (top) this.expanded.add(top);
      }
      this.expandedInit = true;
    }
  }

  render() {
    this.renderSidebar();
    if (this.view === "reorganize") { this.reorg.renderProposal(); return; }
    this.renderHeading();
    this.renderList();
  }

  async doRefresh() {
    try {
      this.notice("");
      const apiView = this.view === "reorganize" ? "all" : this.view;
      this.applyListData(await docsApi.list(apiView, this.folder, this.docType));
      if (this.view === "attention" && Number(this.counts.attention || 0) === 0) {
        this.view = "all";
        this.applyListData(await docsApi.list("all", "", ""));
      }
      this.render();
      if (this.view === "reorganize") return;
      await this.syncSelection();
    } catch (err) {
      this.notice(err.message);
    }
  }

  async syncSelection() {
    const visible = this.visibleDocs();
    if (this.selected) {
      const still = visible.find((d) => d.id === this.selected.id);
      if (still) {
        await this.open(still.id, false, this.detail.citedPage);
        return;
      }
    }
    if (visible.length > 0 && window.innerWidth > 760) {
      await this.open(visible[0].id, false, null);
    } else {
      this.selected = null;
      this.detail.clear();
      if ($("app")?.dataset.section === "documents" && $("app").dataset.screen === "document") this.setScreen("documents");
    }
  }

  renderSidebar() {
    $("doc-count-all").textContent = String(this.counts.all || 0);
    $("doc-count-deadlines").textContent = String(this.counts.deadlines || 0);
    const att = Number(this.counts.attention || 0);
    $("doc-count-attention").textContent = String(att);
    $("doc-nav-attention").hidden = att === 0;
    this.renderSidebarActive();
    const host = $("doc-folder-tree");
    host.replaceChildren();
    const tree = buildFolderTreeData(this.folders, this.counts.folders || {});
    this.renderFolderNodes(tree, host);
  }

  renderSidebarActive() {
    for (const btn of document.querySelectorAll("[data-doc-view]")) {
      const active = !this.folder && btn.dataset.docView === this.view;
      btn.setAttribute("aria-current", active ? "true" : "false");
    }
    $("doc-reorg-btn").setAttribute("aria-current", this.view === "reorganize" ? "true" : "false");
  }

  renderFolderNodes(node, container) {
    const kids = [...node.children.values()].sort((a, b) => a.name.localeCompare(b.name));
    for (const child of kids) {
      const hasKids = child.children.size > 0;
      const isExp = this.expanded.has(child.path);
      const wrap = document.createElement("div");
      const btn = el("button", "doc-tree-btn");
      btn.type = "button";
      btn.dataset.folderPath = child.path;
      btn.setAttribute("aria-current", this.view === "folder" && this.folder === child.path ? "true" : "false");
      if (hasKids) {
        const chev = el("span", "doc-chev-btn");
        chev.setAttribute("aria-expanded", String(isExp));
        chev.append(svgIcon(CHEVRON_ICON, "ic ic-xs"));
        chev.addEventListener("click", (ev) => {
          ev.stopPropagation();
          if (this.expanded.has(child.path)) this.expanded.delete(child.path);
          else this.expanded.add(child.path);
          this.renderSidebar();
        });
        btn.append(chev);
      } else {
        btn.append(el("span", "doc-chev-spacer"));
      }
      btn.append(svgIcon(FOLDER_ICON), el("span", "doc-tree-name", child.name), el("span", "doc-tree-count", String(child.count)));
      btn.addEventListener("click", () => {
        this.view = "folder";
        this.folder = child.path;
        this.docType = "";
        this.syncModeVisibility();
        this.refresh();
      });
      this.wireFolderDropTarget(btn, child.path);
      wrap.append(btn);
      if (hasKids) {
        const sub = el("div", "doc-folder-children");
        sub.hidden = !isExp;
        this.renderFolderNodes(child, sub);
        wrap.append(sub);
      }
      container.append(wrap);
    }
  }

  wireFolderDropTarget(btn, folderPath) {
    btn.addEventListener("dragover", (ev) => { if (ev.dataTransfer?.types.includes("text/tona-doc-id")) { ev.preventDefault(); btn.classList.add("is-drop-target"); } });
    btn.addEventListener("dragleave", () => btn.classList.remove("is-drop-target"));
    btn.addEventListener("drop", (ev) => {
      ev.preventDefault();
      btn.classList.remove("is-drop-target");
      const docId = ev.dataTransfer?.getData("text/tona-doc-id");
      if (docId) this.moveDocument(docId, folderPath);
    });
  }

  visibleDocs() {
    const q = this.filter.trim().toLowerCase();
    if (!q) return this.docs;
    return this.docs.filter((d) =>
      `${d.title || ""} ${d.orig_name || ""} ${d.sender || ""} ${d.folder || ""} ${d.amount || ""} ${d.summary || ""}`
        .toLowerCase()
        .includes(q),
    );
  }

  renderHeading() {
    const visible = this.visibleDocs();
    const titleEl = $("doc-list-title");
    const subEl = $("doc-list-sub");
    if (this.view === "deadlines") {
      titleEl.textContent = t("docs.deadlines");
      subEl.textContent = t("docs.sub_deadlines", { count: visible.length });
    } else if (this.view === "attention") {
      titleEl.textContent = t("docs.needs_attention");
      subEl.textContent = t("docs.sub_attention");
    } else if (this.view === "folder" && this.folder) {
      titleEl.textContent = formatFolderLabel(this.folder);
      subEl.textContent = t(visible.length === 1 ? "docs.sub_folder_one" : "docs.sub_folder_other", { count: visible.length });
    } else {
      titleEl.textContent = t("docs.all_documents");
      subEl.textContent = t(visible.length === 1 ? "docs.sub_all_one" : "docs.sub_all_other", { count: visible.length });
    }
    $("doc-export-ics").hidden = this.view !== "deadlines";
  }

  renderList() {
    const ul = $("doc-rows");
    ul.replaceChildren();
    const visible = this.visibleDocs();
    $("doc-list-empty").hidden = visible.length > 0;
    if (!visible.length) {
      $("doc-list-empty").textContent = t(this.filter ? "docs.list_empty_filter" : "docs.list_empty");
      return;
    }
    for (const d of visible.slice(0, this.visibleLimit)) ul.append(this.buildRow(d));
    if (visible.length > this.visibleLimit) {
      ul.append(buildDocMoreRow(visible.length - this.visibleLimit, () => { this.visibleLimit += DOC_PAGE_SIZE; this.renderList(); }));
    }
  }

  buildRow(d) {
    const li = el("li", "doc-row");
    li.draggable = true;
    li.dataset.docId = d.id;
    li.setAttribute("aria-current", this.selected?.id === d.id ? "true" : "false");
    li.addEventListener("dragstart", (ev) => {
      ev.dataTransfer?.setData("text/tona-doc-id", d.id);
      li.classList.add("is-dragging");
    });
    li.addEventListener("dragend", () => li.classList.remove("is-dragging"));
    li.addEventListener("click", () => this.open(d.id, true));

    const top = el("div", "doc-row-top");
    top.append(el("span", "doc-row-title", d.title || d.orig_name));
    const amt = d.amount ? `${d.amount} ${d.currency || ""}`.trim() : "";
    top.append(el("span", "doc-row-right", amt || d.doc_date || ""));

    const meta = el("div", "doc-row-meta");
    const left = el("span", "doc-row-meta-left");
    const parts = [];
    if (d.folder && (this.view !== "folder" || d.folder !== this.folder)) {
      parts.push(el("span", "doc-meta-folder", formatFolderLabel(d.folder)));
    }
    if (d.sender) {
      parts.push(el("span", "", d.sender));
    }
    parts.forEach((node, idx) => {
      if (idx > 0) left.append(el("span", "doc-meta-sep", "·"));
      left.append(node);
    });
    meta.append(left);

    const right = buildRowRightCue(d, amt);
    if (right) meta.append(right);
    li.append(top, meta);
    return li;
  }

  async open(id, switchPhone, page = null) {
    const seq = ++this.openSeq;
    try {
      const res = await docsApi.get(id);
      if (seq !== this.openSeq) return;
      this.selected = res.document;
      this.renderList();
      this.detail.setDocument(res.document, res.versions || [], page, res.file_versions || []);
      if (switchPhone && $("app")?.dataset.section === "documents") this.setScreen("document");
    } catch (err) {
      if (seq !== this.openSeq) return;
      this.notice(err.message);
    }
  }

  async moveDocument(id, folder) {
    try {
      this.notice("");
      const res = await docsApi.patch(id, { folder });
      const top = folder.split("/")[0];
      if (top) this.expanded.add(top);
      this.selected = res.document;
      await this.refresh();
      const sender = (res.document?.sender || "").trim();
      const folderLabel = formatFolderLabel(folder);
      const msg = sender ? t("docs.toast_moved_learned", { folder: folderLabel, sender }) : t("docs.toast_moved", { folder: folderLabel });
      this.showToast(msg, () => docsApi.undo(id));
    } catch (err) {
      this.notice(err.message);
    }
  }

  toggleNewFolderForm() {
    const form = $("doc-new-folder-form");
    form.hidden = !form.hidden;
    if (!form.hidden) {
      const inp = $("doc-new-folder-input");
      inp.value = "";
      inp.focus();
    }
  }

  async createFolder(ev) {
    ev.preventDefault();
    const inp = $("doc-new-folder-input");
    const raw = inp.value.trim();
    if (!raw) return;
    try {
      this.notice("");
      const res = await docsApi.createFolder(raw);
      $("doc-new-folder-form").hidden = true;
      const top = res.path.split("/")[0];
      if (top) this.expanded.add(top);
      this.view = "folder";
      this.folder = res.path;
      this.syncModeVisibility();
      await this.refresh();
      this.showToast(t("docs.toast_folder_created", { folder: formatFolderLabel(res.path) }));
    } catch (err) {
      this.notice(err.message);
    }
  }

  async handleFiles(files) {
    if (!files || !files.length) return;
    try {
      this.notice("");
      let lastDoc = null;
      let autoAttached = false;
      for (const file of files) {
        const res = await docsApi.uploadFile(file);
        lastDoc = res.document || lastDoc;
        autoAttached = Boolean(res.auto_attached);
      }
      if (this.view === "reorganize") { this.view = "all"; this.syncModeVisibility(); }
      if (lastDoc?.folder) {
        const top = lastDoc.folder.split("/")[0];
        if (top) this.expanded.add(top);
      }
      await this.refresh();
      if (lastDoc) {
        await this.open(lastDoc.id, false);
        if (autoAttached) {
          this.showToast(t("docs.ver_auto_attached_toast", { num: lastDoc.version_count || 2 }));
        } else if (docNeedsAttention(lastDoc)) {
          this.showToast(t("docs.toast_added_attention", { title: lastDoc.title || lastDoc.orig_name }));
        } else {
          this.showToast(t("docs.toast_filed", { folder: formatFolderLabel(lastDoc.folder) }), () => docsApi.undo(lastDoc.id));
        }
      }
    } catch (err) {
      this.notice(err.message);
    }
  }
  async openAfterVersion(id, msg) {
    this.selected = id ? { id } : null;
    await this.refresh();
    if (id) await this.open(id, false);
    if (msg) this.showToast(msg);
  }
  async afterMutation(toast) {
    await this.refresh();
    if (toast?.msg) this.showToast(toast.msg, toast.undoDocId ? () => docsApi.undo(toast.undoDocId) : null);
  }
  async afterDelete(title, id) {
    if (!id || this.selected?.id === id) {
      this.openSeq += 1;
      this.selected = null;
      if ($("app")?.dataset.section === "documents" && $("app").dataset.screen === "document") this.setScreen("documents");
    }
    await this.refresh();
    this.showToast(t("docs.toast_deleted", { title }));
  }
  async afterReorgApplied(res) {
    this.view = "all";
    this.folder = "";
    this.expandedInit = false;
    this.syncModeVisibility();
    await this.refresh();
    const n = Number(res?.moved_count || 0);
    this.showToast(t(n === 1 ? "docs.toast_reorg_applied_one" : "docs.toast_reorg_applied_other", { count: n }), () => docsApi.reorgUndo(res.batch_id));
  }
}
