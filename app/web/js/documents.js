// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// AI-native Documents workspace: smart views, collapsible hierarchical folder tree with drag-and-drop,
// calm hairline document list, read-first detail inspector, inline Reorganize, and per-document chat.
import { docsApi } from "./api.js";
import { DocumentsChat } from "./documents-chat.js";
import { DocumentsDetail } from "./documents-detail.js";
import {
  buildDocMoreRow, buildDocRow, buildFolderTreeData, buildFolderTreeRow,
  docNeedsAttention, el, formatFolderLabel,
} from "./documents-meta.js";
import { DocumentsReorg } from "./documents-reorg.js";
import { onLocaleChange, t } from "./i18n.js";
import { attachDropZone } from "./drop-overlay.js";
import { isAudioFile } from "./audio-transcript.js";

const $ = (id) => document.getElementById(id);
const DOC_PAGE_SIZE = 100;

// recoverAudioWithBrowser handles a recording the engine could not read (AAC on Linux): the page decodes it and adds the
// 16 kHz WAV as the next version of the document, which is then transcribed. Returns null when nothing applies or the
// browser cannot read the file either (the document keeps the engine's plain message).
async function recoverAudioWithBrowser(res, file) {
  const doc = res?.document;
  if (!doc || doc.state !== "failed" || !isAudioFile(file)) return null;
  try {
    const { decodeToWav16k } = await import("./audio-browser-decode.js");
    return await docsApi.uploadVersion(doc.id, await decodeToWav16k(file), "Read in the browser");
  } catch {
    return null;
  }
}

// uploadAll sends every file; one bad file must not drop the rest, and its error names it.
async function uploadAll(files) {
  const out = { lastDoc: null, autoAttached: false, failures: [] };
  for (const file of files) {
    try {
      let res = await docsApi.uploadFile(file);
      res = (await recoverAudioWithBrowser(res, file)) || res;
      out.lastDoc = res.document || out.lastDoc;
      out.autoAttached = Boolean(res.auto_attached);
    } catch (err) {
      out.failures.push(`${file.name}: ${err.message}`);
    }
  }
  return out;
}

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
      openDocument: (id, page) => this.open(id, true, page),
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

  dropChat(chatId) {
    this.chat.dropChat(chatId);
  }

  syncModeVisibility() {
    const isReorg = this.view === "reorganize";
    if (isReorg) this.chat.abort(false); else this.reorg.close();
    const root = $("view-documents");
    if (root) root.dataset.view = this.view;
    $("doc-reorg-workspace").hidden = !isReorg;
    $("doc-list-main").hidden = isReorg;
    $("doc-detail-main").hidden = isReorg;
    $("doc-reorg-btn").setAttribute("aria-current", isReorg ? "true" : "false");
  }

  async openReorganize() {
    this.view = "reorganize";
    this.folder = "";
    this.notice("");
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
    const active = document.activeElement;
    const focusToggle = active?.closest?.("#doc-folder-tree [data-folder-toggle]")?.dataset.folderToggle || "";
    const focusFolder = active?.closest?.("#doc-folder-tree [data-folder-path]")?.dataset.folderPath || "";
    host.replaceChildren();
    const tree = buildFolderTreeData(this.folders, this.counts.folders || {});
    this.renderFolderNodes(tree, host);
    if (focusToggle) {
      [...host.querySelectorAll("[data-folder-toggle]")].find((b) => b.dataset.folderToggle === focusToggle)?.focus({ preventScroll: true });
    } else if (focusFolder) {
      [...host.querySelectorAll("[data-folder-path]")].find((b) => b.dataset.folderPath === focusFolder)?.focus({ preventScroll: true });
    }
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
      wrap.append(buildFolderTreeRow(child, {
        hasKids,
        isExp,
        isCurrent: this.view === "folder" && this.folder === child.path,
        onToggle: (path) => {
          if (this.expanded.has(path)) this.expanded.delete(path); else this.expanded.add(path);
          this.renderSidebar();
        },
        onOpen: (path) => {
          this.view = "folder";
          this.folder = path;
          this.docType = "";
          this.syncModeVisibility();
          this.refresh();
        },
        onDrop: (docId, path) => this.moveDocument(docId, path),
      }));
      if (hasKids) {
        const sub = el("div", "doc-folder-children");
        sub.hidden = !isExp;
        this.renderFolderNodes(child, sub);
        wrap.append(sub);
      }
      container.append(wrap);
    }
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
    const focusDocId = document.activeElement?.closest?.("#doc-rows [data-doc-id]")?.dataset.docId || "";
    ul.replaceChildren();
    const visible = this.visibleDocs();
    $("doc-list-empty").hidden = visible.length > 0;
    if (!visible.length) {
      $("doc-list-empty").textContent = t(this.filter ? "docs.list_empty_filter" : "docs.list_empty");
      return;
    }
    const rowOpts = { selectedId: this.selected?.id || "", view: this.view, folder: this.folder, onOpen: (id) => this.open(id, true) };
    for (const d of visible.slice(0, this.visibleLimit)) ul.append(buildDocRow(d, rowOpts));
    if (visible.length > this.visibleLimit) {
      ul.append(buildDocMoreRow(visible.length - this.visibleLimit, () => { this.visibleLimit += DOC_PAGE_SIZE; this.renderList(); }));
    }
    if (focusDocId && ul.offsetParent !== null) {
      [...ul.querySelectorAll("[data-doc-id]")].find((li) => li.dataset.docId === focusDocId)?.focus({ preventScroll: true });
    }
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
      const { lastDoc, autoAttached, failures } = await uploadAll(files);
      if (this.view === "reorganize") { this.view = "all"; this.syncModeVisibility(); }
      if (lastDoc?.folder) {
        const top = lastDoc.folder.split("/")[0];
        if (top) this.expanded.add(top);
      }
      await this.refresh();
      if (failures.length) this.notice(failures.join("\n"));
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
