// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Notes tab: page tree, editor and rendered page, backlinks and versions. Works without the engine. Page text only
// reaches the screen through the renderer of markdown.js (DOM nodes) or as the value of the textarea.
import { notesApi as api, sourcesApi } from "./api.js";
import { DictationController } from "./audio-dictate.js";
import { isAudioFile } from "./audio-transcript.js";
import { attachDropZone, attachFilesToNote } from "./drop-overlay.js";
import { onLocaleChange, t } from "./i18n.js";
import { renderMarkdown } from "./markdown.js";
import { adoptChangedRev, noteErrorText } from "./notes-conflict.js";
import { NotesChat } from "./notes-chat.js";
import { askDirty, askName, confirmDelete } from "./notes-dialogs.js";
import { BodyFinder } from "./notes-find.js";
import { NotesHistory } from "./notes-history.js";
import { flatten, journalNodes, linkRow, pathLine, searchNodes, treeNodes } from "./notes-view.js";
import { syncScopeButton } from "./scope.js";

const $ = (id) => document.getElementById(id);

export class Notes {
  constructor(screen, onAudioFile = null) {
    this.screen = screen; // screen(name) of main.js: "notes" is the tree, "note" the page (phone)
    this.onAudioFile = onAudioFile;
    this.tree = [];
    this.page = null;
    this.dirty = false;
    this.editing = false;
    this.loaded = false;
    this.collapsed = new Set();
    this.links = new Map();
    this.searchTimer = null; this.finder = new BodyFinder(() => this.drawTree());
    this.treeLimit = 100;
    this.searchLimit = 100;
    this.loadSeq = 0;
    this.versionsSeq = 0;
    this.chat = new NotesChat({ page: () => (this.page ? this.page.path : ""), changed: () => this.afterModel(), screen });
    this.versionHistory = new NotesHistory({
      settle: () => this.settle(),
      refreshVersions: () => this.versions(),
      exitEdit: () => { this.editing = false; this.mode(); },
      renderSnapshot: (text) => this.renderPageView(text),
      onRestore: (v) => this.restoreVersion(v),
      onExit: () => this.page && this.renderPageView(this.page.text),
      onError: (err) => this.fail(err),
    });
    this.wire();
    onLocaleChange(() => this.refreshLocale());
  }

  wire() {
    $("note-new").addEventListener("click", () => this.create());
    $("note-search").addEventListener("input", () => {
      clearTimeout(this.searchTimer);
      this.searchTimer = setTimeout(() => { this.searchLimit = 100; this.finder.ask($("note-search").value.trim()); this.drawTree(); }, 120);
    });
    $("note-edit").addEventListener("click", () => this.edit());
    $("note-ask").addEventListener("click", () => this.screen("notechat"));
    $("note-mark-undo").addEventListener("click", () => this.undoMark());
    $("note-save").addEventListener("click", () => this.save());
    $("note-done").addEventListener("click", () => this.done());
    $("note-rename").addEventListener("click", () => this.rename());
    $("note-move").addEventListener("click", () => this.move());
    $("note-delete").addEventListener("click", () => this.remove());
    $("note-scope")?.addEventListener("click", () => this.toggleScope());
    $("note-undo").addEventListener("click", () => this.undo());
    $("note-history").addEventListener("click", () => this.history());
    $("note-history-close").addEventListener("click", () => $("note-history-dialog").close());
    $("note-versions-open").addEventListener("click", () => this.versionHistory.toggle());
    $("note-back").addEventListener("click", async () => (await this.settle()) && $("app")?.dataset.section === "notes" && this.screen("notes"));
    this.versionHistory.wire();
    const editor = $("note-editor");
    editor.addEventListener("input", () => this.edited());
    editor.addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.key === "s") {
        ev.preventDefault();
        this.save();
      }
    });
    this.dictate = new DictationController({
      button: $("note-mic-btn"),
      bar: $("note-rec-bar"),
      statusEl: $("note-rec-status"),
      stopBtn: $("note-rec-stop"),
      cancelBtn: $("note-rec-cancel"),
      target: editor,
      onError: (msg) => this.notice(msg),
    });
    attachDropZone($("note-main"), {
      title: () => t("notes.drop_title"),
      subtitle: () => (this.page ? t("notes.drop_subtitle_page", { name: this.page.name }) : t("notes.drop_subtitle_empty")),
      onDrop: (files) => this.handleDrop(files),
    });
  }

  handleDrop(files) {
    const seq = this.loadSeq, targetPath = this.page ? this.page.path : "";
    const isLocal = this.page?.scope === "local";
    const uploadOpts = isLocal && targetPath ? { scope: "local", scopeOwner: targetPath } : undefined;
    const isCurrent = () => seq === this.loadSeq && Boolean(this.page) && this.page.path === targetPath;
    return attachFilesToNote(files, {
      isAudio: isAudioFile, onAudio: this.onAudioFile, getPage: () => this.page, isCurrent,
      isDirtyEdit: () => this.editing && this.dirty, getEditor: () => $("note-editor").value,
      appendEditor: (next) => { if (!isCurrent()) return; $("note-editor").value = next; this.edited(); },
      uploadSource: (f) => sourcesApi.upload(f, uploadOpts), attachSource: (p, id) => api.attachSource(p, id),
      onAttached: (pg) => { if (!isCurrent()) return; this.page = pg; this.dirty = false; this.render(); this.versions(); },
      notice: (m) => { if (!targetPath || isCurrent()) this.notice(m); },
      setStatus: (m) => { if (isCurrent()) $("note-status").textContent = m; },
      fail: (e) => { if (!targetPath || isCurrent()) this.fail(e); },
    });
  }

  downloadSource(id, name) { sourcesApi.download(id, name).catch((err) => this.fail(err)); }

  // show is called when the Notes tab opens.
  async show() {
    if (!this.loaded) { await this.loadTree(); await this.chat.load(); }
  }

  // afterModel redraws the tree and the open page after the chat may have changed the notes; text being edited stays.
  async afterModel() {
    await this.loadTree();
    const path = this.page && this.page.path;
    if (!path || this.dirty) return;
    if (flatten(this.tree).some((n) => n.path === path)) await this.load(path, this.editing, false);
    else {
      this.clear();
      if ($("app")?.dataset.section === "notes" && $("app").dataset.screen === "note") this.screen("notes");
    }
  }

  async undoMark() {
    try { await api.undoTask(this.page.edit.task); await this.afterModel(); } catch (err) { this.fail(err); }
  }

  notice(text) {
    const n = $("note-notice");
    n.textContent = text;
    n.hidden = !text;
  }

  fail(err) { this.notice(noteErrorText(err)); }

  async loadTree() {
    try {
      const { tree, skipped = [] } = await api.tree();
      this.tree = tree;
      this.loaded = true;
      const note = $("notes-skipped");
      note.hidden = skipped.length === 0;
      note.textContent = skipped.length ? t("notes.skipped_entries", { count: skipped.length }) : "";
      this.drawTree();
    } catch (err) {
      this.fail(err);
    }
  }

  drawTree() {
    $("note-tree-empty").hidden = this.tree.length > 0;
    const ui = {
      current: this.page && this.page.path,
      collapsed: this.collapsed,
      treeLimit: this.treeLimit,
      searchLimit: this.searchLimit, bodyHits: this.finder.hits($("note-search").value.trim()),
      showMoreTree: () => { this.treeLimit += 100; this.drawTree(); },
      showMoreSearch: () => { this.searchLimit += 100; this.drawTree(); },
      open: (p) => this.open(p),
      toggle: (p) => { this.collapsed.has(p) ? this.collapsed.delete(p) : this.collapsed.add(p); this.drawTree(); },
    };
    const query = $("note-search").value.trim();
    $("note-tree").replaceChildren(query ? searchNodes(this.tree, query, ui) : treeNodes(this.tree, ui));
  }

  // settle asks what to do with unsaved changes; false means the caller stops.
  async settle() {
    if (!this.dirty) return true;
    const answer = await askDirty();
    if (answer === "save") return this.save();
    if (answer === "discard") {
      this.dirty = false;
      this.editing = false;
      $("note-editor").value = this.page ? this.page.text : "";
      this.mode();
      return true;
    }
    return false;
  }

  async open(path) {
    if (!(await this.settle())) return;
    await this.load(path);
  }

  // show false redraws the page without taking the phone to it (the chat about the notes stays on screen)
  async load(path, editing = false, show = true) {
    const seq = ++this.loadSeq;
    try {
      const page = await api.page(path);
      if (seq !== this.loadSeq) return;
      const pageChanged = (this.page?.path || "") !== page.path;
      if (pageChanged) this.dictate?.cancel();
      this.page = page;
      this.dirty = false;
      this.editing = editing;
      this.notice("");
      this.render();
      if (show && $("app")?.dataset.section === "notes") this.screen("note");
      this.drawTree();
      this.versions();
      if (pageChanged) this.chat.load(page.path);
      if (editing) $("note-editor").focus();
    } catch (err) {
      if (seq !== this.loadSeq) return;
      this.fail(err);
      if (err.status === 404) await this.loadTree();
    }
  }

  // clear shows the empty state, after the open page is gone.
  clear() {
    this.loadSeq += 1;
    this.versionsSeq += 1;
    this.dictate?.cancel();
    this.versionHistory.reset();
    this.page = null;
    this.dirty = false;
    this.editing = false;
    $("note-body").hidden = true;
    $("note-empty").hidden = false;
    this.drawTree();
    this.chat.load("");
  }

  renderPageView(text) {
    $("note-view").replaceChildren(
      renderMarkdown(text, this.links, (path) => this.open(path), (id, name) => this.downloadSource(id, name)),
    );
  }

  // render shows the page, rendered, or the editor when editing.
  render(preserveEditor = false) {
    const p = this.page;
    this.versionHistory.close(false, p.path);
    $("note-empty").hidden = true;
    $("note-body").hidden = false;
    $("note-title").textContent = p.name;
    $("note-path-text").textContent = pathLine(p.path);
    syncScopeButton("note-scope", "note-scope-label", p.scope === "local", "note");
    $("note-mark").hidden = !p.edit;
    $("note-mark-text").textContent = p.edit ? t("notes.changed_by_tona", { label: p.edit.label }) : "";
    this.links = new Map(p.links.map((l) => [l.raw, l]));
    if (!preserveEditor) $("note-editor").value = p.text;
    this.renderPageView(p.text);
    this.rows();
    this.mode();
  }

  refreshLocale() {
    if (this.loaded) this.drawTree();
    if (!this.page) return;
    $("note-title").textContent = this.page.name;
    syncScopeButton("note-scope", "note-scope-label", this.page.scope === "local", "note");
    $("note-mark-text").textContent = this.page.edit ? t("notes.changed_by_tona", { label: this.page.edit.label }) : "";
    this.rows();
    this.mode();
  }

  async toggleScope() {
    if (!this.page) return;
    const seq = this.loadSeq, targetPath = this.page.path;
    try {
      const updated = await api.setScope(targetPath, this.page.scope === "local" ? "shared" : "local");
      if (seq === this.loadSeq && this.page && this.page.path === targetPath) {
        this.page = updated;
        syncScopeButton("note-scope", "note-scope-label", updated.scope === "local", "note");
        this.chat.load(this.page.path);
      }
      await this.loadTree();
    } catch (err) {
      if (seq === this.loadSeq && this.page && this.page.path === targetPath) this.fail(err);
    }
  }

  // rows fills the two link rows at the bottom: pages under this page, and pages that link here.
  rows() {
    const open = (path) => this.open(path);
    const node = flatten(this.tree).find((n) => n.path === this.page.path);
    const kids = flatten(this.tree).filter((n) => n.depth === (node ? node.depth : 0) + 1 && n.path.startsWith(`${this.page.path}/`));
    $("note-kids").hidden = kids.length === 0;
    $("note-kids-name").textContent = this.page.name;
    linkRow($("note-kids-list"), kids.map((k) => k.path), open, "");
    linkRow($("note-backlinks"), this.page.backlinks.map((r) => r.path), open, t("notes.no_backlinks"));
  }

  // mode switches the one column between the rendered page and the editor.
  mode() {
    const e = this.editing;
    $("note-view").hidden = e;
    $("note-editor").hidden = !e;
    for (const id of ["note-save", "note-done", "note-mic-btn"]) $(id).hidden = !e;
    if (!e) this.dictate?.cancel();
    for (const id of ["note-edit", "note-rename", "note-move", "note-delete"]) $(id).hidden = e;
    $("note-status").textContent = e && this.dirty ? t("notes.unsaved_title") : "";
    $("note-save").disabled = !this.dirty;
  }

  edit() {
    this.versionHistory.close(false);
    this.editing = true;
    this.mode();
    $("note-editor").focus();
  }

  // done leaves the editor, asking what to do with unsaved changes.
  async done() {
    const seq = this.loadSeq, targetPath = this.page ? this.page.path : "";
    if (!(await this.settle()) || this.dirty) return;
    if (seq !== this.loadSeq || !this.page || this.page.path !== targetPath) return;
    this.editing = false;
    this.render();
  }

  edited() {
    if (!this.page) return;
    this.dirty = $("note-editor").value !== this.page.text;
    this.mode();
  }

  async save() {
    if (!this.page) return false;
    const path = this.page.path;
    const savedText = $("note-editor").value;
    const loadSeq = this.loadSeq;
    try {
      const saved = await api.save(path, savedText, this.page.rev);
      if (loadSeq !== this.loadSeq || !this.page || this.page.path !== path) return false;
      this.page = saved;
      const currentText = $("note-editor").value;
      const changed = currentText !== savedText;
      this.dirty = changed;
      this.notice("");
      this.render(changed);
      this.versions();
      return true;
    } catch (err) {
      if (loadSeq !== this.loadSeq || !this.page || this.page.path !== path) return false;
      if (err.status !== 409 || err.code !== "changed") this.fail(err);
      else await adoptChangedRev(this, path, loadSeq, $("note-editor"));
      return false;
    }
  }

  async versions() {
    if (!this.page) return false;
    const path = this.page.path;
    const seq = ++this.versionsSeq;
    const loadSeq = this.loadSeq;
    try {
      const { versions } = await api.versions(path);
      if (seq !== this.versionsSeq || loadSeq !== this.loadSeq || !this.page || this.page.path !== path) return false;
      this.versionHistory.setVersions(path, versions);
      return true;
    } catch (err) {
      if (seq === this.versionsSeq && loadSeq === this.loadSeq && this.page && this.page.path === path) this.fail(err);
      return false;
    }
  }

  async restoreVersion(v) {
    if (!this.page || !(await this.settle())) return;
    const seq = this.loadSeq, targetPath = this.page.path;
    try {
      const updated = await api.restore(targetPath, v.id);
      if (seq !== this.loadSeq || !this.page || this.page.path !== targetPath) return;
      this.page = updated;
      this.versionHistory.close(false);
      this.render();
      await this.versions();
    } catch (err) {
      if (seq === this.loadSeq && this.page && this.page.path === targetPath) this.fail(err);
    }
  }

  parentOf() {
    return this.page && this.page.path.includes("/") ? this.page.path.slice(0, this.page.path.lastIndexOf("/")) : "";
  }

  async create() {
    if (!(await this.settle())) return;
    const sel = this.page ? this.page.path : "";
    const a = await askName({ title: t("notes.new_page"), button: t("common.create"), name: "", parents: this.tree, selected: sel });
    if (!a) return;
    try {
      const page = await api.create(a.parent, a.name, "");
      await this.loadTree();
      await this.load(page.path, true);
    } catch (err) { this.fail(err); }
  }

  samePage(seq, path) {
    return seq === this.loadSeq && Boolean(path) && this.page?.path === path;
  }

  async rename() {
    const seq = this.loadSeq, targetPath = this.page?.path;
    if (!targetPath || !(await this.settle()) || !this.samePage(seq, targetPath)) return;
    const a = await askName({ title: t("notes.rename_page"), button: t("common.rename"), name: this.page.name, parents: null });
    if (a && this.samePage(seq, targetPath)) await this.relocate(seq, targetPath, () => api.rename(targetPath, a.name));
  }

  async move() {
    const seq = this.loadSeq, targetPath = this.page?.path;
    if (!targetPath || !(await this.settle()) || !this.samePage(seq, targetPath)) return;
    const a = await askName({
      title: t("notes.move_page"), button: t("common.move"), name: null, parents: this.tree, skip: targetPath, selected: this.parentOf(),
    });
    if (a && this.samePage(seq, targetPath)) await this.relocate(seq, targetPath, () => api.move(targetPath, a.parent));
  }

  async relocate(seq, targetPath, call) {
    try {
      const { path } = await call();
      await this.loadTree();
      if (this.samePage(seq, targetPath)) await this.load(path);
    } catch (err) {
      if (this.samePage(seq, targetPath)) this.fail(err);
    }
  }

  kids(path = this.page?.path) {
    return path ? flatten(this.tree).filter((n) => n.path.startsWith(`${path}/`)).length : 0;
  }

  async remove() {
    const seq = this.loadSeq, targetPath = this.page?.path;
    if (!targetPath || !(await this.settle()) || !this.samePage(seq, targetPath)) return;
    const n = this.kids(targetPath);
    const text = n > 0
      ? t(n === 1 ? "notes.delete_with_children_one" : "notes.delete_with_children_other", { count: n })
      : t("notes.delete_single");
    if (!(await confirmDelete(text)) || !this.samePage(seq, targetPath)) return;
    try {
      await api.remove(targetPath, n > 0);
      const stillHere = this.samePage(seq, targetPath);
      if (stillHere) this.clear();
      const clearSeq = this.loadSeq;
      await this.loadTree();
      if (stillHere && clearSeq === this.loadSeq && $("app")?.dataset.section === "notes") this.screen("notes");
    } catch (err) {
      if (this.samePage(seq, targetPath)) this.fail(err);
    }
  }

  // reopen redraws the tree and the open page after an undo or a restore changed the pages.
  async reopen() {
    await this.loadTree();
    const path = this.page && this.page.path;
    if (path && flatten(this.tree).some((n) => n.path === path)) {
      await this.load(path);
    } else {
      this.clear();
      if ($("app")?.dataset.section === "notes") this.screen("notes");
    }
  }

  async undo() {
    if (!(await this.settle())) return;
    try {
      await api.undo();
      await this.reopen();
    } catch (err) { this.fail(err.status === 404 ? new Error(t("notes.nothing_to_undo")) : err); }
  }

  async history() {
    if (!(await this.settle())) return;
    const dialog = $("note-history-dialog");
    const actions = {
      undo: async () => this.act(() => api.undo()),
      restore: async (e) => this.act(() => api.untrash(e.id)),
    };
    this.drawJournal = async () => {
      const { entries } = await api.journal();
      $("note-journal").replaceChildren(...journalNodes(entries, actions));
    };
    try {
      await this.drawJournal();
      dialog.showModal();
    } catch (err) { this.fail(err); }
  }

  async act(call) {
    const showErr = (err) => { $("note-history-error").textContent = noteErrorText(err); $("note-history-error").hidden = false; };
    try {
      await call();
      $("note-history-error").hidden = true;
      await this.reopen();
    } catch (err) { showErr(err); }
    try { await this.drawJournal(); } catch (err) { showErr(err); }
  }
}
