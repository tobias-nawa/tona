// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Notes tab: the page tree on the left, the editor and the rendered page in the middle, backlinks and versions
// under the page. Everything works without the engine. Page text only ever reaches the screen through the renderer
// of markdown.js (DOM nodes) or as the value of the textarea.
import { notesApi as api, sourcesApi } from "./api.js";
import { DictationController } from "./audio-dictate.js";
import { isAudioFile } from "./audio-transcript.js";
import { attachDropZone, attachFilesToNote } from "./drop-overlay.js";
import { renderMarkdown } from "./markdown.js";
import { NotesChat } from "./notes-chat.js";
import { askDirty, askName, confirmDelete } from "./notes-dialogs.js";
import { flatten, journalNodes, linkRow, pathLine, searchNodes, treeNodes, versionNodes } from "./notes-view.js";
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
    this.chat = new NotesChat({ page: () => (this.page ? this.page.path : ""), changed: () => this.afterModel(), screen });
    this.wire();
  }

  wire() {
    $("note-new").addEventListener("click", () => this.create());
    $("note-search").addEventListener("input", () => this.drawTree());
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
    $("note-versions-open").addEventListener("click", () => this.openVersions());
    $("note-versions-close").addEventListener("click", () => $("note-versions-dialog").close());
    $("note-back").addEventListener("click", async () => (await this.settle()) && this.screen("notes"));
    $("note-vback").addEventListener("click", () => this.render());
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
      title: "Drop files to attach to this note",
      subtitle: () => (this.page ? `Saves to Sources and links to ${this.page.name}` : "Open or create a page first to attach files"),
      onDrop: (files) => this.handleDrop(files),
    });
  }

  handleDrop(files) {
    return attachFilesToNote(files, {
      isAudio: isAudioFile, onAudio: this.onAudioFile, getPage: () => this.page,
      isDirtyEdit: () => this.editing && this.dirty, getEditor: () => $("note-editor").value,
      appendEditor: (next) => { $("note-editor").value = next; this.edited(); },
      uploadSource: (f) => sourcesApi.upload(f), attachSource: (p, id) => api.attachSource(p, id),
      onAttached: (pg) => { this.page = pg; this.dirty = false; this.render(); this.versions(); },
      notice: (m) => this.notice(m), setStatus: (m) => { $("note-status").textContent = m; }, fail: (e) => this.fail(e),
    });
  }

  downloadSource(id, name) {
    sourcesApi.download(id, name).catch((err) => this.fail(err));
  }

  // show is called when the Notes tab opens.
  async show() {
    if (!this.loaded) {
      await this.loadTree();
      await this.chat.load();
    }
  }

  // afterModel redraws the tree and the open page after the chat may have changed the notes; text being edited stays.
  async afterModel() {
    await this.loadTree();
    const path = this.page && this.page.path;
    if (!path || this.dirty) {
      return;
    }
    if (flatten(this.tree).some((n) => n.path === path)) {
      await this.load(path, this.editing, false);
    } else {
      this.clear();
    }
  }

  async undoMark() {
    try {
      await api.undoTask(this.page.edit.task);
      await this.afterModel();
    } catch (err) {
      this.fail(err);
    }
  }

  notice(text) {
    const n = $("note-notice");
    n.textContent = text;
    n.hidden = !text;
  }

  fail(err) {
    this.notice(err.message || String(err));
  }

  async loadTree() {
    try {
      const { tree, skipped = [] } = await api.tree();
      this.tree = tree;
      this.loaded = true;
      const note = $("notes-skipped");
      note.hidden = skipped.length === 0;
      note.textContent = skipped.length ? `${skipped.length} entries in the folder are not shown (links or odd names).` : "";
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
      open: (p) => this.open(p),
      toggle: (p) => {
        this.collapsed.has(p) ? this.collapsed.delete(p) : this.collapsed.add(p);
        this.drawTree();
      },
    };
    const query = $("note-search").value.trim();
    $("note-tree").replaceChildren(query ? searchNodes(this.tree, query, ui) : treeNodes(this.tree, ui));
  }

  // settle asks what to do with unsaved changes; false means the caller stops.
  async settle() {
    if (!this.dirty) {
      return true;
    }
    const answer = await askDirty();
    if (answer === "save") {
      return this.save();
    }
    if (answer === "discard") {
      this.dirty = false;
      this.editing = false;
      return true;
    }
    return false;
  }

  async open(path) {
    if (!(await this.settle())) {
      return;
    }
    await this.load(path);
  }

  // show false redraws the page without taking the phone to it (the chat about the notes stays on screen)
  async load(path, editing = false, show = true) {
    try {
      this.page = await api.page(path);
      this.dirty = false;
      this.editing = editing;
      this.notice("");
      this.render();
      if (show) {
        this.screen("note");
      }
      this.drawTree();
      this.versions();
      if (editing) {
        $("note-editor").focus();
      }
    } catch (err) {
      this.fail(err);
      if (err.status === 404) {
        await this.loadTree();
      }
    }
  }

  // clear shows the empty state, after the open page is gone.
  clear() {
    this.page = null;
    this.dirty = false;
    this.editing = false;
    $("note-body").hidden = true;
    $("note-empty").hidden = false;
    this.drawTree();
  }

  // render shows the page, rendered, or the editor when editing.
  render() {
    const p = this.page;
    $("note-empty").hidden = true;
    $("note-body").hidden = false;
    $("note-title").textContent = p.name;
    $("note-path-text").textContent = pathLine(p.path);
    syncScopeButton("note-scope", "note-scope-label", p.scope === "local", "note");
    $("note-vbanner").hidden = true;
    $("note-mark").hidden = !p.edit;
    $("note-mark-text").textContent = p.edit ? `Changed by tona: ${p.edit.label}` : "";
    this.links = new Map(p.links.map((l) => [l.raw, l]));
    $("note-editor").value = p.text;
    $("note-view").replaceChildren(
      renderMarkdown(p.text, this.links, (path) => this.open(path), (id, name) => this.downloadSource(id, name)),
    );
    this.rows();
    this.mode();
  }

  async toggleScope() {
    if (!this.page) return;
    try {
      this.page = await api.setScope(this.page.path, this.page.scope === "local" ? "shared" : "local");
      syncScopeButton("note-scope", "note-scope-label", this.page.scope === "local", "note");
      await this.loadTree();
    } catch (err) { this.fail(err); }
  }

  // rows fills the two link rows at the bottom: pages under this page, and pages that link here.
  rows() {
    const open = (path) => this.open(path);
    const node = flatten(this.tree).find((n) => n.path === this.page.path);
    const kids = flatten(this.tree).filter((n) => n.depth === (node ? node.depth : 0) + 1 && n.path.startsWith(`${this.page.path}/`));
    $("note-kids").hidden = kids.length === 0;
    $("note-kids-name").textContent = this.page.name;
    linkRow($("note-kids-list"), kids.map((k) => k.path), open, "");
    linkRow($("note-backlinks"), this.page.backlinks.map((r) => r.path), open, "No page links here yet.");
  }

  // mode switches the one column between the rendered page and the editor.
  mode() {
    const e = this.editing;
    $("note-view").hidden = e;
    $("note-editor").hidden = !e;
    for (const id of ["note-save", "note-done", "note-mic-btn"]) {
      $(id).hidden = !e;
    }
    if (!e) {
      this.dictate?.cancel();
    }
    for (const id of ["note-edit", "note-rename", "note-move", "note-delete"]) {
      $(id).hidden = e;
    }
    $("note-status").textContent = e && this.dirty ? "Unsaved changes" : "";
    $("note-save").disabled = !this.dirty;
  }

  edit() {
    this.editing = true;
    this.mode();
    $("note-editor").focus();
  }

  // done leaves the editor, asking what to do with unsaved changes.
  async done() {
    if (!(await this.settle())) {
      return;
    }
    this.editing = false;
    this.render();
  }

  edited() {
    this.dirty = $("note-editor").value !== this.page.text;
    this.mode();
  }

  async save() {
    if (!this.page) {
      return false;
    }
    try {
      this.page = await api.save(this.page.path, $("note-editor").value, this.page.rev);
      this.dirty = false;
      this.notice("");
      this.render();
      this.versions();
      return true;
    } catch (err) {
      this.fail(err);
      return false;
    }
  }

  async versions() {
    const path = this.page.path;
    try {
      const { versions } = await api.versions(path);
      if (this.page && this.page.path === path) {
        $("note-versions-count").textContent = `${versions.length} version${versions.length === 1 ? "" : "s"}`;
        $("note-versions").replaceChildren(
          ...versionNodes(versions, { view: (v) => this.viewVersion(v), restore: (v) => this.restoreVersion(v) }),
        );
      }
    } catch (err) {
      this.fail(err);
    }
  }

  openVersions() {
    $("note-versions-dialog").showModal();
  }

  async viewVersion(v) {
    if (!(await this.settle())) {
      return;
    }
    try {
      const { text } = await api.version(this.page.path, v.id);
      this.editing = false;
      this.mode();
      $("note-view").replaceChildren(renderMarkdown(text, this.links, (path) => this.open(path)));
      $("note-vbanner-text").textContent = `Version from ${new Date(v.time).toLocaleString()}. Not saved as the page.`;
      $("note-vbanner").hidden = false;
      $("note-versions-dialog").close();
    } catch (err) {
      this.fail(err);
    }
  }

  async restoreVersion(v) {
    if (!(await this.settle())) {
      return;
    }
    try {
      this.page = await api.restore(this.page.path, v.id);
      $("note-versions-dialog").close();
      this.render();
      this.versions();
    } catch (err) {
      this.fail(err);
    }
  }

  parentOf() {
    return this.page && this.page.path.includes("/") ? this.page.path.slice(0, this.page.path.lastIndexOf("/")) : "";
  }

  async create() {
    if (!(await this.settle())) {
      return;
    }
    const sel = this.page ? this.page.path : "";
    const a = await askName({ title: "New page", button: "Create", name: "", parents: this.tree, selected: sel });
    if (!a) {
      return;
    }
    try {
      const page = await api.create(a.parent, a.name, "");
      await this.loadTree();
      await this.load(page.path, true);
    } catch (err) {
      this.fail(err);
    }
  }

  async rename() {
    if (!(await this.settle())) {
      return;
    }
    const a = await askName({ title: "Rename page", button: "Rename", name: this.page.name, parents: null });
    if (a) {
      await this.relocate(() => api.rename(this.page.path, a.name));
    }
  }

  async move() {
    if (!(await this.settle())) {
      return;
    }
    const a = await askName({
      title: "Move page", button: "Move", name: null, parents: this.tree, skip: this.page.path, selected: this.parentOf(),
    });
    if (a) {
      await this.relocate(() => api.move(this.page.path, a.parent));
    }
  }

  async relocate(call) {
    try {
      const { path } = await call();
      await this.loadTree();
      await this.load(path);
    } catch (err) {
      this.fail(err);
    }
  }

  kids() {
    return flatten(this.tree).filter((n) => n.path.startsWith(`${this.page.path}/`)).length;
  }

  async remove() {
    if (!(await this.settle())) {
      return;
    }
    const n = this.kids();
    const text = n > 0
      ? `This also deletes ${n} child page${n === 1 ? "" : "s"}. History can bring them back.`
      : "The page goes to History, which can bring it back.";
    if (!(await confirmDelete(text))) {
      return;
    }
    try {
      await api.remove(this.page.path, n > 0);
      this.clear();
      await this.loadTree();
      this.screen("notes");
    } catch (err) {
      this.fail(err);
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
      this.screen("notes");
    }
  }

  async undo() {
    if (!(await this.settle())) {
      return;
    }
    try {
      await api.undo();
      await this.reopen();
    } catch (err) {
      this.fail(err.status === 404 ? new Error("Nothing to undo.") : err);
    }
  }

  async history() {
    if (!(await this.settle())) {
      return;
    }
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
    } catch (err) {
      this.fail(err);
    }
  }

  async act(call) {
    try {
      await call();
      $("note-history-error").hidden = true;
      await this.reopen();
    } catch (err) {
      $("note-history-error").textContent = err.message;
      $("note-history-error").hidden = false;
    }
    await this.drawJournal();
  }
}
