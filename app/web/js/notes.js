// The Notes tab: the page tree on the left, the editor and the rendered page in the middle, backlinks and versions
// under the page. Everything works without the engine. Page text only ever reaches the screen through the renderer
// of markdown.js (DOM nodes) or as the value of the textarea.
import { notesApi as api } from "./api.js";
import { renderMarkdown } from "./markdown.js";
import { askDirty, askName, confirmDelete } from "./notes-dialogs.js";
import { backlinkNodes, flatten, journalNodes, treeNodes, versionNodes } from "./notes-view.js";

const $ = (id) => document.getElementById(id);
const PREVIEW_MS = 150;
const LINKS_MS = 400;

export class Notes {
  constructor(screen) {
    this.screen = screen; // screen(name) of main.js: "notes" is the tree, "note" the page (phone)
    this.tree = [];
    this.page = null;
    this.dirty = false;
    this.loaded = false;
    this.links = new Map();
    this.timers = { preview: 0, links: 0 };
    this.seq = 0;
    this.wire();
  }

  wire() {
    $("note-new").addEventListener("click", () => this.create());
    $("note-save").addEventListener("click", () => this.save());
    $("note-rename").addEventListener("click", () => this.rename());
    $("note-move").addEventListener("click", () => this.move());
    $("note-delete").addEventListener("click", () => this.remove());
    $("note-undo").addEventListener("click", () => this.undo());
    $("note-history").addEventListener("click", () => this.history());
    $("note-history-close").addEventListener("click", () => $("note-history-dialog").close());
    $("note-back").addEventListener("click", async () => (await this.settle()) && this.screen("notes"));
    $("note-vback").addEventListener("click", () => this.render());
    for (const mode of ["edit", "view"]) {
      $(`note-mode-${mode}`).addEventListener("click", () => this.mode(mode));
    }
    const editor = $("note-editor");
    editor.addEventListener("input", () => this.edited());
    editor.addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.key === "s") {
        ev.preventDefault();
        this.save();
      }
    });
  }

  // show is called when the Notes tab opens.
  async show() {
    if (!this.loaded) {
      await this.loadTree();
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
    const empty = this.tree.length === 0;
    $("note-tree-empty").hidden = !empty;
    $("note-tree").replaceChildren(treeNodes(this.tree, this.page && this.page.path, (p) => this.open(p)));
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

  async load(path) {
    try {
      this.page = await api.page(path);
      this.dirty = false;
      this.notice("");
      this.render();
      this.screen("note");
      this.drawTree();
      this.versions();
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
    $("note-title").textContent = "Notes";
    $("note-title").title = "";
    $("note-body").hidden = true;
    $("note-empty").hidden = false;
    for (const id of ["note-save", "note-rename", "note-move", "note-delete"]) {
      $(id).disabled = true;
    }
    $("note-status").textContent = "";
    this.drawTree();
  }

  render() {
    const p = this.page;
    $("note-title").textContent = p.name;
    $("note-title").title = p.path;
    $("note-empty").hidden = true;
    $("note-body").hidden = false;
    $("note-vbanner").hidden = true;
    for (const id of ["note-rename", "note-move", "note-delete"]) {
      $(id).disabled = false;
    }
    $("note-editor").value = p.text;
    $("note-editor").disabled = false;
    this.links = new Map(p.links.map((l) => [l.raw, l]));
    $("note-backlinks").replaceChildren(...backlinkNodes(p.backlinks, (path) => this.open(path)));
    this.paint();
    this.status();
  }

  paint() {
    const view = $("note-view");
    view.replaceChildren(renderMarkdown($("note-editor").value, this.links, (path) => this.open(path)));
  }

  status() {
    $("note-save").disabled = !this.dirty;
    $("note-status").textContent = this.dirty ? "Unsaved changes" : "Saved";
  }

  edited() {
    this.dirty = $("note-editor").value !== this.page.text;
    this.status();
    clearTimeout(this.timers.preview);
    this.timers.preview = setTimeout(() => this.paint(), PREVIEW_MS);
    clearTimeout(this.timers.links);
    this.timers.links = setTimeout(() => this.refreshLinks(), LINKS_MS);
  }

  // refreshLinks asks the server where the links of the unsaved text point, so that new links work in the preview.
  async refreshLinks() {
    const seq = ++this.seq;
    const path = this.page && this.page.path;
    try {
      const { links } = await api.links(path, $("note-editor").value);
      if (seq === this.seq && this.page && this.page.path === path) {
        this.links = new Map(links.map((l) => [l.raw, l]));
        this.paint();
      }
    } catch {
      // the preview keeps the links it has
    }
  }

  mode(name) {
    $("note-panes").dataset.mode = name;
    for (const m of ["edit", "view"]) {
      $(`note-mode-${m}`).setAttribute("aria-pressed", String(m === name));
    }
  }

  async save() {
    if (!this.page) {
      return false;
    }
    try {
      this.page = await api.save(this.page.path, $("note-editor").value, this.page.rev);
      this.dirty = false;
      this.notice("");
      $("note-backlinks").replaceChildren(...backlinkNodes(this.page.backlinks, (path) => this.open(path)));
      this.status();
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
        $("note-versions-count").textContent = String(versions.length);
        $("note-versions").replaceChildren(
          ...versionNodes(versions, { view: (v) => this.viewVersion(v), restore: (v) => this.restoreVersion(v) }),
        );
      }
    } catch (err) {
      this.fail(err);
    }
  }

  async viewVersion(v) {
    try {
      const { text } = await api.version(this.page.path, v.id);
      $("note-view").replaceChildren(renderMarkdown(text, this.links, (path) => this.open(path)));
      $("note-vbanner-text").textContent = `Version from ${new Date(v.time).toLocaleString()}. Not saved as the page.`;
      $("note-vbanner").hidden = false;
      this.mode("view");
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
      await this.load(page.path);
      this.mode("edit");
      $("note-editor").focus();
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
