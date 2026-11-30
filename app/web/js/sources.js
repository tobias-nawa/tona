// The Sources tab: everything uploaded (later also fetched), with search, filters, a detail view and delete. A source
// is only ever shown as text through the renderer of markdown.js; the original is offered as a download.
import { saveBlob, sourcesApi as api } from "./api.js";
import { renderMarkdown } from "./markdown.js";
import { day, facts, listNodes, pathText, usedNodes } from "./sources-view.js";

const $ = (id) => document.getElementById(id);

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) {
    node.className = cls;
  }
  if (text !== undefined) {
    node.textContent = text;
  }
  return node;
}

export class Sources {
  constructor(screen) {
    this.screen = screen; // screen(name) of main.js: "sources" is the list, "source" the detail (phone)
    this.list = [];
    this.forgetDays = 0;
    this.selected = null;
    this.src = null;
    this.kind = "";
    this.query = "";
    this.timer = null;
    this.wire();
  }

  wire() {
    $("src-search").addEventListener("input", () => {
      clearTimeout(this.timer);
      this.timer = setTimeout(() => this.search($("src-search").value), 200);
    });
    for (const chip of document.querySelectorAll("#src-filters .chip")) {
      chip.addEventListener("click", () => this.filter(chip));
    }
    $("src-add").addEventListener("click", () => $("src-file").click());
    $("src-file").addEventListener("change", () => {
      this.upload([...$("src-file").files]);
      $("src-file").value = "";
    });
    $("src-back").addEventListener("click", () => this.screen("sources"));
    $("src-open").addEventListener("click", () => this.act(() => api.download(this.src.id, this.src.name)));
    $("src-text").addEventListener("click", () => this.act(() => this.saveText()));
    $("src-keep").addEventListener("click", () => this.keep(!this.src.keep));
    $("src-soon-keep").addEventListener("click", () => this.keep(true));
    $("src-delete").addEventListener("click", () => this.askDelete());
    $("src-delete-cancel").addEventListener("click", () => $("src-delete-dialog").close());
    $("src-delete-confirm").addEventListener("click", () => this.remove());
    $("src-forget").addEventListener("change", () => this.setForget($("src-forget").checked));
    this.wireDrop();
  }

  // wireDrop lets files be dropped on the Sources tab; anywhere else a dropped file is ignored (the browser would
  // otherwise leave the app to show it).
  wireDrop() {
    const app = $("app");
    for (const name of ["dragenter", "dragover"]) {
      app.addEventListener(name, (ev) => {
        ev.preventDefault();
        app.classList.toggle("dropping", app.dataset.section === "sources");
      });
    }
    app.addEventListener("dragleave", (ev) => {
      if (ev.target === app || !app.contains(ev.relatedTarget)) {
        app.classList.remove("dropping");
      }
    });
    app.addEventListener("drop", (ev) => {
      ev.preventDefault();
      app.classList.remove("dropping");
      if (app.dataset.section === "sources") {
        this.upload([...ev.dataTransfer.files]);
      }
    });
  }

  notice(text) {
    const n = $("src-notice");
    n.textContent = text;
    n.hidden = !text;
    $("src-status").textContent = text && !this.src ? text : $("src-status").textContent;
  }

  status(text) {
    $("src-status").textContent = text;
  }

  // act runs a button's work and shows its error.
  async act(work) {
    try {
      this.notice("");
      await work();
    } catch (err) {
      this.notice(err.message || String(err));
    }
  }

  async show() {
    await this.load();
  }

  async load() {
    try {
      const res = await api.list(this.query, this.kind);
      this.list = res.sources;
      this.forgetDays = res.settings.forget_days;
      this.draw();
    } catch (err) {
      this.status(err.message);
    }
  }

  draw() {
    $("src-list").replaceChildren(...listNodes(this.list, this.selected, (id) => this.pick(id)));
    const empty = $("src-empty-list");
    empty.hidden = this.list.length > 0;
    empty.textContent = this.query || this.kind ? "No source matches." : "No sources yet. Add a file or drop it here.";
  }

  search(text) {
    this.query = text.trim();
    this.load();
  }

  filter(chip) {
    this.kind = chip.dataset.kind;
    for (const c of document.querySelectorAll("#src-filters .chip")) {
      c.classList.toggle("on", c === chip);
      c.setAttribute("aria-pressed", String(c === chip));
    }
    this.load();
  }

  async pick(id) {
    await this.act(async () => {
      const src = await api.get(id);
      const text = src.has_text ? (await api.text(id)).text : null;
      this.selected = id;
      this.show1(src, text);
      this.draw();
      this.screen("source");
    });
  }

  // show1 draws the detail view of one source; text is null when there is no text version.
  show1(src, text) {
    this.src = src;
    $("src-welcome").hidden = true;
    $("src-body").hidden = false;
    $("src-path").textContent = pathText(src);
    $("src-title").textContent = src.name;
    $("src-meta").replaceChildren(...facts(src).map((f) => el("span", "", f)));
    $("src-text").hidden = text === null;
    $("src-keep").textContent = src.keep ? "Allow forgetting" : "Keep forever";
    this.soon(src);
    const view = $("src-view");
    view.classList.toggle("has-text", text !== null);
    if (text === null) {
      view.replaceChildren(el("p", "muted", "Text version comes later. The original is kept; Open original saves it."));
    } else {
      view.replaceChildren(renderMarkdown(text, new Map(), () => null));
    }
    $("src-used").replaceChildren(...usedNodes(src));
  }

  soon(src) {
    const banner = $("src-soon");
    banner.hidden = !src.forgotten_soon;
    if (src.forgotten_soon) {
      const when = new Date(src.last_used);
      when.setDate(when.getDate() + this.forgetDays);
      $("src-soon-text").textContent = `Forgotten soon: deleted for good on ${day(when)} unless you use or keep it.`;
    }
  }

  async saveText() {
    const { text } = await api.text(this.src.id);
    saveBlob(new Blob([text], { type: "text/markdown" }), `${this.src.name.replace(/\.[^.]*$/, "")}.md`);
  }

  async keep(on) {
    await this.act(async () => {
      this.src = await api.keep(this.src.id, on);
      await this.pick(this.src.id);
      await this.load();
    });
  }

  askDelete() {
    $("src-delete-text").textContent =
      `${this.src.name}: the original, its text version and its search entries are removed for good.`;
    $("src-delete-dialog").showModal();
  }

  async remove() {
    $("src-delete-dialog").close();
    await this.act(async () => {
      await api.remove(this.src.id);
      this.selected = null;
      this.src = null;
      $("src-body").hidden = true;
      $("src-welcome").hidden = false;
      this.screen("sources");
      await this.load();
    });
  }

  // upload sends the files one after the other and shows the last one.
  async upload(files) {
    let last = null;
    for (const [i, file] of files.entries()) {
      this.status(`Adding ${i + 1} of ${files.length}: ${file.name}`);
      try {
        last = await api.upload(file);
      } catch (err) {
        this.status(`${file.name}: ${err.message}`);
        await this.load();
        return;
      }
    }
    this.status(files.length > 0 ? `Added ${files.length} ${files.length === 1 ? "file" : "files"}.` : "");
    await this.load();
    if (last) {
      await this.pick(last.id);
    }
  }

  async loadForget() {
    try {
      const st = await api.settings();
      this.forgetDays = st.forget_days;
      $("src-forget").checked = st.forget_days > 0;
    } catch (err) {
      this.status(err.message);
    }
  }

  async setForget(on) {
    try {
      const st = await api.setForget(on ? 90 : 0);
      this.forgetDays = st.forget_days;
      await this.load();
    } catch (err) {
      $("src-forget").checked = !on;
      this.status(err.message);
    }
  }
}
