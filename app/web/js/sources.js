// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sources tab: upload, search, filter, detail view, keep forever, purge delete, and 90-day forgetting setting.
import { saveBlob, sourcesApi as api, webSearchApi } from "./api.js";
import { renderMarkdown } from "./markdown.js";
import { applyScopeButton } from "./scope.js";
import { day, facts, listNodes, pathText, usedNodes } from "./sources-view.js";

const $ = (id) => document.getElementById(id);
const ARCHIVE_EXT = /\.(zip|tar|tgz|gz|bz2|xz|7z|rar)$/i;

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
    this.screen = screen;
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
    $("src-scope")?.addEventListener("click", () => this.toggleScope());
    $("src-soon-keep").addEventListener("click", () => this.keep(true));
    $("src-delete").addEventListener("click", () => this.askDelete());
    $("src-delete-cancel").addEventListener("click", () => $("src-delete-dialog").close());
    $("src-delete-confirm").addEventListener("click", () => this.remove());
    $("src-forget").addEventListener("click", () => {
      const next = $("src-forget").getAttribute("aria-checked") !== "true";
      this.setForget(next);
    });
    $("web-auto-approve")?.addEventListener("click", () => {
      const next = $("web-auto-approve").getAttribute("aria-checked") !== "true";
      this.setWebAuto(next);
    });
    this.wireDrop();
  }

  // wireDrop handles file drops only while the Sources section is active so chat composer drops stay untouched.
  wireDrop() {
    const app = $("app");
    for (const name of ["dragenter", "dragover"]) {
      app.addEventListener(name, (ev) => {
        if (app.dataset.section !== "sources") {
          return;
        }
        ev.preventDefault();
        app.classList.add("dropping");
      });
    }
    app.addEventListener("dragleave", (ev) => {
      if (ev.target === app || !app.contains(ev.relatedTarget)) {
        app.classList.remove("dropping");
      }
    });
    app.addEventListener("drop", (ev) => {
      if (app.dataset.section !== "sources") {
        return;
      }
      ev.preventDefault();
      app.classList.remove("dropping");
      this.upload([...ev.dataTransfer.files]);
    });
  }

  notice(text) {
    const n = $("src-notice");
    n.textContent = text;
    n.hidden = !text;
    if (text && !this.src) {
      $("src-status").textContent = text;
    }
  }

  status(text) {
    $("src-status").textContent = text;
  }

  async act(work) {
    try {
      this.notice("");
      await work();
    } catch (err) {
      this.notice(err.message || String(err));
    }
  }

  async show() {
    await Promise.all([this.load(), this.loadWebAuto()]);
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
    empty.textContent = this.query || this.kind ? "No matching sources." : "No sources yet. Add a file or drop it here.";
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

  show1(src, text) {
    this.src = src;
    $("src-welcome").hidden = true;
    $("src-body").hidden = false;
    $("src-path").textContent = pathText(src);
    $("src-title").textContent = src.name;
    $("src-meta").replaceChildren(...facts(src).map((f) => el("span", "", f)));
    $("src-text").hidden = text === null;
    $("src-keep").textContent = src.keep ? "Allow forgetting" : "Keep forever";
    this.drawScope(src);
    this.soon(src);
    const view = $("src-view");
    view.classList.toggle("has-text", text !== null);
    if (text === null) {
      const msg = ARCHIVE_EXT.test(src.name || "")
        ? "Cannot open archives directly; stored in your library. Add a short description or tags so you can find it later."
        : "No text preview for this file type yet. The original is stored; use Open original to download it.";
      view.replaceChildren(el("p", "muted", msg));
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
      $("src-soon-text").textContent = `Forgotten soon: permanently deleted on ${day(when)} unless opened or kept.`;
    }
  }

  async saveText() {
    const { text } = await api.text(this.src.id);
    saveBlob(new Blob([text], { type: "text/markdown" }), `${this.src.name.replace(/\.[^.]*$/, "")}.md`);
  }

  drawScope(src) {
    const btn = $("src-scope");
    if (!btn) return;
    applyScopeButton(btn, src.scope === "local", {
      labelEl: $("src-scope-label"),
      sharedTitle: "Exclude from shared search",
      localTitle: "Local only: excluded from shared search (click to share)",
    });
  }

  async toggleScope() {
    if (!this.src) return;
    const next = this.src.scope === "local" ? "shared" : "local";
    await this.act(async () => {
      this.src = await api.setScope(this.src.id, next, this.src.scope_owner || "");
      this.drawScope(this.src);
      await this.load();
    });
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
      `${this.src.name}: the original file, its text version, and search entries will be permanently removed.`;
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
      $("src-forget").setAttribute("aria-checked", String(st.forget_days > 0));
    } catch (err) {
      this.status(err.message);
    }
  }

  async setForget(on) {
    const btn = $("src-forget");
    btn.setAttribute("aria-checked", String(on));
    try {
      const st = await api.setForget(on ? 90 : 0);
      this.forgetDays = st.forget_days;
      btn.setAttribute("aria-checked", String(st.forget_days > 0));
      await this.load();
    } catch (err) {
      btn.setAttribute("aria-checked", String(!on));
      this.status(err.message);
    }
  }

  async loadWebAuto() {
    const btn = $("web-auto-approve");
    if (!btn) {
      return;
    }
    try {
      const st = await webSearchApi.settings();
      btn.setAttribute("aria-checked", String(Boolean(st.auto_approve_search)));
    } catch {
      // Web search settings may be unavailable in minimal test fixtures
    }
  }

  async setWebAuto(on) {
    const btn = $("web-auto-approve");
    if (!btn) {
      return;
    }
    btn.setAttribute("aria-checked", String(on));
    try {
      const st = await webSearchApi.setSettings(on);
      btn.setAttribute("aria-checked", String(Boolean(st.auto_approve_search)));
    } catch (err) {
      btn.setAttribute("aria-checked", String(!on));
      this.status(err.message);
    }
  }
}
