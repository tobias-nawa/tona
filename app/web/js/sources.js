// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sources tab: upload, search, filter, detail view, keep forever, purge delete, and 90-day forgetting setting.
import { isPaired } from "./paired.js";
import { saveBlob, sourcesApi as api, webSearchApi } from "./api.js";
import { attachDropZone } from "./drop-overlay.js";
import { onLocaleChange, t } from "./i18n.js";
import { renderMarkdown } from "./markdown.js";
import { syncScopeButton } from "./scope.js";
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
    this.loadSeq = 0;
    this.pickSeq = 0;
    this.src = null;
    this.srcText = null;
    this.loaded = false;
    this.kind = "";
    this.query = "";
    this.timer = null;
    this.wire();
    onLocaleChange(() => this.refreshLocale());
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
    $("web-enable-btn")?.addEventListener("click", () => this.setWebAuto(false));
    this.wireDrop();
  }

  // wireDrop attaches unified dropzone overlays to the Sources pane and sidebar panel.
  wireDrop() {
    const opts = {
      title: () => t("sources.drop_title"),
      subtitle: () => t("sources.drop_subtitle"),
      onDrop: (files) => this.upload(files),
    };
    attachDropZone($("src-main"), opts);
    attachDropZone($("panel-sources"), { ...opts, compact: true });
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
    const seq = ++this.loadSeq;
    try {
      const res = await api.list(this.query, this.kind);
      if (seq !== this.loadSeq) return;
      this.list = res.sources;
      this.forgetDays = res.settings.forget_days;
      this.loaded = true;
      this.draw();
    } catch (err) {
      if (seq !== this.loadSeq) return;
      this.status(err.message);
    }
  }

  draw() {
    $("src-list").replaceChildren(...listNodes(this.list, this.selected, (id) => this.pick(id)));
    const empty = $("src-empty-list");
    empty.hidden = this.list.length > 0;
    empty.textContent = t(this.query || this.kind ? "sources.empty_filter" : "sources.empty_list");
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
    const seq = ++this.pickSeq;
    this.notice("");
    try {
      const src = await api.get(id);
      if (seq !== this.pickSeq) return;
      const text = src.has_text ? (await api.text(id)).text : null;
      if (seq !== this.pickSeq) return;
      this.selected = id;
      this.show1(src, text);
      this.draw();
      if ($("app")?.dataset.section === "sources") this.screen("source");
    } catch (err) {
      if (seq !== this.pickSeq) return;
      this.notice(err.message || String(err));
    }
  }

  show1(src, text) {
    this.src = src;
    this.srcText = text;
    $("src-welcome").hidden = true;
    $("src-body").hidden = false;
    $("src-path").textContent = pathText(src);
    $("src-title").textContent = src.name;
    $("src-meta").replaceChildren(...facts(src).map((f) => el("span", "", f)));
    $("src-text").hidden = text === null;
    $("src-keep").textContent = t(src.keep ? "sources.allow_forgetting" : "sources.keep_forever");
    this.drawScope(src);
    this.soon(src);
    const view = $("src-view");
    view.classList.toggle("has-text", text !== null);
    if (text === null) {
      const msg = t(ARCHIVE_EXT.test(src.name || "") ? "sources.archive_preview" : "sources.no_text_preview");
      view.replaceChildren(el("p", "muted", msg));
    } else {
      view.replaceChildren(renderMarkdown(text, new Map(), () => null));
    }
    $("src-used").replaceChildren(...usedNodes(src));
  }

  refreshLocale() {
    if (this.loaded) {
      this.draw();
    }
    if (!this.src) {
      return;
    }
    $("src-path").textContent = pathText(this.src);
    $("src-title").textContent = this.src.name;
    $("src-meta").replaceChildren(...facts(this.src).map((f) => el("span", "", f)));
    $("src-keep").textContent = t(this.src.keep ? "sources.allow_forgetting" : "sources.keep_forever");
    this.drawScope(this.src);
    this.soon(this.src);
    if (this.srcText === null) {
      const msg = t(ARCHIVE_EXT.test(this.src.name || "") ? "sources.archive_preview" : "sources.no_text_preview");
      $("src-view").replaceChildren(el("p", "muted", msg));
    }
    $("src-used").replaceChildren(...usedNodes(this.src));
  }

  soon(src) {
    const banner = $("src-soon");
    banner.hidden = !src.forgotten_soon;
    if (src.forgotten_soon) {
      const when = new Date(src.last_used);
      when.setDate(when.getDate() + this.forgetDays);
      $("src-soon-text").textContent = t("sources.forgotten_soon_banner", { date: day(when) });
    }
  }

  async saveText() {
    const { text } = await api.text(this.src.id);
    saveBlob(new Blob([text], { type: "text/markdown" }), `${this.src.name.replace(/\.[^.]*$/, "")}.md`);
  }

  drawScope(src) {
    syncScopeButton("src-scope", "src-scope-label", src.scope === "local", "source");
  }

  async toggleScope() {
    if (!this.src) return;
    const srcId = this.src.id;
    const seq = this.pickSeq;
    const next = this.src.scope === "local" ? "shared" : "local";
    const owner = this.src.scope_owner || "";
    await this.act(async () => {
      const updated = await api.setScope(srcId, next, owner);
      if (this.selected === srcId && seq === this.pickSeq) {
        this.src = updated;
        this.drawScope(updated);
      }
      await this.load();
    });
  }

  async keep(on) {
    if (!this.src) return;
    const srcId = this.src.id;
    const seq = this.pickSeq;
    await this.act(async () => {
      const updated = await api.keep(srcId, on);
      if (this.selected === srcId && seq === this.pickSeq) {
        this.src = updated;
        await this.pick(srcId);
      }
      await this.load();
    });
  }

  askDelete() {
    if (!this.src) return;
    $("src-delete-text").textContent = t("sources.delete_confirm_body", { name: this.src.name });
    $("src-delete-dialog").showModal();
  }

  async remove() {
    $("src-delete-dialog").close();
    if (!this.src) return;
    const srcId = this.src.id;
    const seq = this.pickSeq;
    await this.act(async () => {
      await api.remove(srcId);
      if (this.selected === srcId && seq === this.pickSeq) {
        this.pickSeq += 1;
        this.selected = null;
        this.src = null;
        this.srcText = null;
        $("src-body").hidden = true;
        $("src-welcome").hidden = false;
        if ($("app")?.dataset.section === "sources") this.screen("sources");
      }
      await this.load();
    });
  }

  async upload(files) {
    let last = null;
    for (const [i, file] of files.entries()) {
      this.status(t("sources.adding_file", { index: i + 1, total: files.length, name: file.name }));
      try {
        last = await api.upload(file);
      } catch (err) {
        this.status(`${file.name}: ${err.message}`);
        await this.load();
        return;
      }
    }
    const done = files.length > 0
      ? t(files.length === 1 ? "sources.added_one" : "sources.added_other", { count: files.length })
      : "";
    this.status(done);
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
    if (!btn || isPaired()) {
      return; // GET /api/web-search/settings is desktop-only
    }
    try {
      const st = await webSearchApi.settings();
      btn.setAttribute("aria-checked", String(Boolean(st.auto_approve_search)));
      const row = $("web-disabled-row");
      if (row) {
        row.hidden = !st.disabled;
      }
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
      const st = await webSearchApi.setSettings(on, false);
      btn.setAttribute("aria-checked", String(Boolean(st.auto_approve_search)));
      const row = $("web-disabled-row");
      if (row) {
        row.hidden = !st.disabled;
      }
    } catch (err) {
      btn.setAttribute("aria-checked", String(!on));
      this.status(err.message);
    }
  }
}
