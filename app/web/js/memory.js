// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The project memory page (#1642): the lasting rules and decisions of a project, kept by the engine. The page reads and
// writes them through /api/memory. A delete waits UNDO_MS so that Undo only cancels it; it is sent at once when the page
// is left or closed.
import { api, ApiError, memoryApi } from "./api.js";
import { onLocaleChange, t } from "./i18n.js";
import { hideState, reasonText, showError, showMsg, showState } from "./memory-chrome.js";
import { el, groupSections, useRows } from "./memory-render.js";

const $ = (id) => document.getElementById(id);
const PREVIEW_DELAY_MS = 250;
const UNDO_MS = 8000; // the undo time of a delete, as fixed in the memory contract
const SEARCH_FROM = 20; // a search field shows when a project has more entries than this

export class ProjectMemory {
  constructor({ onOpenView, onBack }) {
    this.onOpenView = onOpenView;
    this.onBack = onBack;
    this.projects = [];
    this.key = "";
    this.detail = null;
    this.editingID = "";
    this.pending = null; // { key, id, timer }: the one delete that waits for its undo time
    this.previewSeq = 0;
    this.previewTimer = null;
    this.adoptFrom = null;
    this.defaultEnabled = false;
    this.query = "";
    this.busy = false;
    this.wire();
    onLocaleChange(() => this.render());
    window.addEventListener("pagehide", () => this.sendPendingNow());
  }

  wire() {
    $("mem-back").addEventListener("click", () => this.onBack());
    $("mem-enabled").addEventListener("click", () => this.toggle());
    $("mem-default").addEventListener("click", () => this.toggleDefault());
    $("mem-search").addEventListener("input", (ev) => {
      this.query = ev.target.value;
      this.renderList();
    });
    $("mem-project").addEventListener("change", (ev) => this.pick(ev.target.value));
    $("mem-add").addEventListener("submit", (ev) => {
      ev.preventDefault();
      this.add();
    });
    $("mem-undo").addEventListener("click", () => this.undoDelete());
    $("mem-req").addEventListener("input", () => this.previewLater());
    $("mem-list").addEventListener("click", (ev) => this.onRowAction(ev));
    $("mem-list").addEventListener("keydown", (ev) => this.onRowKey(ev));
    $("mem-adopt-list").addEventListener("click", (ev) => {
      const b = ev.target.closest("button[data-from]");
      if (b) this.askAdopt(b.dataset.from);
    });
    $("mem-wipe").addEventListener("click", () => this.askWipe());
    $("mem-wipe-cancel").addEventListener("click", () => $("mem-wipe-dialog").close());
    $("mem-wipe-confirm").addEventListener("click", () => this.wipe());
    $("mem-adopt-cancel").addEventListener("click", () => $("mem-adopt-dialog").close());
    $("mem-adopt-confirm").addEventListener("click", () => this.adopt());
  }

  async openView() {
    this.onOpenView();
    await this.load();
  }

  // leave sends a delete that still waits for its undo time; nothing stays behind in the page.
  leave() {
    this.sendPendingNow();
    this.setMsg("");
  }

  // sendPendingNow sends the waiting delete without waiting for the answer, also while the page closes.
  sendPendingNow() {
    const p = this.pending;
    if (!p) return;
    clearTimeout(p.timer);
    this.pending = null;
    memoryApi.removeNow(p.key, p.id);
  }

  // commitPending sends the waiting delete and waits for the engine's answer; the page says "Deleted" only after it.
  async commitPending() {
    const p = this.pending;
    if (!p) return;
    clearTimeout(p.timer);
    this.pending = null;
    await memoryApi
      .remove(p.key, p.id)
      .then(() => p.key === this.key && this.setMsg(t("memory.deleted")))
      .catch((err) => this.apiFailed(err));
    if (p.key !== this.key || !this.detail) return;
    await this.refresh().catch((err) => this.apiFailed(err));
  }

  // Loading.

  async load() {
    showError("");
    showState({ title: t("memory.loading") });
    try {
      const list = await memoryApi.projects();
      this.projects = list.projects || [];
      this.defaultEnabled = Boolean(list.default_enabled);
    } catch (err) {
      this.failed(err);
      return;
    }
    if (!this.projects.length) {
      this.key = "";
      this.detail = null;
      showState({ title: t("memory.none_title"), text: t("memory.none_text"), extra: t("memory.none_extra") });
      return;
    }
    if (!this.projects.some((p) => p.key === this.key)) this.key = this.projects[0].key;
    await this.loadDetail();
  }

  async loadDetail() {
    try {
      this.detail = await memoryApi.get(this.key);
    } catch (err) {
      if (err instanceof ApiError && err.status === 404) {
        await this.load();
        return;
      }
      this.failed(err);
      return;
    }
    hideState();
    this.render();
    this.previewNow();
  }

  failed(err) {
    this.detail = null;
    const code = err?.code || "";
    const retry = { label: t("memory.try_again"), run: () => this.load() };
    if (code === "engine_offline") {
      showState({
        title: t("memory.offline_title"), text: t("memory.offline_text"),
        action: { label: t("memory.start_engine"), run: () => this.startEngine() },
      });
    } else if (code === "engine_busy" || code === "engine_loading") {
      showState({ title: t("memory.busy_title"), text: t("memory.busy_text"), action: retry });
    } else if (code === "memory_unavailable") {
      showState({ title: t("memory.unavailable_title"), text: t("memory.unavailable_text") });
    } else if (code === "app_unreachable") {
      showState({ title: t("memory.unreachable_title"), text: err.message, action: retry });
    } else {
      showState({ title: t("memory.error_title"), text: t("memory.error_text"), action: retry });
    }
  }

  async startEngine() {
    try {
      await api.engineStart();
    } catch {
      // The page shows the state the engine reports next.
    }
    await new Promise((resolve) => setTimeout(resolve, 2000));
    await this.load();
  }

  async pick(key) {
    this.sendPendingNow();
    this.setMsg("");
    this.editingID = "";
    this.query = "";
    $("mem-search").value = "";
    this.key = key;
    await this.loadDetail();
  }

  // Status line.

  setMsg(text, withUndo = false) {
    showMsg(text, withUndo);
  }

  apiFailed(err) {
    if (err instanceof ApiError && err.status === 422) {
      this.setMsg(reasonText(err.data?.reason));
      return;
    }
    const code = err?.code || "";
    if (code === "engine_offline" || code === "engine_busy" || code === "engine_loading" || code === "memory_unavailable") {
      this.failed(err);
      return;
    }
    showError(err instanceof ApiError && err.code === "app_unreachable" ? err.message : t("memory.error_save"));
  }

  // Drawing.

  current() {
    return this.projects.find((p) => p.key === this.key) || null;
  }

  render() {
    const proj = this.current();
    if (!proj || !this.detail) return;
    const d = this.detail;
    const entries = this.entries();
    this.renderHead(proj, d);
    this.renderAdopt(proj);
    $("mem-body").hidden = false;
    $("mem-off").hidden = d.enabled;
    $("mem-add").hidden = !d.enabled;
    $("mem-try").hidden = !d.enabled;
    $("mem-empty").hidden = !(d.enabled && !entries.length);
    $("mem-search-wrap").hidden = entries.length <= SEARCH_FROM;
    this.renderList();
    $("mem-wipe").hidden = !entries.length;
  }

  // entries are the entries in use; a replaced one is shown only as the text of the entry that took its place.
  entries() {
    const waiting = this.pending?.key === this.key ? this.pending.id : "";
    return (this.detail?.entries || []).filter((e) => e.status !== "replaced" && e.id !== waiting);
  }

  renderList() {
    const all = this.entries();
    const q = this.query.trim().toLowerCase();
    const shown = q ? all.filter((e) => e.text.toLowerCase().includes(q) || (e.replaced || "").toLowerCase().includes(q)) : all;
    $("mem-nomatch").hidden = !(q && all.length && !shown.length);
    const list = $("mem-list");
    list.replaceChildren(...groupSections(shown, this.editingID));
    const edit = list.querySelector(".mem-edit");
    if (edit && document.activeElement !== edit) edit.focus();
  }

  renderHead(proj, d) {
    const name = d.name || proj.name;
    const sub = $("mem-sub");
    sub.replaceChildren(`${t("memory.project_line", { name })} ${t("memory.stored_here")}`);
    const path = d.path || proj.path;
    if (path) sub.append(el("span", "mem-path", path));
    const sw = $("mem-enabled");
    sw.setAttribute("aria-checked", String(d.enabled));
    $("mem-default").setAttribute("aria-checked", String(this.defaultEnabled));
    $("mem-default-note").hidden = !this.defaultEnabled;
    $("mem-switch-wrap").hidden = false;
    $("mem-correct").hidden = false;
    const many = this.projects.length > 1;
    $("mem-picker-wrap").hidden = !many;
    if (many) this.fillPicker();
  }

  fillPicker() {
    const sel = $("mem-project");
    const names = new Map();
    for (const p of this.projects) names.set(p.name, (names.get(p.name) || 0) + 1);
    sel.replaceChildren(
      ...this.projects.map((p) => {
        const label = names.get(p.name) > 1 && p.path ? `${p.name} (${p.path})` : p.name;
        const o = el("option", "", label);
        o.value = p.key;
        o.selected = p.key === this.key;
        return o;
      }),
    );
  }

  renderAdopt(proj) {
    const gone = this.projects.filter((p) => p.folder_missing && p.key !== proj.key && !proj.folder_missing);
    $("mem-adopt").hidden = !gone.length;
    $("mem-adopt-list").replaceChildren(
      ...gone.map((p) => {
        const li = el("li", "mem-row");
        const main = el("div", "mem-row-main");
        main.append(el("p", "mem-text", p.name), el("p", "mem-meta", t("memory.adopt_gone", { path: p.path })));
        const b = el("button", "ghost sm", t("memory.adopt_button", { name: this.detail.name || proj.name }));
        b.type = "button";
        b.dataset.from = p.key;
        li.append(main, el("div", "mem-acts"));
        li.lastChild.append(b);
        return li;
      }),
    );
  }

  // Actions.

  async guard(run) {
    if (this.busy) return;
    this.busy = true;
    showError("");
    try {
      await this.commitPending();
      await run();
    } catch (err) {
      this.apiFailed(err);
    } finally {
      this.busy = false;
    }
  }

  async refresh() {
    this.detail = await memoryApi.get(this.key);
    this.render();
    this.previewNow();
  }

  toggle() {
    return this.guard(async () => {
      const next = !this.detail.enabled;
      await memoryApi.setEnabled(this.key, next);
      const p = this.current();
      if (p) p.enabled = next;
      this.setMsg("");
      await this.refresh();
    });
  }

  toggleDefault() {
    return this.guard(async () => {
      const next = !this.defaultEnabled;
      await memoryApi.setDefault(next);
      this.defaultEnabled = next;
      this.setMsg("");
      this.projects = (await memoryApi.projects()).projects || this.projects;
      await this.refresh();
    });
  }

  add() {
    const input = $("mem-text");
    const text = input.value.trim();
    if (!text) {
      this.setMsg(reasonText("empty"));
      return Promise.resolve();
    }
    return this.guard(async () => {
      await memoryApi.add(this.key, $("mem-kind").value, text);
      input.value = "";
      this.setMsg(t("memory.added"));
      await this.refresh();
      input.focus();
    });
  }

  entryOf(id) {
    return (this.detail?.entries || []).find((e) => e.id === id) || null;
  }

  onRowKey(ev) {
    if (!ev.target.classList.contains("mem-edit")) return;
    const id = ev.target.closest("[data-id]").dataset.id;
    if (ev.key === "Enter") {
      ev.preventDefault();
      this.save(id);
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      this.cancelEdit(id);
    }
  }

  onRowAction(ev) {
    const b = ev.target.closest("button[data-act]");
    if (!b) return;
    const id = b.dataset.id;
    const act = { firm: () => this.makeFirm(id), delete: () => this.remove(id),
      edit: () => this.startEdit(id), cancel: () => this.cancelEdit(id), save: () => this.save(id) }[b.dataset.act];
    if (act) act();
  }

  startEdit(id) {
    this.editingID = id;
    this.setMsg("");
    this.render();
  }

  cancelEdit(id) {
    this.editingID = "";
    this.render();
    document.querySelector(`[data-id="${CSS.escape(id)}"] [data-act="edit"]`)?.focus();
  }

  save(id) {
    const row = document.querySelector(`[data-id="${CSS.escape(id)}"] .mem-edit`);
    const entry = this.entryOf(id);
    const text = row?.value.trim() || "";
    if (!entry || text === entry.text) {
      this.cancelEdit(id);
      return Promise.resolve();
    }
    return this.guard(async () => {
      await memoryApi.edit(this.key, id, text);
      this.editingID = "";
      this.setMsg(t("memory.saved"));
      await this.refresh();
      document.querySelector(`[data-id="${CSS.escape(id)}"] [data-act="edit"]`)?.focus();
    });
  }

  makeFirm(id) {
    return this.guard(async () => {
      await memoryApi.makeSure(this.key, id);
      this.setMsg(t("memory.made_firm"));
      await this.refresh();
    });
  }

  remove(id) {
    const entry = this.entryOf(id);
    if (!entry) return Promise.resolve();
    return this.guard(async () => {
      const key = this.key;
      this.pending = { key, id, timer: setTimeout(() => this.guard(() => this.commitPending()), UNDO_MS) };
      this.setMsg(t("memory.deleting"), true);
      this.render();
      $("mem-undo").focus();
    });
  }

  undoDelete() {
    if (!this.pending) return;
    clearTimeout(this.pending.timer);
    this.pending = null;
    this.setMsg(t("memory.undone"));
    this.render();
  }

  askWipe() {
    $("mem-wipe-text").textContent = t("memory.wipe_text", { name: this.detail?.name || this.current()?.name || "" });
    $("mem-wipe-dialog").showModal();
  }

  async wipe() {
    $("mem-wipe-dialog").close();
    await this.guard(async () => {
      await memoryApi.removeAll(this.key);
      this.setMsg(t("memory.wiped"));
      this.editingID = "";
    });
    await this.load();
    this.setMsg(t("memory.wiped"));
  }

  askAdopt(from) {
    const old = this.projects.find((p) => p.key === from);
    if (!old) return;
    this.adoptFrom = from;
    $("mem-adopt-dlg-text").textContent = t("memory.adopt_text", {
      path: old.path, count: old.entries || 0, name: this.detail?.name || this.current()?.name || "",
    });
    $("mem-adopt-dialog").showModal();
  }

  async adopt() {
    $("mem-adopt-dialog").close();
    const from = this.adoptFrom;
    this.adoptFrom = null;
    this.defaultEnabled = false;
    this.query = "";
    if (!from) return;
    await this.guard(async () => {
      await memoryApi.adopt(this.key, from);
      this.setMsg(t("memory.adopted"));
    });
    await this.load();
  }

  // What a new chat starts with.

  previewLater() {
    clearTimeout(this.previewTimer);
    this.previewTimer = setTimeout(() => this.previewNow(), PREVIEW_DELAY_MS);
  }

  async previewNow() {
    const d = this.detail;
    if (!d || !d.enabled) return;
    const seq = ++this.previewSeq;
    let res;
    try {
      res = await memoryApi.preview(this.key, $("mem-req").value);
    } catch {
      if (seq === this.previewSeq) {
        $("mem-use").replaceChildren();
        $("mem-sum").textContent = t("memory.preview_failed");
      }
      return;
    }
    if (seq !== this.previewSeq) return;
    const byID = new Map((d.entries || []).map((e) => [e.id, e]));
    const rows = useRows(res.entries || [], byID);
    if (!rows.length) rows.push(el("li", "mem-use-row muted", t("memory.use_none")));
    $("mem-use").replaceChildren(...rows);
    const total = this.entries().length;
    $("mem-sum").textContent = t("memory.use_summary", { used: (res.entries || []).length, total, tokens: res.tokens || 0 });
  }
}
