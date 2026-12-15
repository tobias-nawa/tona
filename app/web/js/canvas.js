// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Canvas pane controller: loads versioned widgets for the open chat, handles edit/move/delete/history, and audio jump marks.
import { canvasApi as api, sourcesApi } from "./api.js";
import { evalCalc, parsePrevAnswer } from "./calc-eval.js";
import { ChartDialogHelper, chartSlug, currentTheme } from "./canvas-chart-dialog.js";
import { decode, encode, widgetHint } from "./canvas-codec.js";
import { editReloading, fireClockOnce, reloadOnConflict } from "./canvas-edit.js";
import { bodyNode, el, header, typeName } from "./canvas-view.js";
import { formatDateTime, onLocaleChange, t } from "./i18n.js";

const $ = (id) => document.getElementById(id);
const AUDIO = /\.(mp3|wav|ogg|oga|opus|m4a|aac|flac)$/i;
const IMAGE = /\.(png|jpe?g|gif|webp)$/i;
const TYPES = ["text", "table", "chart", "calculator", "clock", "image", "audio", "transcript", "keypoints"];

export class Canvas {
  constructor(callbacks = {}) {
    this.cb = callbacks; // onOpen(), onNoteInserted(path, openNow)
    this.chat = null;
    this.title = "";
    this.widgets = [];
    this.deleted = [];
    this.editing = null;
    this.sourceSeq = 0;
    this.reloadSeq = 0;
    this.historySeq = 0;
    this.chartHelper = new ChartDialogHelper();
    this.wire();
    onLocaleChange(() => this.chat && this.draw());
  }

  wire() {
    for (const id of ["cv-add", "cv-add-sheet"]) $(id).addEventListener("click", () => this.openEditor(null));
    for (const id of ["cv-add-calc", "cv-add-calc-sheet"]) $(id).addEventListener("click", () => this.openCalculator());
    for (const id of ["cv-add-clock", "cv-add-clock-sheet"]) $(id).addEventListener("click", () => this.addClockWidget());
    for (const id of ["cv-deleted", "cv-deleted-sheet"]) $(id).addEventListener("click", () => this.openDeleted());
    $("canvas-sheet")?.addEventListener("close", () => this.draw());
    $("wgt-dialog")?.addEventListener("close", () => {
      this.sourceSeq += 1;
      this.chartHelper.cancelPendingLoads();
    });
    $("wgt-type").addEventListener("change", () => this.fields());
    $("wgt-cancel").addEventListener("click", () => $("wgt-dialog").close());
    $("wgt-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      this.save();
    });
    $("wgt-history-close").addEventListener("click", () => $("wgt-history").close());
    $("wgt-history")?.addEventListener("close", () => { this.historySeq += 1; });
  }

  async fetch(chat, signal) {
    if (!chat) return { widgets: [], deleted: [], err: "" };
    try {
      const res = await api.list(chat, signal);
      return { widgets: res.widgets, deleted: res.deleted, err: "" };
    } catch (err) {
      if (err?.name === "AbortError") throw err;
      return { widgets: [], deleted: [], err: err.message || String(err) };
    }
  }

  apply(chat, title, state = null) {
    this.reloadSeq += 1;
    this.historySeq += 1;
    this.chat = chat;
    this.title = title || t("nav.canvas");
    this.widgets = state?.widgets || [];
    this.deleted = state?.deleted || [];
    this.notice(state?.err || "");
    this.draw();
  }

  async open(chat, title, signal) {
    if (!chat) {
      this.apply(null, "");
      return;
    }
    const seq = ++this.reloadSeq;
    const state = await this.fetch(chat, signal);
    if (seq !== this.reloadSeq) return;
    this.apply(chat, title, state);
  }

  setTitle(title) {
    this.title = title || t("nav.canvas");
    this.draw();
  }

  notice(text) {
    for (const id of ["cv-notice", "cv-notice-sheet"]) {
      $(id).textContent = text;
      $(id).hidden = !text;
    }
  }

  async act(work) {
    try {
      this.notice("");
      await work();
      return true;
    } catch (err) {
      this.notice(err.message || String(err));
      return false;
    }
  }

  async reload() {
    if (!this.chat) return;
    const chatId = this.chat;
    const seq = ++this.reloadSeq;
    this.notice("");
    try {
      const res = await api.list(chatId);
      if (seq !== this.reloadSeq || chatId !== this.chat) return;
      this.widgets = res.widgets;
      this.deleted = res.deleted;
      this.draw();
    } catch (err) {
      if (seq === this.reloadSeq && chatId === this.chat) this.notice(err.message || String(err));
    }
  }

  draw() {
    const n = this.widgets.length;
    const count = n === 0 ? "" : t(n === 1 ? "canvas.widget_count_one" : "canvas.widget_count_other", { count: n });
    this.cb.onCountChange?.(n);
    const sheetOpen = Boolean($("canvas-sheet")?.open);
    this.drawTarget("", count, !sheetOpen);
    this.drawTarget("-sheet", count, sheetOpen);
  }

  drawTarget(suffix, count, renderWidgets) {
    $(`cv-title${suffix}`).textContent = this.title || t("nav.canvas");
    $(`cv-count${suffix}`).textContent = count;
    const list = $(`cv-widgets${suffix}`);
    if (renderWidgets) {
      list.replaceChildren(...this.widgets.map((w, i) => this.card(w, i)));
    } else {
      list.replaceChildren();
    }
    $(`cv-empty${suffix}`).hidden = this.widgets.length > 0;
    $(`cv-deleted${suffix}`).hidden = this.deleted.length === 0;
    const delLabel = t("canvas.deleted_count", { count: this.deleted.length });
    if (suffix === "" && $("cv-deleted-label")) {
      $("cv-deleted-label").textContent = delLabel;
    } else {
      $(`cv-deleted${suffix}`).textContent = delLabel;
    }
    $(`cv-add${suffix}`).disabled = !this.chat;
    $(`cv-add-calc${suffix}`).disabled = !this.chat;
    $(`cv-add-clock${suffix}`).disabled = !this.chat;
  }

  card(w, i) {
    const box = el("div", "widget");
    box.dataset.id = w.id;
    const last = i === this.widgets.length - 1;
    const actions = [
      ["Edit", () => this.openEditor(w)],
      ["History", () => this.openHistory(w)],
    ];
    if (i > 0) actions.push(["Up", () => this.move(w, i - 1)]);
    if (!last) actions.push(["Down", () => this.move(w, i + 1)]);
    actions.push(["Delete", () => this.remove(w)]);
    const chartHandlers = {
      onExportSVG: (wgt) => this.exportChart(wgt, "svg"),
      onExportPNG: (wgt) => this.exportChart(wgt, "png"),
      onInsertNote: (wgt) => this.insertChartNote(wgt),
    };
    const calcHandlers = {
      onSave: (wgt, content, opts) => this.saveCalculator(wgt, content, opts),
    };
    const clockHandlers = {
      onSave: (wgt, clock) => this.saveClock(wgt, clock),
      onFire: (wgt) => this.fireClock(wgt),
    };
    box.append(header(w, actions), bodyNode(w, (t, source) => this.jump(t, source), chartHandlers, calcHandlers, clockHandlers));
    return box;
  }

  activeRoot() {
    return $("canvas-sheet").open ? $("canvas-sheet") : document.querySelector(".canvas");
  }

  focusCalculatorInput(widgetId, selectText = false) {
    const input = this.activeRoot()?.querySelector(`.widget[data-id="${widgetId}"] .calc-input`);
    if (!input) return;
    input.scrollIntoView({ block: "nearest" });
    input.focus();
    if (selectText && input.value) input.select();
  }

  async openCalculator() {
    if (!this.chat) return;
    if (!$("canvas-sheet").open) this.cb.onOpen?.();
    const existing = this.widgets.find((w) => w.type === "calculator");
    if (existing) {
      this.focusCalculatorInput(existing.id, false);
      return;
    }
    await this.act(async () => {
      const created = await api.add(this.chat, { type: "calculator", title: t("canvas.calculator"), content: {} });
      await this.reload();
      this.focusCalculatorInput(created.id, false);
    });
  }

  replaceWidget(updated) {
    const idx = this.widgets.findIndex((item) => item.id === updated.id);
    if (idx >= 0) {
      this.widgets[idx] = updated;
      this.draw();
      return true;
    }
    return false;
  }

  async saveCalculator(w, content, opts = {}) {
    await this.act(async () => {
      const updated = await editReloading(api, this.chat, w, () => this.reload(), { content, rev: w.rev });
      if (!this.replaceWidget(updated)) await this.reload();
      if (opts.focusInput) this.focusCalculatorInput(updated.id, Boolean(updated.content?.expression));
    });
  }

  async addClockWidget() {
    if (!this.chat) return;
    if (!$("canvas-sheet").open) this.cb.onOpen?.();
    await this.act(async () => {
      await api.add(this.chat, {
        type: "clock",
        title: t("canvas.clock"),
        content: { clock: { mode: "timer", duration_sec: 300 } },
        after: "",
      });
      await this.reload();
    });
  }

  async saveClock(w, clock) {
    await this.act(async () => {
      const updated = await editReloading(api, this.chat, w, () => this.reload(), { content: { clock }, rev: w.rev });
      if (updated) this.replaceWidget(updated);
    });
  }

  fireClock(w) {
    return fireClockOnce(api, this.chat, w, (work) => this.act(work), (x) => this.replaceWidget(x));
  }

  async exportChart(w, ext) {
    await this.act(async () => {
      const filename = `${chartSlug(w.title)}.${ext}`;
      await api.exportChart(this.chat, w.id, ext, filename, currentTheme());
    });
  }

  async insertChartNote(w) {
    await this.chartHelper.openInsertNote(this.chat, w, async (res) => {
      if ($("canvas-sheet").open) $("canvas-sheet").close();
      this.notice(t("canvas.inserted_chart_note", { title: w.title, path: res.path }));
      await this.cb.onNoteInserted?.(res.path, true);
    });
  }

  canJump() {
    return this.widgets.some((w) => w.type === "audio" || w.type === "transcript");
  }

  jump(seconds, source) {
    const sheet = $("canvas-sheet");
    const isPhone = window.matchMedia("(max-width: 760px)").matches;
    if (isPhone && sheet && !sheet.open) {
      sheet.showModal();
      this.draw();
    } else if (!sheet?.open) {
      this.cb.onOpen?.();
    }
    const root = sheet?.open ? sheet : document.querySelector(".canvas");
    if (!root) return;
    const players = [...root.querySelectorAll("audio")];
    const audio = players.find((a) => source && a.dataset.source === source) || players[0];
    if (audio) {
      audio.currentTime = seconds;
      audio.play().catch(() => null);
    }
    const rows = [...root.querySelectorAll(".ln")].filter((r) => Number(r.dataset.t) <= seconds);
    const row = rows[rows.length - 1];
    if (row) {
      const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      row.scrollIntoView({ block: "center", behavior: reduced ? "auto" : "smooth" });
      row.classList.add("hit");
      setTimeout(() => row.classList.remove("hit"), 2500);
    }
  }

  async move(w, to) {
    await this.act(async () => {
      await api.move(this.chat, w.id, to);
      await this.reload();
    });
  }

  async remove(w) {
    await this.act(async () => {
      await api.remove(this.chat, w.id);
      await this.reload();
      this.notice(t("canvas.deleted_widget_notice", { title: w.title, count: this.deleted.length }));
    });
  }

  fields() {
    const type = $("wgt-type").value;
    const media = type === "image" || type === "audio";
    const isChart = type === "chart";
    const isClock = type === "clock";
    const needsMediaSource = media || type === "transcript";
    this.sourceSeq += 1;
    this.chartHelper.cancelPendingLoads();
    $("wgt-body-row").hidden = media || isChart || isClock;
    $("wgt-source-row").hidden = !(needsMediaSource || isChart);
    $("wgt-caption-row").hidden = !media;
    $("wgt-chart-fields").hidden = !isChart;
    if (isChart) {
      $("wgt-hint").textContent = t("canvas.hint_chart");
      this.chartHelper.loadSources(this.editing, this.chat);
      return;
    }
    if (isClock) {
      $("wgt-hint").textContent = t("canvas.hint_clock");
      return;
    }
    $("wgt-hint").textContent = widgetHint(type);
    if (needsMediaSource) {
      this.sources(type);
    }
  }

  async sources(type) {
    const seq = ++this.sourceSeq;
    const select = $("wgt-source");
    const want = type === "image" ? IMAGE : AUDIO;
    try {
      const { sources } = await sourcesApi.list("", "", this.chat || "");
      if (seq !== this.sourceSeq || $("wgt-type").value !== type) return;
      const options = sources.filter((s) => want.test(s.name)).map((s) => new Option(s.name, s.id));
      const none = new Option(t(type === "transcript" ? "canvas.no_audio" : "canvas.choose_file"), "");
      select.replaceChildren(none, ...options);
      if (this.editing && this.editing.content?.source) select.value = this.editing.content.source;
    } catch (err) {
      if (seq !== this.sourceSeq || $("wgt-type").value !== type) return;
      $("wgt-error").textContent = err.message;
      $("wgt-error").hidden = false;
    }
  }

  openEditor(widget) {
    this.editing = widget;
    $("wgt-error").hidden = true;
    $("wgt-heading").textContent = widget
      ? t("canvas.edit_widget_heading", { type: typeName(widget.type) })
      : t("canvas.add_widget_heading");
    const type = $("wgt-type");
    type.replaceChildren(...TYPES.map((tp) => new Option(typeName(tp), tp)));
    type.value = widget ? widget.type : "text";
    type.disabled = widget !== null;
    $("wgt-title").value = widget ? widget.title : "";
    $("wgt-body").value = widget ? encode(widget.type, widget.content) : "";
    $("wgt-caption").value = widget ? widget.content?.caption || "" : "";
    this.fields();
    $("wgt-dialog").showModal();
    $("wgt-title").focus();
  }

  content(type) {
    if (type === "clock") {
      return this.editing ? this.editing.content : { clock: { mode: "timer", duration_sec: 300 } };
    }
    if (type === "image" || type === "audio") {
      const source = $("wgt-source").value;
      if (!source) {
        throw new Error(t("canvas.err_choose_source"));
      }
      return { source, caption: $("wgt-caption").value.trim() };
    }
    if (type === "calculator") {
      const expr = $("wgt-body").value.trim();
      const history = this.editing?.content?.history || [];
      if (!expr) {
        return { expression: "", result: "", history };
      }
      const prev = parsePrevAnswer(this.editing?.content);
      const res = evalCalc(expr, prev);
      if (!res.ok) {
        throw new Error(res.error);
      }
      return { expression: expr, result: res.formatted, history };
    }
    const c = decode(type, $("wgt-body").value);
    return type === "transcript" ? { ...c, source: $("wgt-source").value } : c;
  }

  async save() {
    const type = $("wgt-type").value;
    const reloadEditing = async () => { // after a 409 keep the typed values but carry the refreshed rev
      await this.reload();
      this.editing = this.widgets.find((x) => x.id === this.editing?.id) || this.editing;
    };
    try {
      const title = $("wgt-title").value.trim();
      if (type === "chart") {
        const spec = this.chartHelper.readSpec(this.editing);
        if (this.editing) {
          const cur = this.editing;
          await reloadOnConflict(() => api.updateChart(this.chat, cur.id, { title, spec, rev: cur.rev }), reloadEditing);
        } else {
          await api.createChart(this.chat, { title, spec, after: "" });
        }
      } else {
        const content = this.content(type);
        if (this.editing) {
          await editReloading(api, this.chat, this.editing, reloadEditing, { title, content, rev: this.editing.rev });
        } else {
          await api.add(this.chat, { type, title, content, after: "" });
        }
      }
      $("wgt-dialog").close();
      if (!this.editing && !$("canvas-sheet").open) {
        this.cb.onOpen?.();
      }
      await this.reload();
    } catch (err) {
      $("wgt-error").textContent = err.message || String(err);
      $("wgt-error").hidden = false;
    }
  }

  async openHistory(w) {
    if (!this.chat) return;
    const chatId = this.chat;
    const seq = ++this.historySeq;
    this.notice("");
    try {
      const { versions } = await api.versions(chatId, w.id);
      if (seq !== this.historySeq || chatId !== this.chat) return;
      $("wgt-history-title").textContent = t("canvas.history_of", { title: w.title });
      $("wgt-history-list").replaceChildren(...versions.map((v, i) => this.versionRow(chatId, w, v, i === 0)));
      $("wgt-history").showModal();
    } catch (err) {
      if (seq === this.historySeq && chatId === this.chat) this.notice(err.message || String(err));
    }
  }

  versionRow(chatId, w, v, current) {
    const row = el("li", "vrow");
    const who = v.by === "you" ? t("canvas.who_you") : "tona";
    const stamp = formatDateTime(v.time);
    row.append(el("span", "", t("canvas.version_by", { stamp, note: v.note, who })));
    if (current) {
      row.append(el("span", "muted", t("canvas.version_current")));
    } else {
      const back = el("button", "textlink", t("canvas.restore"));
      back.type = "button";
      back.addEventListener("click", async () => {
        $("wgt-history").close();
        await this.act(async () => {
          await api.restore(chatId, w.id, v.id);
          if (chatId === this.chat) await this.reload();
        });
      });
      row.append(back);
    }
    return row;
  }

  openDeleted() {
    const chatId = this.chat;
    $("wgt-history-title").textContent = t("canvas.deleted_widgets");
    const rows = this.deleted.map((w) => {
      const row = el("li", "vrow");
      row.append(el("span", "", `${w.title} (${typeName(w.type)})`));
      const back = el("button", "textlink", t("canvas.restore"));
      back.type = "button";
      back.addEventListener("click", async () => {
        $("wgt-history").close();
        await this.act(async () => {
          await api.undelete(chatId, w.id);
          if (chatId === this.chat) await this.reload();
        });
      });
      row.append(back);
      return row;
    });
    $("wgt-history-list").replaceChildren(...rows);
    $("wgt-history").showModal();
  }
}
