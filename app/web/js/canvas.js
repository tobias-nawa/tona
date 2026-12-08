// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Canvas pane controller: loads versioned blocks for the open chat, handles edit/move/delete/history, and audio jump marks.
import { canvasApi as api, sourcesApi } from "./api.js";
import { evalCalc, parsePrevAnswer } from "./calc-eval.js";
import { ChartDialogHelper, chartSlug, currentTheme } from "./canvas-chart-dialog.js";
import { HINTS, decode, encode } from "./canvas-codec.js";
import { bodyNode, el, header, typeName } from "./canvas-view.js";

const $ = (id) => document.getElementById(id);
const AUDIO = /\.(mp3|wav|ogg|oga|opus|m4a|aac|flac)$/i;
const IMAGE = /\.(png|jpe?g|gif|webp)$/i;
const TYPES = ["text", "table", "chart", "calculator", "clock", "image", "audio", "transcript", "keypoints"];

export class Canvas {
  constructor(callbacks = {}) {
    this.cb = callbacks; // onOpen(), onNoteInserted(path, openNow)
    this.chat = null;
    this.title = "";
    this.blocks = [];
    this.deleted = [];
    this.editing = null;
    this.chartHelper = new ChartDialogHelper();
    this.wire();
  }

  wire() {
    for (const id of ["cv-add", "cv-add-sheet"]) {
      $(id).addEventListener("click", () => this.openEditor(null));
    }
    for (const id of ["cv-add-calc", "cv-add-calc-sheet"]) {
      $(id).addEventListener("click", () => this.openCalculator());
    }
    for (const id of ["cv-add-clock", "cv-add-clock-sheet"]) {
      $(id).addEventListener("click", () => this.addClockBlock());
    }
    for (const id of ["cv-deleted", "cv-deleted-sheet"]) {
      $(id).addEventListener("click", () => this.openDeleted());
    }
    $("blk-type").addEventListener("change", () => this.fields());
    $("blk-cancel").addEventListener("click", () => $("blk-dialog").close());
    $("blk-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      this.save();
    });
    $("blk-history-close").addEventListener("click", () => $("blk-history").close());
  }

  async open(chat, title) {
    this.chat = chat;
    this.title = title || "Canvas";
    if (!chat) {
      this.blocks = [];
      this.deleted = [];
      this.draw();
      return;
    }
    await this.reload();
  }

  setTitle(title) {
    this.title = title || "Canvas";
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
    } catch (err) {
      this.notice(err.message || String(err));
    }
  }

  async reload() {
    if (!this.chat) {
      return;
    }
    const id = this.chat;
    await this.act(async () => {
      const res = await api.list(id);
      if (id === this.chat) {
        this.blocks = res.blocks;
        this.deleted = res.deleted;
        this.draw();
      }
    });
  }

  draw() {
    const n = this.blocks.length;
    const count = n === 0 ? "" : `${n} ${n === 1 ? "block" : "blocks"}`;
    for (const suffix of ["", "-sheet"]) {
      $(`cv-title${suffix}`).textContent = this.title || "Canvas";
      $(`cv-count${suffix}`).textContent = count;
      const list = $(`cv-blocks${suffix}`);
      list.replaceChildren(...this.blocks.map((b, i) => this.card(b, i)));
      $(`cv-empty${suffix}`).hidden = n > 0;
      $(`cv-deleted${suffix}`).hidden = this.deleted.length === 0;
      $(`cv-deleted${suffix}`).textContent = `Deleted blocks (${this.deleted.length})`;
      $(`cv-add${suffix}`).disabled = !this.chat;
      $(`cv-add-calc${suffix}`).disabled = !this.chat;
      $(`cv-add-clock${suffix}`).disabled = !this.chat;
    }
  }

  card(b, i) {
    const box = el("div", "blk");
    box.dataset.id = b.id;
    const last = i === this.blocks.length - 1;
    const actions = [
      ["Edit", () => this.openEditor(b)],
      ["History", () => this.openHistory(b)],
    ];
    if (i > 0) {
      actions.push(["Up", () => this.move(b, i - 1)]);
    }
    if (!last) {
      actions.push(["Down", () => this.move(b, i + 1)]);
    }
    actions.push(["Delete", () => this.remove(b)]);
    const chartHandlers = {
      onExportSVG: (blk) => this.exportChart(blk, "svg"),
      onExportPNG: (blk) => this.exportChart(blk, "png"),
      onInsertNote: (blk) => this.insertChartNote(blk),
    };
    const calcHandlers = {
      onSave: (blk, content, opts) => this.saveCalculator(blk, content, opts),
    };
    const clockHandlers = {
      onSave: (blk, clock) => this.saveClock(blk, clock),
      onFire: (blk) => this.fireClock(blk),
    };
    box.append(header(b, actions), bodyNode(b, (t, source) => this.jump(t, source), chartHandlers, calcHandlers, clockHandlers));
    return box;
  }

  activeRoot() {
    return $("canvas-sheet").open ? $("canvas-sheet") : document.querySelector(".canvas");
  }

  focusCalculatorInput(blockId, selectText = false) {
    const input = this.activeRoot()?.querySelector(`.blk[data-id="${blockId}"] .calc-input`);
    if (!input) {
      return;
    }
    input.scrollIntoView({ block: "nearest" });
    input.focus();
    if (selectText && input.value) {
      input.select();
    }
  }

  async openCalculator() {
    if (!this.chat) {
      return;
    }
    const existing = this.blocks.find((b) => b.type === "calculator");
    if (existing) {
      this.focusCalculatorInput(existing.id, false);
      return;
    }
    await this.act(async () => {
      const created = await api.add(this.chat, { type: "calculator", title: "Calculator", content: {} });
      await this.reload();
      this.focusCalculatorInput(created.id, false);
    });
  }

  replaceBlock(updated) {
    const idx = this.blocks.findIndex((item) => item.id === updated.id);
    if (idx >= 0) {
      this.blocks[idx] = updated;
      this.draw();
      return true;
    }
    return false;
  }

  async saveCalculator(b, content, opts = {}) {
    await this.act(async () => {
      const updated = await api.edit(this.chat, b.id, { content, rev: b.rev });
      if (!this.replaceBlock(updated)) {
        await this.reload();
      }
      if (opts.focusInput) {
        this.focusCalculatorInput(updated.id, Boolean(updated.content?.expression));
      }
    });
  }

  async addClockBlock() {
    if (!this.chat) {
      return;
    }
    await this.act(async () => {
      await api.add(this.chat, {
        type: "clock",
        title: "Clock",
        content: { clock: { mode: "timer", duration_sec: 300 } },
        after: "",
      });
      await this.reload();
    });
  }

  async saveClock(b, clock) {
    await this.act(async () => {
      const updated = await api.edit(this.chat, b.id, { content: { clock }, rev: b.rev });
      this.replaceBlock(updated);
    });
  }

  async fireClock(b) {
    await this.act(async () => {
      const res = await api.fireClock(this.chat, b.id);
      if (res && res.block) {
        this.replaceBlock(res.block);
      }
    });
  }

  async exportChart(b, ext) {
    await this.act(async () => {
      const filename = `${chartSlug(b.title)}.${ext}`;
      await api.exportChart(this.chat, b.id, ext, filename, currentTheme());
    });
  }

  async insertChartNote(b) {
    await this.chartHelper.openInsertNote(this.chat, b, async (res) => {
      if ($("canvas-sheet").open) {
        $("canvas-sheet").close();
      }
      this.notice(`Inserted "${b.title}" into note ${res.path}.`);
      await this.cb.onNoteInserted?.(res.path, true);
    });
  }

  canJump() {
    return this.blocks.some((b) => b.type === "audio" || b.type === "transcript");
  }

  jump(seconds, source) {
    if (!$("canvas-sheet").open) {
      this.cb.onOpen?.();
    }
    const root = $("canvas-sheet").open ? $("canvas-sheet") : document.querySelector(".canvas");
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

  async move(b, to) {
    await this.act(async () => {
      await api.move(this.chat, b.id, to);
      await this.reload();
    });
  }

  async remove(b) {
    await this.act(async () => {
      await api.remove(this.chat, b.id);
      await this.reload();
      this.notice(`Deleted "${b.title}". Use Deleted blocks (${this.deleted.length}) to restore it.`);
    });
  }

  fields() {
    const type = $("blk-type").value;
    const media = type === "image" || type === "audio";
    const isChart = type === "chart";
    const isClock = type === "clock";
    $("blk-body-row").hidden = media || isChart || isClock;
    $("blk-source-row").hidden = !(media || isChart || type === "transcript");
    $("blk-caption-row").hidden = !media;
    $("blk-chart-fields").hidden = !isChart;
    if (isChart) {
      $("blk-hint").textContent = "Choose a spreadsheet from Sources; tona-app computes every value directly.";
      this.chartHelper.loadSources(this.editing);
      return;
    }
    if (isClock) {
      $("blk-hint").textContent = "Configure timer, stopwatch, or alarm directly on the clock card.";
      return;
    }
    $("blk-hint").textContent = HINTS[type] || "Choose a file from Sources.";
    this.sources(type);
  }

  async sources(type) {
    const select = $("blk-source");
    const want = type === "image" ? IMAGE : AUDIO;
    try {
      const { sources } = await sourcesApi.list("", "");
      const options = sources.filter((s) => want.test(s.name)).map((s) => new Option(s.name, s.id));
      const none = new Option(type === "transcript" ? "No audio" : "Choose a file", "");
      select.replaceChildren(none, ...options);
      if (this.editing && this.editing.content.source) {
        select.value = this.editing.content.source;
      }
    } catch (err) {
      $("blk-error").textContent = err.message;
      $("blk-error").hidden = false;
    }
  }

  openEditor(block) {
    this.editing = block;
    $("blk-error").hidden = true;
    $("blk-heading").textContent = block ? `Edit ${typeName[block.type].toLowerCase()}` : "Add a block";
    const type = $("blk-type");
    type.replaceChildren(...TYPES.map((t) => new Option(typeName[t], t)));
    type.value = block ? block.type : "text";
    type.disabled = block !== null;
    $("blk-title").value = block ? block.title : "";
    $("blk-body").value = block ? encode(block.type, block.content) : "";
    $("blk-caption").value = block ? block.content.caption || "" : "";
    this.fields();
    $("blk-dialog").showModal();
    $("blk-title").focus();
  }

  content(type) {
    if (type === "clock") {
      return this.editing ? this.editing.content : { clock: { mode: "timer", duration_sec: 300 } };
    }
    if (type === "image" || type === "audio") {
      const source = $("blk-source").value;
      if (!source) {
        throw new Error("Choose a file from Sources. Upload it there first.");
      }
      return { source, caption: $("blk-caption").value.trim() };
    }
    if (type === "calculator") {
      const expr = $("blk-body").value.trim();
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
    const c = decode(type, $("blk-body").value);
    return type === "transcript" ? { ...c, source: $("blk-source").value } : c;
  }

  async save() {
    const type = $("blk-type").value;
    try {
      const title = $("blk-title").value.trim();
      if (type === "chart") {
        const spec = this.chartHelper.readSpec(this.editing);
        if (this.editing) {
          await api.updateChart(this.chat, this.editing.id, { title, spec, rev: this.editing.rev });
        } else {
          await api.createChart(this.chat, { title, spec, after: "" });
        }
      } else {
        const content = this.content(type);
        if (this.editing) {
          await api.edit(this.chat, this.editing.id, { title, content, rev: this.editing.rev });
        } else {
          await api.add(this.chat, { type, title, content, after: "" });
        }
      }
      $("blk-dialog").close();
      await this.reload();
    } catch (err) {
      $("blk-error").textContent = err.message || String(err);
      $("blk-error").hidden = false;
    }
  }

  async openHistory(b) {
    await this.act(async () => {
      const { versions } = await api.versions(this.chat, b.id);
      $("blk-history-title").textContent = `History of ${b.title}`;
      $("blk-history-list").replaceChildren(...versions.map((v, i) => this.versionRow(b, v, i === 0)));
      $("blk-history").showModal();
    });
  }

  versionRow(b, v, current) {
    const row = el("li", "vrow");
    const who = v.by === "you" ? "you" : "tona";
    const stamp = new Date(v.time).toLocaleString("en-US", { dateStyle: "medium", timeStyle: "short" });
    row.append(el("span", "", `${stamp}, ${v.note} by ${who}`));
    if (current) {
      row.append(el("span", "muted", "current"));
    } else {
      const back = el("button", "textlink", "Restore");
      back.type = "button";
      back.addEventListener("click", async () => {
        $("blk-history").close();
        await this.act(async () => {
          await api.restore(this.chat, b.id, v.id);
          await this.reload();
        });
      });
      row.append(back);
    }
    return row;
  }

  openDeleted() {
    $("blk-history-title").textContent = "Deleted blocks";
    const rows = this.deleted.map((b) => {
      const row = el("li", "vrow");
      row.append(el("span", "", `${b.title} (${typeName[b.type].toLowerCase()})`));
      const back = el("button", "textlink", "Restore");
      back.type = "button";
      back.addEventListener("click", async () => {
        $("blk-history").close();
        await this.act(async () => {
          await api.undelete(this.chat, b.id);
          await this.reload();
        });
      });
      row.append(back);
      return row;
    });
    $("blk-history-list").replaceChildren(...rows);
    $("blk-history").showModal();
  }
}
