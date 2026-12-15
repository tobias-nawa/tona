// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inline Version history timeline scrubber and line diff view for Notes (#658).
// All DOM nodes are created with document.createElement and textContent (strict CSP, zero innerHTML).
import { notesApi as api } from "./api.js";
import { formatDateTime, onLocaleChange, t } from "./i18n.js";

const $ = (id) => document.getElementById(id);
const MAX_DP_CELLS = 250000;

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

function splitLines(text) {
  if (!text) {
    return [];
  }
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  // Drop the empty sentinel after a trailing newline so EOF newlines do not emit bogus blank diff rows.
  if (lines.length > 0 && lines[lines.length - 1] === "") {
    lines.pop();
  }
  return lines;
}

function buildLcsTable(a, b) {
  const m = a.length;
  const n = b.length;
  const cols = n + 1;
  const dp = new Int32Array((m + 1) * cols);
  for (let i = m - 1; i >= 0; i -= 1) {
    const row = i * cols;
    const next = (i + 1) * cols;
    for (let j = n - 1; j >= 0; j -= 1) {
      if (a[i] === b[j]) {
        dp[row + j] = dp[next + j + 1] + 1;
      } else {
        dp[row + j] = dp[next + j] >= dp[row + j + 1] ? dp[next + j] : dp[row + j + 1];
      }
    }
  }
  return dp;
}

function backtrackLcs(a, b, dp) {
  const cols = b.length + 1;
  const ops = [];
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) {
      ops.push({ kind: "ctx", text: a[i] });
      i += 1;
      j += 1;
    } else if (dp[(i + 1) * cols + j] >= dp[i * cols + j + 1]) {
      ops.push({ kind: "del", text: a[i] });
      i += 1;
    } else {
      ops.push({ kind: "add", text: b[j] });
      j += 1;
    }
  }
  while (i < a.length) {
    ops.push({ kind: "del", text: a[i] });
    i += 1;
  }
  while (j < b.length) {
    ops.push({ kind: "add", text: b[j] });
    j += 1;
  }
  return ops;
}

export function diffLines(oldText, newText) {
  const a = splitLines(oldText);
  const b = splitLines(newText);
  let start = 0;
  while (start < a.length && start < b.length && a[start] === b[start]) {
    start += 1;
  }
  let endA = a.length;
  let endB = b.length;
  while (endA > start && endB > start && a[endA - 1] === b[endB - 1]) {
    endA -= 1;
    endB -= 1;
  }
  const midA = a.slice(start, endA);
  const midB = b.slice(start, endB);
  const prefix = a.slice(0, start).map((text) => ({ kind: "ctx", text }));
  const suffix = a.slice(endA).map((text) => ({ kind: "ctx", text }));
  if (midA.length * midB.length > MAX_DP_CELLS) {
    return [
      ...prefix,
      ...midA.map((text) => ({ kind: "del", text })),
      ...midB.map((text) => ({ kind: "add", text })),
      ...suffix,
    ];
  }
  return [...prefix, ...backtrackLcs(midA, midB, buildLcsTable(midA, midB)), ...suffix];
}

function diffStatsNode(added, removed) {
  const stats = el("span", "nh-diff-stats");
  if (added === 0 && removed === 0) {
    stats.append(el("span", "nh-stat-eq", t("notes.diff_none", null, "No changes")));
    return stats;
  }
  if (added > 0) {
    stats.append(el("span", "nh-stat-add", `+${added}`));
  }
  if (removed > 0) {
    stats.append(el("span", "nh-stat-del", `-${removed}`));
  }
  return stats;
}

export function renderDiff(oldText, newText, title) {
  const ops = diffLines(oldText, newText);
  let added = 0;
  let removed = 0;
  for (const op of ops) {
    if (op.kind === "add") {
      added += 1;
    } else if (op.kind === "del") {
      removed += 1;
    }
  }
  const wrap = el("div", "nh-diff");
  wrap.setAttribute("role", "region");
  wrap.setAttribute("aria-label", title);
  const head = el("div", "nh-diff-head");
  head.append(el("span", "nh-diff-title", title), diffStatsNode(added, removed));
  wrap.append(head);
  if (added === 0 && removed === 0) {
    wrap.append(el("p", "nh-diff-empty", t("notes.diff_empty", null, "No differences between these versions.")));
    return wrap;
  }
  const body = el("div", "nh-diff-body");
  body.setAttribute("role", "list");
  for (const op of ops) {
    const row = el("div", `nh-line nh-line-${op.kind}`);
    row.setAttribute("role", "listitem");
    const marker = op.kind === "add" ? "+" : op.kind === "del" ? "-" : " ";
    const gutter = el("span", "nh-gutter", marker);
    gutter.setAttribute("aria-hidden", "true");
    row.append(gutter, el("span", "nh-code", op.text || "\u00a0"));
    body.append(row);
  }
  wrap.append(body);
  return wrap;
}

function formatSize(bytes) {
  const n = Number(bytes) || 0;
  return n < 1024 ? `${n} B` : `${(n / 1024).toFixed(1)} KB`;
}

function formatTime(iso) {
  return formatDateTime(iso);
}

export class NotesHistory {
  constructor(cb) {
    this.cb = cb;
    this.active = false;
    this.pagePath = "";
    this.versions = [];
    this.index = 0;
    this.showDiff = false;
    this.cache = new Map();
    this.reqSeq = 0;
  }

  wire() {
    $("note-history-slider").addEventListener("input", (ev) => {
      this.showIndex(Number(ev.target.value));
    });
    $("note-history-prev").addEventListener("click", () => this.step(-1));
    $("note-history-next").addEventListener("click", () => this.step(1));
    $("note-history-diff").addEventListener("click", () => this.toggleDiff());
    $("note-history-restore").addEventListener("click", () => this.restore());
    $("note-history-done").addEventListener("click", () => this.close(true));
    document.addEventListener("keydown", (ev) => this.onKeyDown(ev));
    onLocaleChange(() => {
      this.paintCount();
      if (this.active) {
        this.syncBar();
      }
    });
  }

  onKeyDown(ev) {
    if (!this.active || ev.defaultPrevented || document.querySelector("dialog[open]")) {
      return;
    }
    if ($("app").dataset.section !== "notes") {
      return;
    }
    if (ev.key === "Escape") {
      ev.preventDefault();
      this.close(true);
      $("note-versions-open").focus();
      return;
    }
    if (ev.altKey || ev.ctrlKey || ev.metaKey) {
      return;
    }
    const tag = ev.target ? ev.target.tagName : "";
    // Native range input already steps on ArrowLeft/ArrowRight and fires input; avoid stepping twice.
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
      return;
    }
    if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      this.step(-1);
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      this.step(1);
    }
  }

  setVersions(path, newestFirst) {
    if (path !== this.pagePath) {
      this.pagePath = path;
      this.cache.clear();
    }
    this.versions = [...newestFirst].reverse();
    this.paintCount();
  }

  paintCount() {
    const count = this.versions.length;
    $("note-versions-count").textContent = count === 1
      ? t("notes.versions_count_one", null, "1 version")
      : t("notes.versions_count_other", { count }, `${count} versions`);
  }

  reset() {
    this.close(false);
    this.pagePath = "";
    this.versions = [];
    this.cache.clear();
    this.paintCount();
  }

  async toggle() {
    if (this.active) {
      this.close(true);
      return;
    }
    await this.open();
  }

  async open() {
    const seq = ++this.reqSeq;
    const startPath = this.pagePath;
    if (!(await this.cb.settle())) {
      return;
    }
    if (seq !== this.reqSeq || this.pagePath !== startPath) {
      return;
    }
    if (this.cb.refreshVersions) {
      let ok;
      try {
        ok = await this.cb.refreshVersions();
      } catch (err) {
        if (seq === this.reqSeq && this.pagePath === startPath) {
          this.cb.onError?.(err);
        }
        return;
      }
      if (ok === false || seq !== this.reqSeq || this.pagePath !== startPath) {
        return;
      }
    }
    this.cb.exitEdit();
    this.active = true;
    this.showDiff = false;
    const total = this.versions.length;
    this.index = total >= 2 ? total - 2 : 0;
    $("note-history-bar").hidden = false;
    $("note-versions-open").setAttribute("aria-expanded", "true");
    await this.showIndex(this.index);
    if (!this.active || this.pagePath !== startPath) {
      return;
    }
    const focusEl = total > 1 ? $("note-history-slider") : $("note-history-done");
    focusEl.focus();
  }

  close(restoreView = true, nextPath = null) {
    const wasActive = this.active;
    const pathChanged = nextPath !== null && nextPath !== this.pagePath;
    this.active = false;
    this.showDiff = false;
    if (wasActive || pathChanged || nextPath === null) {
      this.reqSeq += 1;
    }
    if (pathChanged) {
      this.pagePath = nextPath;
      this.versions = [];
      this.cache.clear();
      this.paintCount();
    }
    $("note-history-bar").hidden = true;
    $("note-versions-open").setAttribute("aria-expanded", "false");
    $("note-history-diff").setAttribute("aria-pressed", "false");
    if (wasActive && restoreView) {
      this.cb.onExit();
    }
  }

  step(delta) {
    if (!this.active || this.versions.length === 0) {
      return;
    }
    const next = Math.max(0, Math.min(this.versions.length - 1, this.index + delta));
    if (next !== this.index) {
      this.showIndex(next);
    }
  }

  toggleDiff() {
    if (!this.active || this.versions.length < 2) {
      return;
    }
    this.showDiff = !this.showDiff;
    this.showIndex(this.index);
  }

  async fetchText(version) {
    if (this.cache.has(version.id)) {
      return this.cache.get(version.id);
    }
    const path = this.pagePath;
    const { text } = await api.version(path, version.id);
    if (this.pagePath === path) {
      this.cache.set(version.id, text);
    }
    return text;
  }

  async showIndex(rawIndex) {
    const total = this.versions.length;
    this.index = total > 0 ? Math.max(0, Math.min(total - 1, rawIndex)) : 0;
    this.syncBar();
    if (total === 0) {
      return;
    }
    const seq = ++this.reqSeq;
    try {
      if (this.showDiff && total >= 2) {
        await this.renderDiffFor(this.index, seq);
        return;
      }
      const text = await this.fetchText(this.versions[this.index]);
      if (seq === this.reqSeq && this.active) {
        this.cb.renderSnapshot(text);
      }
    } catch (err) {
      if (seq === this.reqSeq && this.active) {
        this.cb.onError(err);
      }
    }
  }

  async renderDiffFor(idx, seq) {
    const last = this.versions.length - 1;
    const fromIdx = idx < last ? idx : last - 1;
    const [fromText, toText] = await Promise.all([
      this.fetchText(this.versions[fromIdx]),
      this.fetchText(this.versions[last]),
    ]);
    if (seq !== this.reqSeq || !this.active) {
      return;
    }
    const title = t("notes.diff_title", { from: fromIdx + 1 }, `Changes from Version ${fromIdx + 1} to Current`);
    $("note-view").replaceChildren(renderDiff(fromText, toText, title));
  }

  syncBar() {
    const total = this.versions.length;
    const slider = $("note-history-slider");
    const isCurrent = total > 0 && this.index === total - 1;
    slider.min = "0";
    slider.max = String(Math.max(0, total - 1));
    slider.value = String(this.index);
    slider.disabled = total <= 1;
    $("note-history-prev").disabled = total <= 1 || this.index <= 0;
    $("note-history-next").disabled = total <= 1 || this.index >= total - 1;
    const diffBtn = $("note-history-diff");
    diffBtn.disabled = total < 2;
    diffBtn.setAttribute("aria-pressed", String(this.showDiff && total >= 2));
    $("note-history-restore").hidden = total === 0 || isCurrent;
    if (total === 0) {
      const empty = t("notes.no_saved_versions", null, "No saved versions");
      $("note-history-label").textContent = empty;
      $("note-history-meta").textContent = t("notes.no_saved_versions_hint", null, "Edit and save this page to start version history.");
      slider.setAttribute("aria-valuetext", empty);
      return;
    }
    const v = this.versions[this.index];
    const vars = { index: this.index + 1, total };
    const label = isCurrent
      ? t("notes.version_of_current", vars, `Version ${this.index + 1} of ${total} · Current`)
      : t("notes.version_of", vars, `Version ${this.index + 1} of ${total}`);
    const meta = `${formatTime(v.time)} · ${formatSize(v.size)}`;
    $("note-history-label").textContent = label;
    $("note-history-meta").textContent = meta;
    slider.setAttribute("aria-valuetext", `${label}, ${meta}`);
  }

  async restore() {
    if (!this.active || this.versions.length === 0) {
      return;
    }
    const target = this.versions[this.index];
    if (!target || this.index === this.versions.length - 1) {
      return;
    }
    await this.cb.onRestore(target);
  }
}
