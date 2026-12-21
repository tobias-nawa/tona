// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Right editorial detail pane for Workspace Todos: Due/List popovers, source jump, inline Steps, and task AI dock.
import { todosApi } from "./api.js";
import { onLocaleChange, t as tr } from "./i18n.js";
import { dueText } from "./todos-due.js";
import { createStreamCoalescer } from "./stream-buffer.js";

const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";

export function makeCheckSvg() {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", "M3.5 8.5l3 3 6-6.5");
  svg.append(path);
  return svg;
}

export function makeListIconSvg() {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "ic ic-sm");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", "M3 4.5h10M3 8h10M3 11.5h6");
  svg.append(path);
  return svg;
}

const DUE_OPTIONS = [
  ["today", "todos.today"],
  ["tomorrow", "todos.tomorrow"],
  ["week", "todos.next_week"],
  ["none", "todos.no_due_date"],
];

// TODO_HISTORY_BYTES matches maxTodoHistoryBytes in app/internal/server/todos_history.go.
export const TODO_HISTORY_BYTES = 24 * 1024;

const utf8Len = (s) => new TextEncoder().encode(s || "").length;

// todoChatHistory returns the most recent finished turns whose content fits TODO_HISTORY_BYTES.
export function todoChatHistory(entries) {
  const out = [];
  let used = 0;
  const done = (entries || []).filter((m) => !m.pending && !m.error);
  for (let i = done.length - 1; i >= 0; i--) {
    const cost = utf8Len(done[i].q) + utf8Len(done[i].a);
    if (used + cost > TODO_HISTORY_BYTES) break;
    used += cost;
    out.unshift({ role: "user", content: done[i].q }, { role: "assistant", content: done[i].a });
  }
  return out;
}

function applyTodoAskEvent(st, entry, coalescer, name, data) {
  if (name === "delta" && data?.text) {
    st.acc += data.text;
    entry.a = st.acc;
    coalescer.schedule();
    return;
  }
  if (name === "done") {
    st.done = true;
    entry.pending = false;
    if (data?.content) {
      st.acc = data.content;
      entry.a = data.content;
    } else if (!st.acc) {
      entry.a = tr("todos.error_engine");
      entry.error = true;
    }
    coalescer.flushNow();
    return;
  }
  if (name === "error") {
    st.errored = true;
    entry.pending = false;
    entry.error = true;
    entry.a = st.acc || data?.message || tr("todos.error_engine");
    coalescer.flushNow();
  }
}

function finishAbortedTodoAsk(st, entry, coalescer) {
  entry.pending = false;
  entry.error = !st.acc;
  if (!st.acc) {
    entry.a = tr("notes.chat_stopped");
  }
  coalescer.flushNow();
}

export async function streamTodoAsk(run, signal, entry, coalescer) {
  const st = { acc: "", done: false, errored: false };
  try {
    await run((name, data) => {
      if (!signal.aborted) applyTodoAskEvent(st, entry, coalescer, name, data);
    });
    if (signal.aborted) {
      finishAbortedTodoAsk(st, entry, coalescer);
      return;
    }
    entry.pending = false;
    if (!st.done && !st.errored && !st.acc) {
      entry.a = tr("todos.error_engine");
      entry.error = true;
    }
    coalescer.flushNow();
  } catch (err) {
    coalescer.cancel();
    if (err?.name === "AbortError" || signal.aborted) {
      finishAbortedTodoAsk(st, entry, coalescer);
      return;
    }
    entry.pending = false;
    entry.error = true;
    entry.a = st.acc || err?.message || tr("todos.error_engine");
    coalescer.flushNow();
  }
}

export class TodoDetail {
  constructor(cb) {
    this.cb = cb;
    this.current = null;
    this.lists = [];
    this.chats = new Map();
    this.subtaskQueues = new Map();
    this.askAbort = null;
    this.askCoalescer = null;
    this.wire();
    onLocaleChange(() => {
      if (this.current) this.render(this.current, this.lists);
    });
  }

  wire() {
    $("todo-detail-close").addEventListener("click", () => this.cb.onClose());
    $("todo-detail-delete").addEventListener("click", () => {
      if (this.current) this.cb.onDelete(this.current);
    });
    $("todo-detail-chk").addEventListener("click", () => {
      if (this.current) this.cb.onToggle(this.current);
    });
    $("todo-detail-title").addEventListener("change", () => this.saveTitle());
    $("todo-detail-title").addEventListener("input", () => this.growTitle());
    $("todo-due-trigger").addEventListener("click", (ev) => this.toggleDuePopover(ev));
    $("todo-list-trigger").addEventListener("click", (ev) => this.toggleListPopover(ev));
    $("todo-origin-jump").addEventListener("click", () => this.jumpToOrigin());
    $("todo-subtask-form").addEventListener("submit", (ev) => this.addSubtask(ev));
    $("todo-chat-form").addEventListener("submit", (ev) => this.askTaskAI(ev));
    document.addEventListener("click", () => this.closePopovers());
  }

  closePopovers() {
    $("todo-due-popover").hidden = true;
    $("todo-list-popover").hidden = true;
    $("todo-due-trigger").setAttribute("aria-expanded", "false");
    $("todo-list-trigger").setAttribute("aria-expanded", "false");
  }

  render(todo, lists) {
    const queued = todo && this.subtaskQueues.get(todo.id);
    this.current = queued?.pending > 0 ? { ...todo, subtasks: queued.subtasks } : (todo || null);
    this.lists = lists || [];
    const pane = $("todo-detail");
    if (!this.current) {
      pane.hidden = true;
      this.closePopovers();
      return;
    }
    pane.hidden = false;
    const t = this.current;
    const chk = $("todo-detail-chk");
    chk.setAttribute("aria-checked", String(Boolean(t.done)));
    chk.replaceChildren();
    if (t.done) chk.append(makeCheckSvg());
    const titleEl = $("todo-detail-title");
    if (document.activeElement !== titleEl) {
      titleEl.value = t.title || "";
    }
    this.growTitle();
    $("todo-due-trigger-text").textContent = dueText(t) || tr("todos.set_due_date");
    $("todo-due-trigger").classList.toggle("is-overdue", t.due_bucket === "overdue");
    $("todo-list-trigger-text").textContent = t.list_name || tr("todos.list_label");
    this.renderOrigin(t);
    this.renderSubtasks(t);
    this.renderChat(t.id);
  }

  growTitle() {
    const el = $("todo-detail-title");
    const lines = Math.max(1, Math.min(6, Math.ceil((el.value.length || 1) / 28)));
    el.rows = lines;
  }

  renderOrigin(t) {
    const wrap = $("todo-origin-wrap");
    if (!t.source_label && !t.excerpt) {
      wrap.hidden = true;
      return;
    }
    wrap.hidden = false;
    $("todo-origin-label").textContent = t.source_label || "";
    const jump = $("todo-origin-jump");
    if (t.source_kind === "note") {
      jump.textContent = tr("todos.open_note");
      jump.hidden = false;
    } else if (t.source_kind === "doc") {
      jump.textContent = tr("todos.open_document");
      jump.hidden = false;
    } else {
      jump.hidden = true;
    }
    $("todo-origin-excerpt").textContent = t.excerpt || "";
  }

  renderSubtasks(t) {
    const host = $("todo-subtask-list");
    host.replaceChildren();
    const list = t.subtasks || [];
    list.forEach((st, idx) => {
      const row = document.createElement("div");
      row.className = `todo-subtask-row${st.done ? " is-done" : ""}`;
      const chk = document.createElement("button");
      chk.type = "button";
      chk.className = "todo-chk";
      chk.setAttribute("role", "checkbox");
      chk.setAttribute("aria-checked", String(Boolean(st.done)));
      chk.setAttribute("aria-label", tr(st.done ? "todos.mark_step_open_aria" : "todos.mark_step_done_aria"));
      if (st.done) chk.append(makeCheckSvg());
      chk.addEventListener("click", () => this.toggleSubtask(idx));
      const label = document.createElement("span");
      label.textContent = st.text;
      row.append(chk, label);
      host.append(row);
    });
  }

  renderChat(todoId) {
    const msgs = this.chats.get(todoId) || [];
    const host = $("todo-chat-thread");
    host.replaceChildren();
    host.hidden = msgs.length === 0;
    for (const m of msgs) {
      const q = document.createElement("div");
      q.className = "todo-chat-q";
      q.textContent = m.q;
      const a = document.createElement("div");
      a.className = "todo-chat-a";
      a.textContent = m.a;
      host.append(q, a);
    }
    if (msgs.length > 0) host.scrollTop = host.scrollHeight;
  }

  async saveTitle() {
    if (!this.current) return;
    const next = $("todo-detail-title").value.trim();
    if (!next || next === this.current.title) return;
    await this.cb.onPatch(this.current.id, { title: next });
  }

  toggleDuePopover(ev) {
    ev.stopPropagation();
    const pop = $("todo-due-popover");
    const open = pop.hidden;
    this.closePopovers();
    if (!open || !this.current) return;
    pop.replaceChildren();
    for (const [bucket, key] of DUE_OPTIONS) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = `todo-pop-item${this.current.due_bucket === bucket ? " is-active" : ""}`;
      b.setAttribute("role", "menuitem");
      b.textContent = tr(key);
      b.addEventListener("click", () => {
        this.closePopovers();
        this.cb.onPatch(this.current.id, { due_bucket: bucket });
      });
      pop.append(b);
    }
    pop.hidden = false;
    $("todo-due-trigger").setAttribute("aria-expanded", "true");
  }

  toggleListPopover(ev) {
    ev.stopPropagation();
    const pop = $("todo-list-popover");
    const open = pop.hidden;
    this.closePopovers();
    if (!open || !this.current) return;
    pop.replaceChildren();
    const names = this.lists.map((l) => l.name);
    for (const name of [...names, ""]) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = `todo-pop-item${(this.current.list_name || "") === name ? " is-active" : ""}`;
      b.setAttribute("role", "menuitem");
      b.textContent = name || tr("todos.no_list");
      b.addEventListener("click", () => {
        this.closePopovers();
        this.cb.onPatch(this.current.id, { list_name: name });
      });
      pop.append(b);
    }
    pop.hidden = false;
    $("todo-list-trigger").setAttribute("aria-expanded", "true");
  }

  jumpToOrigin() {
    if (!this.current) return;
    if (this.current.source_kind === "note" && this.current.source_ref) {
      const pagePath = this.current.source_ref.split("#")[0];
      this.cb.onOpenNote?.(pagePath);
    } else if (this.current.source_kind === "doc" && this.current.source_ref) {
      this.cb.onOpenDocument?.(this.current.source_ref);
    }
  }

  dropPendingSubtasks(todoId) {
    const entry = this.subtaskQueues.get(todoId);
    if (entry) {
      entry.aborted = true;
      this.subtaskQueues.delete(todoId);
    }
  }

  queueSubtaskUpdate(next) {
    if (!this.current) return Promise.resolve();
    const todoId = this.current.id;
    const snapshot = next.map((st) => ({ ...st }));
    this.current = { ...this.current, subtasks: snapshot };
    this.renderSubtasks(this.current);
    const entry = this.subtaskQueues.get(todoId) || { chain: Promise.resolve(), pending: 0, subtasks: snapshot, aborted: false };
    entry.pending += 1;
    entry.subtasks = snapshot;
    entry.chain = entry.chain
      .catch(() => null)
      .then(() => (entry.aborted ? null : this.cb.onPatch(todoId, { subtasks: snapshot })))
      .finally(() => {
        entry.pending -= 1;
        if (entry.pending <= 0 && this.subtaskQueues.get(todoId) === entry) {
          this.subtaskQueues.delete(todoId);
        }
      });
    this.subtaskQueues.set(todoId, entry);
    return entry.chain;
  }

  toggleSubtask(idx) {
    if (!this.current) return Promise.resolve();
    const next = (this.current.subtasks || []).map((st, i) => (i === idx ? { ...st, done: !st.done } : st));
    return this.queueSubtaskUpdate(next);
  }

  addSubtask(ev) {
    ev.preventDefault();
    if (!this.current) return Promise.resolve();
    const inp = $("todo-subtask-input");
    const text = inp.value.trim();
    if (!text) return Promise.resolve();
    const next = [...(this.current.subtasks || []), { text, done: false }];
    inp.value = "";
    return this.queueSubtaskUpdate(next);
  }

  async askTaskAI(ev) {
    ev.preventDefault();
    if (!this.current) return;
    const inp = $("todo-chat-input");
    const q = inp.value.trim();
    if (!q) return;
    inp.value = "";
    const todoId = this.current.id;
    const history = todoChatHistory(this.chats.get(todoId));
    const entry = { q, a: tr("common.thinking"), pending: true, error: false };
    const list = [...(this.chats.get(todoId) || []), entry];
    const entryIdx = list.length - 1;
    this.chats.set(todoId, list);
    this.renderChat(todoId);
    const host = $("todo-chat-thread");
    const ansEl = host.lastElementChild;
    this.askAbort?.abort();
    this.askCoalescer?.cancel();
    const ac = new AbortController();
    this.askAbort = ac;
    const coalescer = createStreamCoalescer(() => {
      if (this.current?.id !== todoId) return;
      const target = ansEl?.isConnected ? ansEl : host.querySelectorAll(".todo-chat-a")[entryIdx];
      if (target) {
        target.textContent = entry.a;
        host.scrollTop = host.scrollHeight;
      }
    });
    this.askCoalescer = coalescer;
    await streamTodoAsk((onEv) => todosApi.ask(todoId, { content: q, history }, ac.signal, onEv), ac.signal, entry, coalescer);
  }
}

function buildTodoRowSub(t, view) {
  const meta = [];
  if (t.source_label) meta.push(t.source_label);
  const dupList = t.source_label && t.list_name && t.source_label.toLowerCase().includes(t.list_name.toLowerCase());
  if (!view.startsWith("list:") && t.list_name && !dupList) meta.push(t.list_name);
  if (!meta.length) return null;
  const sub = document.createElement("span");
  sub.className = "todo-sub";
  meta.forEach((part, idx) => {
    if (idx > 0) {
      const dot = document.createElement("span");
      dot.className = "todo-meta-dot";
      dot.setAttribute("aria-hidden", "true");
      dot.textContent = "\u00b7";
      sub.append(dot);
    }
    const span = document.createElement("span");
    span.textContent = part;
    sub.append(span);
  });
  return sub;
}

export function buildTodoRow(t, opts) {
  const { selectedId, view, hideDue, onSelect, onToggle } = opts;
  const isSelected = t.id === selectedId;
  const li = document.createElement("li");
  li.className = `todo-row${t.done ? " is-done" : ""}`;
  li.dataset.todoId = t.id;
  li.setAttribute("aria-current", isSelected ? "true" : "false");
  li.addEventListener("click", () => onSelect(t.id));
  const chk = document.createElement("button");
  chk.type = "button";
  chk.className = "todo-chk";
  chk.setAttribute("role", "checkbox");
  chk.setAttribute("aria-checked", String(Boolean(t.done)));
  chk.setAttribute("aria-label", tr(t.done ? "todos.reopen_task_aria" : "todos.complete_task_aria"));
  if (t.done) chk.append(makeCheckSvg());
  chk.addEventListener("click", (ev) => { ev.stopPropagation(); onToggle(t); });
  const main = document.createElement("button");
  main.type = "button";
  main.className = "todo-main";
  main.setAttribute("aria-expanded", String(isSelected));
  main.addEventListener("click", (ev) => { ev.stopPropagation(); onSelect(t.id); });
  const top = document.createElement("span");
  top.className = "todo-top";
  const title = document.createElement("span");
  title.className = "todo-title";
  title.textContent = t.title;
  top.append(title);
  if (dueText(t) && !hideDue) {
    const due = document.createElement("span");
    due.className = `todo-due${t.due_bucket === "overdue" ? " is-overdue" : ""}`;
    due.textContent = dueText(t);
    top.append(due);
  }
  main.append(top);
  const sub = buildTodoRowSub(t, view);
  if (sub) main.append(sub);
  li.append(chk, main);
  return li;
}
