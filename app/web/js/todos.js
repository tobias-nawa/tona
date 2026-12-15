// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unified Workspace Todos controller: 4 core views, user lists, quick-add parser preview, 2-way note sync, and undo.
import { todosApi } from "./api.js";
import { onLocaleChange, t as tr } from "./i18n.js";
import { createStreamCoalescer } from "./stream-buffer.js";
import { TodoDetail, makeCheckSvg, makeListIconSvg, streamTodoAsk, todoChatHistory } from "./todos-detail.js";
import { TodoPlanner } from "./todos-plan.js";

const $ = (id) => document.getElementById(id);
const VIEW_KEYS = { today: "todos.today", upcoming: "todos.upcoming", all: "todos.all_open", completed: "todos.completed" };
const RE_QUICK_TAG = /(?:^|\s)#([\p{L}\p{N}_-]{1,40})/u;
const RE_QUICK_ISO = /\b(\d{4}-\d{2}-\d{2})\b/;
const RE_QUICK_TODAY = /\b(?:today|heute)\b/i;
const RE_QUICK_TOMORROW = /\b(?:tomorrow|morgen)\b/i;
// Keep in sync with reNextWeek + reWeekday in app/internal/todos/parse.go.
const RE_QUICK_WEEK =
  /\b(?:next\s+week|n(?:\u00e4|ae)chste\s+woche|monday|tuesday|wednesday|thursday|friday|saturday|sunday|montag|dienstag|mittwoch|donnerstag|freitag|samstag|sonntag)\b/i;

export function parseQuickAddTokens(raw) {
  let text = raw.trim();
  let tag = "";
  const tagM = text.match(RE_QUICK_TAG);
  if (tagM) {
    tag = tagM[1];
    text = text.replace(tagM[0], " ").trim();
  }
  const isoM = text.match(RE_QUICK_ISO);
  if (isoM) return { tag, hasDue: true, dueLabel: isoM[1] };
  if (RE_QUICK_TODAY.test(text)) return { tag, hasDue: true, dueLabel: tr("todos.today") };
  if (RE_QUICK_TOMORROW.test(text)) return { tag, hasDue: true, dueLabel: tr("todos.tomorrow") };
  if (RE_QUICK_WEEK.test(text)) return { tag, hasDue: true, dueLabel: tr("todos.next_week") };
  return { tag, hasDue: false, dueLabel: "" };
}

function previewQuickAdd(raw, activeView, lists) {
  const parsed = parseQuickAddTokens(raw);
  const dueLabel = parsed.hasDue ? parsed.dueLabel : (activeView === "today" ? tr("todos.today") : "");
  let listName = activeView.startsWith("list:") ? activeView.slice(5) : "";
  if (parsed.tag) {
    const match = (lists || []).find((l) => l.name.toLowerCase().startsWith(parsed.tag.toLowerCase()));
    listName = match ? match.name : parsed.tag;
  }
  return [dueLabel, listName].filter(Boolean).join(" \u00b7 ");
}

export class Todos {
  constructor(cb = {}) {
    this.cb = cb;
    this.view = "today";
    this.selectedId = null;
    this.refreshSeq = 0;
    this.todos = [];
    this.counts = { today: 0, upcoming: 0, all: 0, completed: 0 };
    this.lists = [];
    this.loaded = false;
    this.undoAction = null;
    this.toastTimer = null;
    this.listChats = [];
    this.listAskAbort = null;
    this.listAskCoalescer = null;
    this.detail = new TodoDetail({
      onClose: () => this.closeDetail(), onToggle: (t) => this.toggleTodo(t),
      onDelete: (t) => this.deleteTodo(t), onPatch: (id, patch) => this.patchTodo(id, patch),
      onOpenNote: (path) => this.cb.openNote?.(path), onOpenDocument: (id) => this.cb.openDocument?.(id),
    });
    this.planner = new TodoPlanner({ onCancel: () => this.setView("today"), onApplied: (res) => this.afterPlanApplied(res) });
    this.wire();
    onLocaleChange(() => this.loaded && this.render());
  }

  wire() {
    for (const btn of document.querySelectorAll("[data-todo-view]")) {
      btn.addEventListener("click", () => this.setView(btn.dataset.todoView));
    }
    $("todo-plan-open").addEventListener("click", () => this.openPlan());
    $("todo-phone-views").addEventListener("click", () => this.setPhoneScreen("views"));
    $("todo-phone-plan").addEventListener("click", () => this.openPlan());
    $("todo-quick-add-input").addEventListener("input", () => this.updateQuickHint());
    $("todo-quick-add-form").addEventListener("submit", (ev) => this.submitQuickAdd(ev));
    $("todo-list-chat-form").addEventListener("submit", (ev) => this.askListAI(ev));
    $("todo-toast-undo").addEventListener("click", () => this.runUndo());
    $("todo-new-list").addEventListener("click", () => {
      $("todo-list-name-input").value = "";
      $("todo-list-dialog").showModal();
      $("todo-list-name-input").focus();
    });
    $("todo-list-cancel").addEventListener("click", () => $("todo-list-dialog").close());
    $("todo-list-form").addEventListener("submit", (ev) => this.createList(ev));
  }

  setPhoneScreen(name) {
    $("view-todos").dataset.phoneScreen = name;
  }

  notice(msg) {
    const el = $("todo-notice");
    el.textContent = msg || "";
    el.hidden = !msg;
  }

  showToast(msg, undoFn = null) {
    $("todo-toast-msg").textContent = msg;
    this.undoAction = undoFn;
    $("todo-toast-undo").hidden = !undoFn;
    $("todo-toast").hidden = false;
    clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => { $("todo-toast").hidden = true; }, 5500);
  }

  async runUndo() {
    const fn = this.undoAction;
    this.undoAction = null;
    $("todo-toast").hidden = true;
    if (!fn) return;
    try {
      await fn();
      await this.refresh();
    } catch (err) {
      this.notice(err.message);
    }
  }

  async show() {
    this.loaded = true;
    this.setPhoneScreen("list");
    await this.refresh();
  }

  async refreshCount() {
    try {
      const resp = await todosApi.list("today");
      this.counts = resp.counts || this.counts;
      this.updateRailCount();
    } catch {
      // ignore background count errors before or during sign-out
    }
  }

  updateRailCount() {
    const badge = $("rail-todo-count");
    if (!badge) return;
    const n = this.counts.today || 0;
    badge.textContent = n > 0 ? String(n) : "";
    badge.hidden = n <= 0;
  }

  async refresh() {
    const seq = ++this.refreshSeq;
    this.notice("");
    if (this.view === "plan") { this.renderChrome(); return; }
    const isList = this.view.startsWith("list:");
    const qView = isList ? "list" : this.view;
    const qList = isList ? this.view.slice(5) : "";
    try {
      const resp = await todosApi.list(qView, qList);
      if (seq !== this.refreshSeq) return;
      this.todos = resp.todos || [];
      this.counts = resp.counts || { today: 0, upcoming: 0, all: 0, completed: 0 };
      this.lists = resp.lists || [];
      this.render();
    } catch (err) {
      if (seq !== this.refreshSeq) return;
      this.notice(err.message || tr("todos.error_load"));
    }
  }

  async setView(view) {
    if (view !== "plan") this.planner.cancel();
    this.view = view;
    this.setPhoneScreen("list");
    await this.refresh();
  }

  async openPlan() {
    this.refreshSeq += 1;
    this.view = "plan";
    this.selectedId = null;
    this.setPhoneScreen("list");
    this.renderChrome();
    await this.planner.open();
  }

  async afterPlanApplied(res) {
    this.view = "today";
    await this.refresh();
    const prev = res.previous || [];
    const undoFn = prev.length > 0 ? () => todosApi.applyPlan({ restore: prev }) : null;
    this.showToast(tr("todos.toast_plan_applied"), undoFn);
  }

  closeDetail() {
    this.selectedId = null;
    this.setPhoneScreen("list");
    this.renderList();
    this.detail.render(null, this.lists);
    this.syncListChatDock();
  }

  syncListChatDock() {
    $("todo-list-chat-dock").hidden = Boolean(this.selectedId) || this.view === "plan";
  }

  render() {
    this.renderChrome();
    this.renderList();
    const sel = this.todos.find((t) => t.id === this.selectedId) || null;
    if (!sel) {
      this.selectedId = null;
      if ($("view-todos")?.dataset.phoneScreen === "detail") this.setPhoneScreen("list");
    }
    this.detail.render(sel, this.lists);
    this.syncListChatDock();
  }

  renderChrome() {
    const isPlan = this.view === "plan";
    $("todo-plan-workspace").hidden = !isPlan;
    $("todo-list-pane").hidden = isPlan;
    if (isPlan) $("todo-detail").hidden = true;
    this.syncListChatDock();
    $("todo-cnt-today").textContent = String(this.counts.today || 0);
    $("todo-cnt-upcoming").textContent = String(this.counts.upcoming || 0);
    $("todo-cnt-all").textContent = String(this.counts.all || 0);
    $("todo-cnt-completed").textContent = String(this.counts.completed || 0);
    this.updateRailCount();
    for (const b of document.querySelectorAll("[data-todo-view]")) {
      b.setAttribute("aria-current", b.dataset.todoView === this.view ? "true" : "false");
    }
    $("todo-plan-open").setAttribute("aria-current", isPlan ? "true" : "false");
    this.renderListsNav();
  }

  renderListsNav() {
    const host = $("todo-project-list");
    host.replaceChildren();
    for (const entry of this.lists) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "todo-view-btn";
      const key = "list:" + entry.name;
      btn.setAttribute("aria-current", this.view === key ? "true" : "false");
      const name = document.createElement("span");
      name.className = "todo-view-name";
      name.textContent = entry.name;
      const cnt = document.createElement("span");
      cnt.className = "todo-view-count";
      cnt.textContent = String(entry.count || 0);
      btn.append(makeListIconSvg(), name, cnt);
      btn.addEventListener("click", () => this.setView(key));
      host.append(btn);
    }
  }

  renderList() {
    const title = this.view.startsWith("list:") ? this.view.slice(5) : tr(VIEW_KEYS[this.view] || "nav.todos");
    $("todo-list-title").textContent = title;
    const n = this.todos.length;
    $("todo-list-meta").textContent = tr(n === 1 ? "todos.count_one" : "todos.count_other", { count: n });
    const host = $("todo-scroll");
    host.replaceChildren();
    if (n === 0) {
      const p = document.createElement("p");
      p.className = "todo-empty";
      p.textContent = tr("todos.empty_view");
      host.append(p);
      return;
    }
    const addGroup = (label, items, isOverdue, hideDue) => {
      if (!items.length) return;
      if (label) {
        const h = document.createElement("p");
        h.className = `todo-group-label${isOverdue ? " is-overdue" : ""}`;
        h.textContent = label;
        host.append(h);
      }
      const ul = document.createElement("ul");
      ul.className = "todo-rows";
      for (const item of items) ul.append(this.buildRow(item, hideDue));
      host.append(ul);
    };
    if (this.view === "today") {
      addGroup(tr("todos.overdue"), this.todos.filter((t) => t.due_bucket === "overdue"), true, false);
      addGroup(tr("todos.today"), this.todos.filter((t) => t.due_bucket === "today"), false, true);
    } else if (this.view === "upcoming") {
      addGroup(tr("todos.overdue"), this.todos.filter((t) => t.due_bucket === "overdue"), true, false);
      addGroup(tr("todos.today"), this.todos.filter((t) => t.due_bucket === "today"), false, true);
      addGroup(tr("todos.tomorrow"), this.todos.filter((t) => t.due_bucket === "tomorrow"), false, true);
      addGroup(tr("todos.next_week"), this.todos.filter((t) => t.due_bucket === "week"), false, false);
    } else {
      addGroup("", this.todos, false, false);
    }
  }

  buildRow(t, hideDue) {
    const li = document.createElement("li");
    li.className = `todo-row${t.done ? " is-done" : ""}`;
    li.dataset.todoId = t.id;
    li.setAttribute("aria-current", t.id === this.selectedId ? "true" : "false");
    li.addEventListener("click", () => {
      this.selectedId = this.selectedId === t.id ? null : t.id;
      this.setPhoneScreen(this.selectedId ? "detail" : "list");
      this.renderList();
      this.detail.render(this.todos.find((x) => x.id === this.selectedId) || null, this.lists);
      this.syncListChatDock();
    });
    const chk = document.createElement("button");
    chk.type = "button";
    chk.className = "todo-chk";
    chk.setAttribute("role", "checkbox");
    chk.setAttribute("aria-checked", String(Boolean(t.done)));
    chk.setAttribute("aria-label", tr(t.done ? "todos.reopen_task_aria" : "todos.complete_task_aria"));
    if (t.done) chk.append(makeCheckSvg());
    chk.addEventListener("click", (ev) => {
      ev.stopPropagation();
      this.toggleTodo(t);
    });
    const main = document.createElement("div");
    main.className = "todo-main";
    const top = document.createElement("div");
    top.className = "todo-top";
    const title = document.createElement("span");
    title.className = "todo-title";
    title.textContent = t.title;
    top.append(title);
    if (t.due_label && !hideDue) {
      const due = document.createElement("span");
      due.className = `todo-due${t.due_bucket === "overdue" ? " is-overdue" : ""}`;
      due.textContent = t.due_label;
      top.append(due);
    }
    main.append(top);
    const meta = [];
    if (t.source_label) meta.push(t.source_label);
    const dupList = t.source_label && t.list_name && t.source_label.toLowerCase().includes(t.list_name.toLowerCase());
    if (!this.view.startsWith("list:") && t.list_name && !dupList) meta.push(t.list_name);
    if (meta.length) {
      const sub = document.createElement("div");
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
      main.append(sub);
    }
    li.append(chk, main);
    return li;
  }

  updateQuickHint() {
    const raw = $("todo-quick-add-input").value.trim();
    const hint = $("todo-quick-add-hint");
    if (!raw) {
      hint.hidden = true;
      return;
    }
    const text = previewQuickAdd(raw, this.view, this.lists);
    hint.textContent = text;
    hint.hidden = !text;
  }

  async submitQuickAdd(ev) {
    ev.preventDefault();
    const inp = $("todo-quick-add-input");
    const raw = inp.value.trim();
    if (!raw) return;
    const body = { raw };
    const parsed = parseQuickAddTokens(raw);
    if (this.view === "today" && !parsed.hasDue) {
      body.due_bucket = "today";
    }
    if (this.view.startsWith("list:") && !parsed.tag) {
      body.list_name = this.view.slice(5);
    }
    try {
      const created = await todosApi.create(body);
      inp.value = "";
      $("todo-quick-add-hint").hidden = true;
      await this.refresh();
      this.showToast(
        created.list_name ? tr("todos.toast_added_list", { list: created.list_name }) : tr("todos.toast_added"),
        () => todosApi.remove(created.id),
      );
    } catch (err) {
      this.notice(err.message);
    }
  }

  async toggleTodo(t) {
    try {
      const updated = await todosApi.toggle(t.id);
      if (t.source_kind === "note") this.cb.onNoteChanged?.();
      await this.refresh();
      const msg = updated.done
        ? tr(t.source_kind === "note" ? "todos.toast_completed_synced" : "todos.toast_completed")
        : tr("todos.toast_reopened");
      this.showToast(msg, () => todosApi.toggle(t.id));
    } catch (err) {
      this.notice(err.message);
    }
  }

  async patchTodo(id, patch) {
    try {
      const updated = await todosApi.update(id, patch);
      if (updated.source_kind === "note") this.cb.onNoteChanged?.();
      await this.refresh();
    } catch (err) {
      this.notice(err.message);
    }
  }

  async deleteTodo(t) {
    try {
      await todosApi.remove(t.id);
      if (this.selectedId === t.id) {
        this.selectedId = null;
        this.setPhoneScreen("list");
      }
      await this.refresh();
      this.showToast(tr("todos.toast_removed"), () => todosApi.restore(t));
    } catch (err) {
      this.notice(err.message);
    }
  }

  async createList(ev) {
    ev.preventDefault();
    const name = $("todo-list-name-input").value.trim();
    $("todo-list-dialog").close();
    if (!name) return;
    try {
      const entry = await todosApi.createList(name);
      await this.setView("list:" + entry.name);
    } catch (err) {
      this.notice(err.message);
    }
  }

  renderListChat() {
    const host = $("todo-list-chat-thread");
    host.replaceChildren();
    host.hidden = this.listChats.length === 0;
    for (const m of this.listChats) {
      const q = document.createElement("div");
      q.className = "todo-chat-q";
      q.textContent = m.q;
      const a = document.createElement("div");
      a.className = "todo-chat-a";
      a.textContent = m.a;
      host.append(q, a);
    }
    if (this.listChats.length > 0) host.scrollTop = host.scrollHeight;
  }

  async askListAI(ev) {
    ev.preventDefault();
    const inp = $("todo-list-chat-input");
    const q = inp.value.trim();
    if (!q) return;
    inp.value = "";
    const history = todoChatHistory(this.listChats);
    const entry = { q, a: tr("common.thinking"), pending: true, error: false };
    this.listChats.push(entry);
    const entryIdx = this.listChats.length - 1;
    this.renderListChat();
    const host = $("todo-list-chat-thread");
    const ansEl = host.lastElementChild;
    this.listAskAbort?.abort();
    this.listAskCoalescer?.cancel();
    const ac = new AbortController();
    this.listAskAbort = ac;
    const coalescer = createStreamCoalescer(() => {
      const target = ansEl?.isConnected ? ansEl : host.querySelectorAll(".todo-chat-a")[entryIdx];
      if (target) {
        target.textContent = entry.a;
        host.scrollTop = host.scrollHeight;
      }
    });
    this.listAskCoalescer = coalescer;
    const isList = this.view.startsWith("list:");
    const body = { view: isList ? "list" : this.view, list: isList ? this.view.slice(5) : "", content: q, history };
    await streamTodoAsk((onEv) => todosApi.askList(body, ac.signal, onEv), ac.signal, entry, coalescer);
  }
}
