// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inline full-pane "Plan my day" workspace: AI focus proposal, refinement loop, and atomic apply with undo.
import { todosApi } from "./api.js";
import { onLocaleChange, t as tr } from "./i18n.js";

const $ = (id) => document.getElementById(id);

export class TodoPlanner {
  constructor(cb) {
    this.cb = cb;
    this.proposal = { focus_ids: [], defer_ids: [], note: "" };
    this.turns = [];
    this.history = [];
    this.allByID = new Map();
    this.busy = false;
    this.wire();
    onLocaleChange(() => {
      if (!$("todo-plan-workspace")?.hidden && !this.busy) this.render();
    });
  }

  wire() {
    $("todo-plan-cancel").addEventListener("click", () => this.cb.onCancel());
    $("todo-plan-apply").addEventListener("click", () => this.apply());
    $("todo-plan-form").addEventListener("submit", (ev) => this.refine(ev));
  }

  async open() {
    this.turns = [];
    this.history = [];
    $("todo-plan-note").textContent = tr("todos.plan_building");
    $("todo-plan-focus").replaceChildren();
    $("todo-plan-defer").replaceChildren();
    $("todo-plan-defer-wrap").hidden = true;
    $("todo-plan-hist").hidden = true;
    await this.loadTasks();
    await this.fetchProposal("");
  }

  async loadTasks() {
    const resp = await todosApi.list("all");
    this.allByID.clear();
    for (const t of resp.todos || []) {
      this.allByID.set(t.id, t);
    }
  }

  async fetchProposal(instruction) {
    this.busy = true;
    $("todo-plan-apply").disabled = true;
    try {
      const prop = await todosApi.proposePlan({ instruction, history: this.history });
      this.proposal = {
        focus_ids: prop.focus_ids || [],
        defer_ids: prop.defer_ids || [],
        note: prop.note || "",
      };
      if (instruction) {
        this.history.push({ role: "user", content: instruction });
      }
      if (this.proposal.note) {
        this.history.push({ role: "assistant", content: this.proposal.note });
      }
      this.render();
    } catch (err) {
      $("todo-plan-note").textContent = err.message || tr("todos.plan_error_build");
    } finally {
      this.busy = false;
      $("todo-plan-apply").disabled = false;
    }
  }

  async refine(ev) {
    ev.preventDefault();
    if (this.busy) return;
    const inp = $("todo-plan-input");
    const txt = inp.value.trim();
    if (!txt) return;
    inp.value = "";
    this.turns.push(txt);
    this.renderHistory();
    await this.fetchProposal(txt);
  }

  async apply() {
    if (this.busy) return;
    this.busy = true;
    $("todo-plan-apply").disabled = true;
    try {
      const res = await todosApi.applyPlan({
        focus_ids: this.proposal.focus_ids,
        defer_ids: this.proposal.defer_ids,
      });
      await this.cb.onApplied(res);
    } catch (err) {
      $("todo-plan-note").textContent = err.message || tr("todos.plan_error_apply");
    } finally {
      this.busy = false;
      $("todo-plan-apply").disabled = false;
    }
  }

  render() {
    $("todo-plan-note").textContent = this.proposal.note;
    const focus = this.proposal.focus_ids.map((id) => this.allByID.get(id)).filter(Boolean);
    const defer = this.proposal.defer_ids.map((id) => this.allByID.get(id)).filter(Boolean);
    $("todo-plan-cap").textContent = tr("todos.plan_focus_cap", { count: focus.length });
    this.fillList($("todo-plan-focus"), focus, tr("todos.today"), false);
    $("todo-plan-defer-wrap").hidden = defer.length === 0;
    this.fillList($("todo-plan-defer"), defer, tr("todos.tomorrow"), true);
    this.renderHistory();
  }

  renderHistory() {
    const host = $("todo-plan-hist");
    host.replaceChildren();
    host.hidden = this.turns.length === 0;
    for (const msg of this.turns) {
      const q = document.createElement("div");
      q.className = "todo-chat-q";
      q.textContent = msg;
      host.append(q);
    }
  }

  fillList(host, items, tagText, isDefer) {
    host.replaceChildren();
    for (const t of items) {
      const row = document.createElement("div");
      row.className = "todo-plan-item";
      const left = document.createElement("div");
      const title = document.createElement("div");
      title.className = "todo-plan-item-title";
      title.textContent = t.title;
      const why = document.createElement("div");
      why.className = "todo-plan-item-why";
      const dupList = t.source_label && t.list_name && t.source_label.toLowerCase().includes(t.list_name.toLowerCase());
      why.textContent = [t.source_label, dupList ? "" : t.list_name].filter(Boolean).join(" \u00b7 ");
      left.append(title, why);
      const tag = document.createElement("span");
      tag.className = `todo-plan-item-tag${isDefer ? " is-defer" : ""}`;
      tag.textContent = tagText;
      row.append(left, tag);
      host.append(row);
    }
  }
}
