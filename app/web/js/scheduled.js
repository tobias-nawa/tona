// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Scheduled view, quick-add plain-words preview, edit dialog and in-app due/catch-up banners (#290).
import { scheduledApi } from "./api.js";
import { onLocaleChange, t } from "./i18n.js";
import { openRunHistoryDialog } from "./scheduled-approval.js";
import { ScheduledNotifyBar, wireScheduledDrawer } from "./scheduled-notify.js";

const $ = (id) => document.getElementById(id);

const KIND_KEYS = { reminder: "scheduled.reminder", agent: "scheduled.kind_agent", document: "scheduled.kind_document" };

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function formatDuration(ms) {
  if (!ms || ms <= 0) return "";
  const sec = Math.round(ms / 1000);
  return sec < 60 ? `${sec} s` : `${Math.floor(sec / 60)} min ${sec % 60} s`;
}

export class Scheduled {
  constructor({ onOpenView, onOpenNote, onBack, onShowBatch, onDrawerOpen }) {
    this.onOpenView = onOpenView;
    this.onOpenNote = onOpenNote;
    this.onBack = onBack;
    this.onShowBatch = onShowBatch;
    this.onDrawerOpen = onDrawerOpen;
    this.items = [];
    this.due = [];
    this.catchUp = null;
    this.activeCount = 0;
    this.filter = "all";
    this.highlightID = "";
    this.addValid = false;
    this.editID = "";
    this.addTimer = null;
    this.editTimer = null;
    this.parseSeq = new WeakMap();
    this.refreshSeq = 0;
    this.lastSig = "";
    this.listDirty = true;
    this.notifyBar = new ScheduledNotifyBar({
      onOpenView: (id) => this.openView(id, { showReminders: true }),
      onNotice: (msg) => this.notice(msg),
    });
    this.drawer = wireScheduledDrawer({
      onOpen: () => {
        this.notifyBar.closePopover();
        this.drawerError("");
        this.onDrawerOpen?.(this.filter === "batch" ? "batch" : "reminders");
      },
    });
    this.wire();
    onLocaleChange(() => {
      this.renderBanners();
      if ($("app")?.dataset.section === "scheduled" && this.filter !== "batch") this.renderList();
      else this.listDirty = true;
    });
  }

  wire() {
    this.wireBanners();
    this.wireFilters();
    this.wireQuickAdd();
    this.wireEditDialog();
    $("sched-back").addEventListener("click", () => this.onBack());
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible") this.refresh();
    });
  }

  wireBanners() {
    $("catchup-open").addEventListener("click", () => this.openView("", { showReminders: true }));
    $("catchup-dismiss").addEventListener("click", async () => {
      await scheduledApi.dismissCatchUp().catch(() => null);
      this.catchUp = null;
      this.renderBanners();
    });
    $("due-done").addEventListener("click", () => this.actFirstDue("done"));
    $("due-later").addEventListener("click", () => this.actFirstDue("later"));
    $("due-open").addEventListener("click", () => {
      const first = this.due[0];
      this.openView(first ? first.id : "", { showReminders: true });
    });
  }

  wireFilters() {
    for (const btn of document.querySelectorAll("#sched-filters .sched-tab")) {
      btn.addEventListener("click", () => this.setFilter(btn.dataset.filter));
    }
  }

  setFilter(name) {
    this.filter = name || "all";
    for (const b of document.querySelectorAll("#sched-filters .sched-tab")) {
      b.setAttribute("aria-selected", String(b.dataset.filter === this.filter));
    }
    const isBatch = this.filter === "batch";
    $("sched-reminders-pane").hidden = isBatch;
    $("batch-jobs-pane").hidden = !isBatch;
    this.onShowBatch?.(isBatch);
    if (!isBatch) this.renderList();
  }

  closeDrawer() { this.drawer.close(); }

  wireQuickAdd() {
    const title = $("sched-add-title");
    const when = $("sched-add-when");
    const updateBtn = () => {
      $("sched-add-submit").disabled = !this.addValid || !title.value.trim();
    };
    title.addEventListener("input", updateBtn);
    when.addEventListener("input", () => {
      clearTimeout(this.addTimer);
      const preview = $("sched-add-preview");
      this.nextParseSeq(preview);
      const val = when.value.trim();
      if (!val) {
        this.addValid = false;
        this.showPreview(preview, "", false);
        updateBtn();
        return;
      }
      this.addTimer = setTimeout(() => this.parseInto(val, preview, (ok) => {
        this.addValid = ok;
        updateBtn();
      }), 180);
    });
    $("sched-add-form").addEventListener("submit", (ev) => this.submitQuickAdd(ev));
  }

  wireEditDialog() {
    const when = $("sched-edit-when");
    when.addEventListener("input", () => {
      clearTimeout(this.editTimer);
      const preview = $("sched-edit-preview");
      this.nextParseSeq(preview);
      const val = when.value.trim();
      if (!val) {
        this.showPreview(preview, "", false);
        return;
      }
      this.editTimer = setTimeout(() => this.parseInto(val, preview, () => {}), 180);
    });
    $("sched-edit-cancel").addEventListener("click", () => $("sched-edit-dialog").close());
    $("sched-edit-delete").addEventListener("click", () => this.deleteEditing());
    $("sched-edit-form").addEventListener("submit", (ev) => this.submitEdit(ev));
  }

  start() {
    this.refresh();
    setInterval(() => {
      if (document.visibilityState === "visible") this.refresh();
    }, 15000);
  }

  async refresh() {
    const seq = ++this.refreshSeq;
    try {
      await this.notifyBar.refresh();
      if (seq !== this.refreshSeq) return;
      const data = await scheduledApi.list();
      if (seq !== this.refreshSeq) return;
      const sig = JSON.stringify(data);
      if (sig === this.lastSig) return;
      this.lastSig = sig;
      this.items = data.items || [];
      this.due = data.due || [];
      this.activeCount = data.active_count || 0;
      this.catchUp = data.catch_up || null;
      this.dailyRunsUsed = data.daily_runs_used || 0;
      this.dailyRunsLimit = data.daily_runs_limit || 20;
      this.renderCounts();
      this.renderBanners();
      this.notifyBar.notifyDueFallback(this.due);
      if ($("app")?.dataset.section === "scheduled") this.renderList();
      else this.listDirty = true;
    } catch {
      // Ignore transient refresh errors when signed out or restarting.
    }
  }

  openView(highlightID, { showReminders = false } = {}) {
    this.highlightID = highlightID || "";
    const missing = this.highlightID && !this.filteredItems().some((x) => x.id === this.highlightID);
    const reset = (this.filter === "batch" && (showReminders || this.highlightID)) || missing;
    if (reset) this.setFilter("all");
    this.onOpenView();
    if (!reset && (this.listDirty || this.highlightID)) this.renderList();
    this.refresh();
  }

  notice(msg) {
    const n = $("sched-notice");
    n.textContent = msg;
    n.hidden = !msg;
  }

  drawerError(msg) {
    const n = $("sched-drawer-error");
    if (!n) return;
    n.textContent = msg;
    n.hidden = !msg;
  }

  nextParseSeq(target) {
    const next = (this.parseSeq.get(target) || 0) + 1;
    this.parseSeq.set(target, next);
    return next;
  }

  async parseInto(text, target, onState) {
    const seq = this.nextParseSeq(target);
    try {
      const res = await scheduledApi.parse(text);
      if (this.parseSeq.get(target) !== seq) return;
      if (res.ok) {
        const rule = res.rrule ? ` · RRULE:${res.rrule}` : "";
        this.showPreview(target, `${t("scheduled.preview_next", { summary: res.summary, next: res.next_label })}${rule}`, true);
        onState(true);
      } else {
        this.showPreview(target, res.hint || t("scheduled.parse_error"), false);
        onState(false);
      }
    } catch {
      if (this.parseSeq.get(target) !== seq) return;
      onState(false);
    }
  }

  showPreview(node, text, ok) {
    node.textContent = text;
    node.hidden = !text;
    node.classList.toggle("ok", ok);
  }

  async submitQuickAdd(ev) {
    ev.preventDefault();
    this.notice("");
    this.drawerError("");
    try {
      await scheduledApi.create({
        title: $("sched-add-title").value.trim(),
        when: $("sched-add-when").value.trim(),
        missed_policy: $("sched-add-policy").value,
      });
      clearTimeout(this.addTimer);
      this.nextParseSeq($("sched-add-preview"));
      $("sched-add-title").value = "";
      $("sched-add-when").value = "";
      this.addValid = false;
      $("sched-add-submit").disabled = true;
      this.showPreview($("sched-add-preview"), "", false);
      this.closeDrawer();
      if (this.filter === "batch") this.setFilter("all");
      await this.refresh();
    } catch (err) {
      this.drawerError(err?.message || t("scheduled.err_create"));
    }
  }

  async actFirstDue(action) {
    const first = this.due[0];
    if (!first) return;
    try {
      if (action === "done") await scheduledApi.done(first.id);
      else await scheduledApi.later(first.id, 60);
      await this.refresh();
    } catch (err) {
      this.notice(err.message);
    }
  }

  renderCounts() {
    const count = this.due.length > 0 ? this.due.length : this.activeCount;
    const text = count > 0 ? String(count) : "";
    const hasDue = this.due.length > 0;
    const desk = $("scheduled-count");
    desk.textContent = text;
    desk.hidden = !text;
    desk.classList.toggle("has-due", hasDue);
    for (const badge of document.querySelectorAll(".sched-count-phone")) {
      badge.textContent = text;
      badge.hidden = !text;
      badge.classList.toggle("has-due", hasDue);
    }
  }

  renderBanners() {
    const showCatchUp = Boolean(this.catchUp && !this.catchUp.dismissed);
    const showDue = this.due.length > 0;
    $("catchup-banner").hidden = !showCatchUp;
    if (showCatchUp) {
      $("catchup-text").textContent = this.catchUp.text;
    }
    $("due-banner").hidden = !showDue;
    if (showDue) {
      const first = this.due[0];
      $("due-title").textContent = first.title;
      const more = this.due.length > 1 ? t("scheduled.more_due_banner", { count: this.due.length - 1 }) : "";
      $("due-meta").textContent = `${first.when_label}, ${first.when_sub}${more}`;
    }
    $("reminder-banners").hidden = !showCatchUp && !showDue;
  }

  renderList() {
    this.listDirty = false;
    const list = $("sched-list");
    list.replaceChildren();
    const visible = this.filteredItems();
    this.renderSummary();
    $("sched-empty").hidden = visible.length > 0;
    for (const item of visible) {
      list.append(this.buildRow(item));
    }
  }

  renderSummary() {
    const active = this.items.filter((x) => !x.paused);
    const byYou = active.filter((x) => x.creator === "you").length;
    const byAgent = active.filter((x) => x.creator === "agent").length;
    const byDoc = active.filter((x) => x.creator === "document").length;
    const parts = [];
    if (byYou > 0) parts.push(t("scheduled.summary_by_you", { count: byYou }));
    if (byAgent > 0) parts.push(t("scheduled.summary_by_agent", { count: byAgent }));
    if (byDoc > 0) parts.push(t("scheduled.summary_from_docs", { count: byDoc }));
    if (this.dailyRunsUsed > 0) parts.push(t("scheduled.summary_runs_today", { used: this.dailyRunsUsed, limit: this.dailyRunsLimit }));
    $("sched-summary").textContent = parts.length > 0 ? parts.join(" · ") : t("scheduled.no_active");
  }

  filteredItems() {
    if (this.filter === "paused") {
      return this.items.filter((x) => x.paused);
    }
    const active = this.items.filter((x) => !x.paused);
    if (this.filter === "all") {
      return active;
    }
    return active.filter((x) => x.kind === this.filter);
  }

  buildRow(item) {
    const li = el("li", "sched-job");
    li.classList.toggle("paused", item.paused);
    li.classList.toggle("highlight", item.id === this.highlightID);
    li.append(this.buildWhen(item), this.buildWhat(item), this.buildActions(item));
    return li;
  }

  buildWhen(item) {
    const col = el("div", item.due_now ? "sched-when due" : "sched-when");
    col.append(document.createTextNode(item.due_now ? t("scheduled.due_now") : item.when_label));
    col.append(el("small", "", item.when_sub));
    return col;
  }

  buildWhat(item) {
    const col = el("div", "sched-what");
    col.append(el("b", "", item.title));
    const kindWord = t(KIND_KEYS[item.kind] || "scheduled.reminder");
    const sub = item.details ? `${kindWord} · ${item.details}` : kindWord;
    col.append(el("span", "sched-sub", sub));
    if (item.last_run_at) {
      col.append(this.buildLastRun(item));
    } else if (item.kind === "agent") {
      const pol = t(item.missed_policy === "skip" ? "scheduled.missed_skip" : "scheduled.missed_catch_up");
      col.append(el("div", "sched-last", pol));
    }
    return col;
  }

  buildLastRun(item) {
    const row = el("div", "sched-last");
    const dur = formatDuration(item.last_run_duration_ms);
    const body = item.last_run_summary || (dur ? t("scheduled.ran_in", { duration: dur }) : item.last_run_status);
    row.append(document.createTextNode(t("scheduled.last_run", { when: item.last_run_label, body })));
    if (item.last_run_result_ref) {
      row.append(document.createTextNode(" · "));
      const link = el("button", "textlink", t("scheduled.result_link"));
      link.type = "button";
      link.addEventListener("click", () => this.onOpenNote(item.last_run_result_ref));
      row.append(link);
    }
    return row;
  }

  buildActions(item) {
    const acts = el("div", "sched-acts");
    const who = el("span", item.creator === "agent" ? "sched-who agent" : "sched-who", item.creator_label);
    acts.append(who);
    if (item.kind === "agent") {
      const runBtn = el("button", "ghost sm", t("scheduled.run_now"));
      runBtn.type = "button";
      runBtn.addEventListener("click", () => this.runJobNow(item, runBtn));
      const histBtn = el("button", "ghost sm", t("scheduled.history"));
      histBtn.type = "button";
      histBtn.addEventListener("click", () => this.openHistory(item));
      acts.append(runBtn, histBtn);
    }
    const pauseBtn = el("button", "ghost sm", t(item.paused ? "scheduled.resume" : "scheduled.pause"));
    pauseBtn.type = "button";
    pauseBtn.addEventListener("click", () => this.togglePause(item));
    const editBtn = el("button", "ghost sm", t("common.edit"));
    editBtn.type = "button";
    editBtn.addEventListener("click", () => this.openEdit(item));
    const doneBtn = el("button", "ghost sm", t("common.done"));
    doneBtn.type = "button";
    doneBtn.addEventListener("click", () => this.markDone(item));
    acts.append(pauseBtn, editBtn, doneBtn);
    return acts;
  }

  async runJobNow(item, btn) {
    this.notice("");
    btn.disabled = true;
    try {
      await scheduledApi.runNow(item.id);
      await this.refresh();
    } catch (err) {
      this.notice(err.message);
    } finally {
      btn.disabled = false;
    }
  }

  openHistory(item) {
    openRunHistoryDialog(item, {
      onChanged: () => this.refresh(),
      onOpenNote: (ref) => this.onOpenNote(ref),
    });
  }

  async togglePause(item) {
    this.notice("");
    try {
      await scheduledApi.pause(item.id, !item.paused);
      await this.refresh();
    } catch (err) {
      this.notice(err.message);
    }
  }

  async markDone(item) {
    this.notice("");
    try {
      await scheduledApi.done(item.id);
      await this.refresh();
    } catch (err) {
      this.notice(err.message);
    }
  }

  openEdit(item) {
    clearTimeout(this.editTimer);
    this.nextParseSeq($("sched-edit-preview"));
    this.editID = item.id;
    $("sched-edit-name").value = item.title;
    $("sched-edit-details").value = item.details || "";
    $("sched-edit-when").value = "";
    $("sched-edit-policy").value = item.missed_policy || "catch_up";
    this.showPreview($("sched-edit-preview"), "", false);
    $("sched-edit-dialog").showModal();
  }

  async submitEdit(ev) {
    ev.preventDefault();
    const body = {
      title: $("sched-edit-name").value.trim(),
      details: $("sched-edit-details").value.trim(),
      missed_policy: $("sched-edit-policy").value,
    };
    const when = $("sched-edit-when").value.trim();
    if (when) {
      body.when = when;
    }
    $("sched-edit-dialog").close();
    try {
      await scheduledApi.update(this.editID, body);
      await this.refresh();
    } catch (err) {
      this.notice(err.message);
    }
  }

  async deleteEditing() {
    $("sched-edit-dialog").close();
    try {
      await scheduledApi.remove(this.editID);
      await this.refresh();
    } catch (err) {
      this.notice(err.message);
    }
  }
}
