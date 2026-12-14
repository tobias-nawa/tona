// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Folder batch background jobs UI: 3-sample preview, persistent queue, and review report (#61).
import { batchJobsApi } from "./api.js";
import { onLocaleChange, t } from "./i18n.js";

const $ = (id) => document.getElementById(id);

const TASK_LABEL_KEYS = {
  extract_invoices: "scheduled.batch_task_invoices",
  ocr_scans: "scheduled.batch_task_ocr",
  transcribe_audio: "scheduled.batch_task_audio",
  tag_summarize: "scheduled.batch_task_summarize",
};

const SCHEDULE_LABEL_KEYS = {
  when_idle: "scheduled.batch_sched_idle",
  now: "scheduled.batch_sched_now",
  overnight: "scheduled.batch_sched_overnight",
};

const REASON_LABEL_KEYS = {
  sum_mismatch: "scheduled.batch_reason_sum_mismatch",
  missing_total: "scheduled.batch_reason_missing_total",
  ocr_model_unloaded: "scheduled.batch_reason_ocr_unloaded",
  partial_ocr: "scheduled.batch_reason_partial_ocr",
  empty_text: "scheduled.batch_reason_empty_text",
  audio_unavailable: "scheduled.batch_reason_audio_unavail",
  empty_transcript: "scheduled.batch_reason_empty_transcript",
  engine_offline: "scheduled.batch_reason_engine_offline",
  empty_response: "scheduled.batch_reason_empty_response",
  read_error: "scheduled.batch_reason_read_error",
};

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

function stateBadge(job) {
  switch (job.state) {
    case "running":
      return { text: t("scheduled.batch_state_running"), cls: "running" };
    case "paused_busy":
      return { text: job.pause_reason || t("scheduled.batch_state_paused_busy"), cls: "paused" };
    case "waiting_window":
      return { text: job.pause_reason || t("scheduled.batch_state_waiting_window"), cls: "paused" };
    case "paused":
      return { text: t("scheduled.batch_state_paused"), cls: "paused" };
    case "done":
      return { text: t("common.done"), cls: "done" };
    case "cancelled":
      return { text: t("scheduled.batch_state_canceled"), cls: "" };
    case "failed":
      return { text: t("scheduled.batch_state_failed"), cls: "failed" };
    default:
      return { text: t("scheduled.batch_state_queued"), cls: "running" };
  }
}

function itemBadge(status) {
  switch (status) {
    case "done":
      return { text: t("common.done"), cls: "done" };
    case "needs_review":
      return { text: t("scheduled.batch_item_review"), cls: "review" };
    case "failed":
      return { text: t("scheduled.batch_state_failed"), cls: "failed" };
    case "running":
      return { text: t("scheduled.batch_item_working"), cls: "running" };
    case "skipped":
      return { text: t("scheduled.batch_item_skipped"), cls: "" };
    default:
      return { text: t("scheduled.batch_state_queued"), cls: "" };
  }
}

function formatSeconds(sec) {
  if (!sec || sec < 1) {
    return "< 1 s";
  }
  if (sec < 60) {
    return `~${Math.round(sec)} s`;
  }
  const mins = Math.floor(sec / 60);
  const rem = Math.round(sec % 60);
  return rem ? `~${mins} min ${rem} s` : `~${mins} min`;
}

export class BatchJobs {
  constructor({ onStarted } = {}) {
    this.onStarted = onStarted;
    this.mode = "reminders";
    this.paneVisible = false;
    this.jobs = [];
    this.selectedID = "";
    this.reportFilter = "all";
    this.refreshSeq = 0;
    this.reportSeq = 0;
    this.pollTimer = null;
    this.wire();
    onLocaleChange(() => this.paneVisible && this.renderJobs());
  }

  wire() {
    $("sched-mode-reminders").addEventListener("click", () => this.setMode("reminders"));
    $("sched-mode-batch").addEventListener("click", () => this.setMode("batch"));
    $("bj-preview-btn").addEventListener("click", () => this.runPreview());
    $("bj-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      this.startJob();
    });
    $("bj-preview-close").addEventListener("click", () => {
      $("bj-preview").hidden = true;
    });
    $("bj-report-close").addEventListener("click", () => {
      this.reportSeq += 1;
      this.selectedID = "";
      $("bj-report").hidden = true;
    });
    for (const btn of $("bj-report-filters").querySelectorAll(".bj-chip")) {
      btn.addEventListener("click", () => {
        this.reportFilter = btn.dataset.status || "all";
        this.syncFilterChips();
        if (this.selectedID) {
          this.loadReport(this.selectedID);
        }
      });
    }
  }

  setMode(mode) {
    this.mode = mode === "batch" ? "batch" : "reminders";
    const isBatch = this.mode === "batch";
    $("sched-mode-reminders").setAttribute("aria-selected", String(!isBatch));
    $("sched-mode-batch").setAttribute("aria-selected", String(isBatch));
    $("sched-drawer-reminder").hidden = isBatch;
    $("sched-drawer-batch").hidden = !isBatch;
    this.drawerError("");
  }

  setPaneVisible(visible) {
    this.paneVisible = Boolean(visible);
    if (this.paneVisible) {
      this.refresh();
      this.startPolling();
    } else {
      this.stopPolling();
    }
  }

  startPolling() {
    if (this.pollTimer) {
      return;
    }
    this.pollTimer = setInterval(() => {
      if (!this.paneVisible || $("app").dataset.section !== "scheduled") {
        this.stopPolling();
        return;
      }
      this.refresh();
    }, 2000);
  }

  stopPolling() {
    if (this.pollTimer) {
      clearInterval(this.pollTimer);
      this.pollTimer = null;
    }
  }

  notice(msg) {
    const box = $("bj-notice");
    box.textContent = msg || "";
    box.hidden = !msg;
  }

  drawerError(msg) {
    const box = $("sched-drawer-error");
    if (!box) {
      return;
    }
    box.textContent = msg || "";
    box.hidden = !msg;
  }

  formPayload() {
    return {
      folder: $("bj-folder").value.trim(),
      title: $("bj-title").value.trim(),
      task: $("bj-task").value,
      schedule_mode: $("bj-schedule").value,
    };
  }

  async runPreview() {
    const { folder, task } = this.formPayload();
    if (!folder) {
      this.drawerError(t("scheduled.batch_enter_folder"));
      return;
    }
    this.drawerError("");
    $("bj-preview-btn").disabled = true;
    try {
      const res = await batchJobsApi.preview({ folder, task });
      this.renderPreview(res);
    } catch (err) {
      this.drawerError(err.message);
    } finally {
      $("bj-preview-btn").disabled = false;
    }
  }

  renderPreview(res) {
    const key = res.needs_review_count ? "scheduled.batch_preview_review" : "scheduled.batch_preview_clean";
    $("bj-preview-summary").textContent = t(key, {
      sampled: res.sampled_count,
      total: res.total_matched,
      duration: formatSeconds(res.estimated_seconds),
      review: res.needs_review_count || 0,
    });
    const list = $("bj-preview-list");
    list.replaceChildren();
    for (const s of res.samples || []) {
      list.append(this.buildItemRow(s));
    }
    $("bj-preview").hidden = false;
  }

  async startJob() {
    const payload = this.formPayload();
    if (!payload.folder) {
      this.drawerError(t("scheduled.batch_enter_folder"));
      return;
    }
    this.drawerError("");
    $("bj-start-btn").disabled = true;
    try {
      const res = await batchJobsApi.create(payload);
      $("bj-title").value = "";
      if (res && res.job) {
        this.selectedID = res.job.id;
      }
      this.onStarted?.();
      await this.refresh();
    } catch (err) {
      this.drawerError(err.message);
    } finally {
      $("bj-start-btn").disabled = false;
    }
  }

  async refresh() {
    const seq = ++this.refreshSeq;
    try {
      const data = await batchJobsApi.list();
      if (seq !== this.refreshSeq) {
        return;
      }
      this.jobs = data.jobs || [];
      this.renderJobs();
      if (this.selectedID) {
        const stillExists = this.jobs.some((j) => j.id === this.selectedID);
        if (stillExists) {
          await this.loadReport(this.selectedID);
          if (seq !== this.refreshSeq) {
            return;
          }
        } else {
          this.reportSeq += 1;
          this.selectedID = "";
          $("bj-report").hidden = true;
        }
      }
    } catch (err) {
      if (seq !== this.refreshSeq) {
        return;
      }
      this.notice(err.message);
    }
  }

  renderJobs() {
    const list = $("bj-list");
    list.replaceChildren();
    $("bj-empty").hidden = this.jobs.length > 0;
    for (const job of this.jobs) {
      list.append(this.buildJobCard(job));
    }
  }

  buildJobCard(job) {
    const li = el("li", "bj-job");
    const top = el("div", "bj-job-top");
    const titleWrap = el("div", "bj-job-title-wrap");
    titleWrap.append(el("span", "bj-job-title", job.title));
    titleWrap.append(el("span", "bj-job-path", job.folder_path));

    const badges = el("div", "bj-badges");
    badges.append(el("span", "bj-badge", TASK_LABEL_KEYS[job.task] ? t(TASK_LABEL_KEYS[job.task]) : job.task));
    badges.append(el("span", "bj-badge", SCHEDULE_LABEL_KEYS[job.schedule_mode] ? t(SCHEDULE_LABEL_KEYS[job.schedule_mode]) : job.schedule_mode));
    const st = stateBadge(job);
    badges.append(el("span", `bj-badge ${st.cls}`.trim(), st.text));
    top.append(titleWrap, badges);

    const processed = job.done_files + job.review_files + job.failed_files + job.skipped_files;
    const pct = job.total_files > 0 ? Math.round((processed * 100) / job.total_files) : 0;
    const progWrap = el("div", "bj-progress-wrap");
    const prog = el("progress", "bj-progress");
    prog.max = 100;
    prog.value = pct;
    progWrap.append(prog, el("span", "bj-meta", `${processed} / ${job.total_files}`));

    const counts = el("div", "bj-counts");
    counts.append(el("span", "", t("scheduled.batch_count_done", { count: job.done_files })));
    if (job.review_files > 0) {
      counts.append(el("span", "", t("scheduled.batch_count_review", { count: job.review_files })));
    }
    if (job.failed_files > 0) {
      counts.append(el("span", "", t("scheduled.batch_count_failed", { count: job.failed_files })));
    }
    if (job.skipped_files > 0) {
      counts.append(el("span", "", t("scheduled.batch_count_skipped", { count: job.skipped_files })));
    }

    const acts = this.buildJobActions(job);
    li.append(top, progWrap, counts, acts);
    return li;
  }

  buildJobActions(job) {
    const acts = el("div", "bj-job-acts");
    const inspectBtn = el("button", "ghost sm", t("scheduled.batch_inspect_report"));
    inspectBtn.type = "button";
    inspectBtn.addEventListener("click", () => {
      this.selectedID = job.id;
      this.reportFilter = job.review_files > 0 ? "needs_review" : "all";
      this.syncFilterChips();
      this.loadReport(job.id);
    });
    acts.append(inspectBtn);

    const active = ["queued", "running", "paused_busy", "waiting_window"].includes(job.state);
    if (active) {
      acts.append(this.actionBtn(t("scheduled.pause"), "ghost sm", () => batchJobsApi.pause(job.id)));
      acts.append(this.actionBtn(t("common.cancel"), "ghost sm", () => batchJobsApi.cancel(job.id)));
    } else if (job.state === "paused") {
      acts.append(this.actionBtn(t("scheduled.resume"), "send sm", () => batchJobsApi.resume(job.id)));
      acts.append(this.actionBtn(t("common.cancel"), "ghost sm", () => batchJobsApi.cancel(job.id)));
    }
    if (job.failed_files > 0 || job.review_files > 0) {
      acts.append(this.actionBtn(t("scheduled.batch_retry_flagged"), "ghost sm", () => batchJobsApi.retry(job.id)));
    }
    if (job.state === "done" || job.state === "cancelled" || job.state === "failed") {
      acts.append(this.actionBtn(t("scheduled.batch_remove"), "plain", () => batchJobsApi.remove(job.id)));
    }
    return acts;
  }

  actionBtn(label, cls, fn) {
    const btn = el("button", cls, label);
    btn.type = "button";
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      this.notice("");
      try {
        await fn();
        await this.refresh();
      } catch (err) {
        this.notice(err.message);
      } finally {
        btn.disabled = false;
      }
    });
    return btn;
  }

  syncFilterChips() {
    for (const btn of $("bj-report-filters").querySelectorAll(".bj-chip")) {
      const on = (btn.dataset.status || "all") === this.reportFilter;
      btn.classList.toggle("on", on);
      btn.setAttribute("aria-pressed", String(on));
    }
  }

  async loadReport(id) {
    const seq = ++this.reportSeq;
    const filter = this.reportFilter;
    try {
      const data = await batchJobsApi.get(id, filter);
      if (seq !== this.reportSeq || this.selectedID !== id || this.reportFilter !== filter) {
        return;
      }
      const job = data.job;
      $("bj-report-title").textContent = job.title;
      $("bj-report-meta").textContent = t("scheduled.batch_report_meta", {
        done: job.done_files,
        review: job.review_files,
        failed: job.failed_files,
      });
      const list = $("bj-report-list");
      list.replaceChildren();
      const items = data.items || [];
      if (items.length === 0) {
        list.append(el("li", "bj-meta", t("scheduled.batch_report_empty")));
      } else {
        for (const it of items) {
          list.append(this.buildItemRow(it));
        }
      }
      $("bj-report").hidden = false;
    } catch (err) {
      if (seq !== this.reportSeq || this.selectedID !== id || this.reportFilter !== filter) {
        return;
      }
      this.notice(err.message);
    }
  }

  buildItemRow(item) {
    const li = el("li", "bj-item");
    const top = el("div", "bj-item-top");
    top.append(el("span", "bj-item-name", item.rel_path));
    const badge = itemBadge(item.status);
    top.append(el("span", `bj-badge ${badge.cls}`.trim(), badge.text));
    li.append(top);
    if (item.uncertainty_reason) {
      const reason = REASON_LABEL_KEYS[item.uncertainty_reason]
        ? t(REASON_LABEL_KEYS[item.uncertainty_reason])
        : item.uncertainty_reason;
      li.append(el("p", "bj-item-reason", t("scheduled.batch_check_reason", { reason })));
    }
    if (item.output_summary) {
      li.append(el("p", "bj-item-summary", item.output_summary));
    }
    return li;
  }
}
