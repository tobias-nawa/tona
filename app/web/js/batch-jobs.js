// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Folder batch background jobs UI: 3-sample preview, persistent queue, and review report (#61).
import { batchJobsApi } from "./api.js";

const $ = (id) => document.getElementById(id);

const TASK_LABELS = {
  extract_invoices: "Extract invoices",
  ocr_scans: "OCR scans",
  transcribe_audio: "Transcribe audio",
  tag_summarize: "Tag & summarize",
};

const SCHEDULE_LABELS = {
  when_idle: "When idle",
  now: "Run now",
  overnight: "Overnight (22:00-07:00)",
};

const REASON_LABELS = {
  sum_mismatch: "Line items do not match total",
  missing_total: "Total amount not found",
  ocr_model_unloaded: "Scanned page (OCR model not loaded)",
  partial_ocr: "Some pages could not be OCRed",
  empty_text: "No extractable text found",
  audio_unavailable: "Speech transcription unavailable",
  empty_transcript: "Empty transcript returned",
  engine_offline: "Engine offline (local fallback used)",
  empty_response: "Model returned empty summary",
  read_error: "File could not be read",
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
      return { text: "Running", cls: "running" };
    case "paused_busy":
      return { text: job.pause_reason || "Paused while you work", cls: "paused" };
    case "waiting_window":
      return { text: job.pause_reason || "Waiting for overnight window", cls: "paused" };
    case "paused":
      return { text: "Paused", cls: "paused" };
    case "done":
      return { text: "Done", cls: "done" };
    case "cancelled":
      return { text: "Cancelled", cls: "" };
    case "failed":
      return { text: "Failed", cls: "failed" };
    default:
      return { text: "Queued", cls: "running" };
  }
}

function itemBadge(status) {
  switch (status) {
    case "done":
      return { text: "Done", cls: "done" };
    case "needs_review":
      return { text: "Needs a look", cls: "review" };
    case "failed":
      return { text: "Failed", cls: "failed" };
    case "running":
      return { text: "Working", cls: "running" };
    case "skipped":
      return { text: "Skipped", cls: "" };
    default:
      return { text: "Queued", cls: "" };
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
    this.pollTimer = null;
    this.wire();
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
      this.notice("Enter a local folder path first.");
      return;
    }
    this.notice("");
    $("bj-preview-btn").disabled = true;
    try {
      const res = await batchJobsApi.preview({ folder, task });
      this.renderPreview(res);
    } catch (err) {
      this.notice(err.message);
    } finally {
      $("bj-preview-btn").disabled = false;
    }
  }

  renderPreview(res) {
    const reviewNote = res.needs_review_count
      ? `, ${res.needs_review_count} need a look`
      : ", all samples clean";
    $("bj-preview-summary").textContent =
      `Tested ${res.sampled_count} of ${res.total_matched} matching files (${formatSeconds(res.estimated_seconds)} est. full folder${reviewNote}).`;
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
      this.notice("Enter a local folder path first.");
      return;
    }
    this.notice("");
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
      this.notice(err.message);
    } finally {
      $("bj-start-btn").disabled = false;
    }
  }

  async refresh() {
    try {
      const data = await batchJobsApi.list();
      this.jobs = data.jobs || [];
      this.renderJobs();
      if (this.selectedID) {
        const stillExists = this.jobs.some((j) => j.id === this.selectedID);
        if (stillExists) {
          await this.loadReport(this.selectedID);
        } else {
          this.selectedID = "";
          $("bj-report").hidden = true;
        }
      }
    } catch (err) {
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
    badges.append(el("span", "bj-badge", TASK_LABELS[job.task] || job.task));
    badges.append(el("span", "bj-badge", SCHEDULE_LABELS[job.schedule_mode] || job.schedule_mode));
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
    counts.append(el("span", "", `${job.done_files} done`));
    if (job.review_files > 0) {
      counts.append(el("span", "", `${job.review_files} need a look`));
    }
    if (job.failed_files > 0) {
      counts.append(el("span", "", `${job.failed_files} failed`));
    }
    if (job.skipped_files > 0) {
      counts.append(el("span", "", `${job.skipped_files} skipped`));
    }

    const acts = this.buildJobActions(job);
    li.append(top, progWrap, counts, acts);
    return li;
  }

  buildJobActions(job) {
    const acts = el("div", "bj-job-acts");
    const inspectBtn = el("button", "ghost sm", "Inspect report");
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
      acts.append(this.actionBtn("Pause", "ghost sm", () => batchJobsApi.pause(job.id)));
      acts.append(this.actionBtn("Cancel", "ghost sm", () => batchJobsApi.cancel(job.id)));
    } else if (job.state === "paused") {
      acts.append(this.actionBtn("Resume", "send sm", () => batchJobsApi.resume(job.id)));
      acts.append(this.actionBtn("Cancel", "ghost sm", () => batchJobsApi.cancel(job.id)));
    }
    if (job.failed_files > 0 || job.review_files > 0) {
      acts.append(this.actionBtn("Retry flagged", "ghost sm", () => batchJobsApi.retry(job.id)));
    }
    if (job.state === "done" || job.state === "cancelled" || job.state === "failed") {
      acts.append(this.actionBtn("Remove", "plain", () => batchJobsApi.remove(job.id)));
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
    try {
      const data = await batchJobsApi.get(id, this.reportFilter);
      const job = data.job;
      $("bj-report-title").textContent = job.title;
      $("bj-report-meta").textContent =
        `${job.done_files} done · ${job.review_files} need a look · ${job.failed_files} failed`;
      const list = $("bj-report-list");
      list.replaceChildren();
      const items = data.items || [];
      if (items.length === 0) {
        list.append(el("li", "bj-meta", "No files match this filter."));
      } else {
        for (const it of items) {
          list.append(this.buildItemRow(it));
        }
      }
      $("bj-report").hidden = false;
    } catch (err) {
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
      const reason = REASON_LABELS[item.uncertainty_reason] || item.uncertainty_reason;
      li.append(el("p", "bj-item-reason", `Check: ${reason}`));
    }
    if (item.output_summary) {
      li.append(el("p", "bj-item-summary", item.output_summary));
    }
    return li;
  }
}
