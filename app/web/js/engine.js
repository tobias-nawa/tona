// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The state of the engine: a banner above the chat, sidebar status cue, and Start/Stop in Settings. tona-app asks
// the server, which runs the fixed `tona start` or `tona stop` of the installation; nothing here names a command.
import { api } from "./api.js";
import { onLocaleChange, t } from "./i18n.js";
import { choose } from "./notes-dialogs.js";

const $ = (id) => document.getElementById(id);
const SLOW_MS = 5000; // how soon a stopped engine shows Start
const FAST_MS = 2000;
// A service that was started may need this long to answer. The wait ends earlier as soon as the engine has answered
// once after that start: from then on a missing engine has stopped, and the banner says so with Start.
const SETTLE_MS = 60000;

const STATUS_KEYS = {
  stopped: "engine.status_stopped",
  loading: "engine.status_loading",
  busy: "engine.status_busy",
  running: "engine.status_running",
  coding: "engine.status_coding",
  idle: "engine.status_idle",
};

function engineState(s) {
  if (!s.running) {
    return t("engine.state_not_running", null, "not running");
  }
  if (s.busy) {
    return t("engine.state_busy", null, "busy or still loading");
  }
  if (s.loading) {
    return t("engine.state_loading", null, "loading the model");
  }
  if (s.error) {
    return s.error;
  }
  let base = s.n_ctx ? t("engine.state_ready_ctx", { ctx: s.n_ctx }, `ready, context ${s.n_ctx} tokens`) : t("engine.state_ready", null, "ready");
  if (s.lookback_enabled) {
    base = `${base} · ${t("engine.state_lookback", null, "Lookback active")}`;
  }
  if (s.coding_active) {
    const coding = s.coding_project
      ? t("engine.state_coding_project", { project: s.coding_project })
      : t("engine.state_coding", null, "coding active");
    return `${base} · ${coding}`;
  }
  return base;
}

// busy: a job runs, or a start finished a moment ago and the engine has not answered yet (settled: it did).
function busy(status, job, settled) {
  if (!job) {
    return false;
  }
  if (job.state === "running") {
    return true;
  }
  return job.state === "ok" && job.action === "start" && !settled && !status.running && Date.now() - Date.parse(job.finished) < SETTLE_MS;
}

// describe returns the banner text for a state, or "" when the engine is ready.
function describe(status, job, settled, paired = false) {
  if (busy(status, job, settled)) {
    return job.action === "stop" ? t("engine.banner_stopping", null, "Stopping the engine...") : t("engine.banner_starting", null, "Starting the engine...");
  }
  if (!status.running) {
    return job && job.state === "failed"
      ? t("engine.banner_failed", { action: job.action }, `The engine did not ${job.action}.`)
      : paired
        ? t("engine.banner_not_running_paired", null, "The Tona engine on your computer is not running.")
        : t("engine.banner_not_running", null, "The Tona engine is not running.");
  }
  if (status.busy) {
    return t("engine.banner_busy", null, "Tona is busy or still loading. It answers as soon as it is ready.");
  }
  return status.loading ? t("engine.banner_loading", null, "The engine is loading its model.") : "";
}

export class EngineControl {
  constructor(onReady) {
    this.onReady = onReady; // called when the engine is ready, to clear an old chat notice
    this.timer = 0;
    this.streaming = false;
    this.engineDown = false;
    this.engineLoading = false;
    this.codingActive = false;
    this.codingProject = "";
    this.codingWaiting = 0;
    this.waitingSinceS = 0;
    this.yielding = false;
    this.seenStatus = false;
    this.wasReady = false;
    this.lastModel = "";
    this.answeredFor = ""; // the job (by its start time) after which the engine has answered
    this.desktopOnly = false;
    this.paired = false; // a paired device sees the engine state but cannot start or stop the engine
    $("engine-start").addEventListener("click", () => this.begin(api.engineStart));
    $("engine-start-settings").addEventListener("click", () => this.begin(api.engineStart));
    $("engine-stop").addEventListener("click", () => this.askStop());
    $("scheduler-yield")?.addEventListener("click", () => this.yieldGPU());
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible") {
        if (!this.desktopOnly) this.refresh();
      } else {
        clearTimeout(this.timer);
      }
    });
    onLocaleChange(() => {
      this.paintRailStatus();
      this.paintSchedulerBanner();
      if (this.seenStatus && !this.desktopOnly) {
        this.refresh();
      }
    });
  }

  async yieldGPU() {
    if (this.yielding) {
      return;
    }
    const btn = $("scheduler-yield");
    this.yielding = true;
    if (btn) {
      btn.disabled = true;
      btn.textContent = t("chat.returning_gpu", null, "Returning...");
    }
    try {
      await api.engineYield();
    } catch (err) {
      this.show(err.message, false, "");
    } finally {
      this.yielding = false;
      if (btn) {
        btn.disabled = false;
        btn.textContent = t("chat.return_gpu", null, "Return GPU");
      }
      await this.refresh();
    }
  }

  paintSchedulerBanner() {
    const bar = $("scheduler-banner");
    const txt = $("scheduler-banner-text");
    if (!bar || !txt) {
      return;
    }
    if (this.codingWaiting <= 0) {
      bar.hidden = true;
      return;
    }
    const sec = Math.floor(this.waitingSinceS || 0);
    txt.textContent = sec >= 1
      ? t("engine.coding_waiting_sec", { seconds: sec }, `Coding agent waiting for GPU (${sec}s)`)
      : t("engine.coding_waiting", null, "Coding agent waiting for GPU");
    bar.hidden = false;
  }

  setStreaming(on) {
    this.streaming = Boolean(on);
    this.paintRailStatus();
  }

  paintRailStatus() {
    const btn = $("rail-status");
    const label = $("rail-status-text");
    if (!btn || !label || !this.seenStatus) {
      return;
    }
    let state = "idle";
    if (this.engineDown) {
      state = "stopped";
    } else if (this.engineBusy) {
      state = "busy";
    } else if (this.engineLoading) {
      state = "loading";
    } else if (this.streaming) {
      state = "running";
    } else if (this.codingActive) {
      state = "coding";
    }
    btn.dataset.state = state;
    label.textContent = t(STATUS_KEYS[state]);
    btn.title = state === "coding" && this.codingProject
      ? t("engine.state_coding_project", { project: this.codingProject })
      : t("engine.status_title", null, "Engine status");
    btn.hidden = state === "idle";
  }

  async begin(call) {
    try {
      await call();
    } catch (err) {
      this.show(err.message, false, "");
      return;
    }
    await this.refresh();
  }

  async askStop() {
    const yes = await choose($("engine-stop-dialog"), { "engine-stop-confirm": true, "engine-stop-cancel": false });
    if (yes) {
      await this.begin(api.engineStop);
    }
  }

  show(text, canStart, log) {
    $("engine-banner").hidden = !text;
    $("engine-banner-text").textContent = text;
    $("engine-start").hidden = !canStart;
    $("engine-log").hidden = !log;
    $("engine-log").textContent = log;
  }

  applyScheduler(data, status) {
    const sched = data.scheduler || status?.scheduler || null;
    this.codingActive = Boolean(data.coding_active || status?.coding_active || sched?.coding_active);
    this.codingProject = data.coding_project || status?.coding_project || "";
    this.codingWaiting = sched && !sched.co_resident ? Number(sched.coding_waiting || 0) : 0;
    this.waitingSinceS = sched ? Number(sched.waiting_since_s || 0) : 0;
    this.paintSchedulerBanner();
  }

  async refresh() {
    clearTimeout(this.timer);
    if (this.desktopOnly) {
      return;
    }
    let fast = false;
    try {
      const data = this.paired ? await api.engineState() : await api.status();
      const { url, status, control, job } = data;
      if (!this.paired) {
        this.applyScheduler(data, status);
        $("engine-url").textContent = url;
        $("engine-state").textContent = engineState(status);
      }
      fast = this.paint(status, control, job) || this.codingWaiting > 0;
    } catch (err) {
      if (err?.status === 403 || err?.code === "desktop_only") {
        this.desktopOnly = true;
        this.engineDown = false;
        this.engineLoading = false;
        this.seenStatus = false;
        const btn = $("rail-status");
        if (btn) btn.hidden = true;
        return;
      }
      $("engine-state").textContent = err.message;
      this.seenStatus = true;
      this.wasReady = false;
      this.engineDown = true;
      this.engineLoading = false;
      this.applyScheduler({}, null);
      this.paintRailStatus();
    }
    if (document.visibilityState === "visible") {
      this.timer = setTimeout(() => this.refresh(), fast ? FAST_MS : SLOW_MS);
    }
  }

  // hasAnswered: the engine answered once since the last start or stop job began, so a missing engine has stopped.
  hasAnswered(status, job) {
    if (status.running && job) this.answeredFor = job.started;
    return Boolean(job) && this.answeredFor === job.started;
  }

  // bannerExtras: how to start when this app cannot (not on a paired device), and the log of a failed start or stop.
  bannerExtras(down, control, job) {
    const hint = down && !control && !this.paired ? ` ${t("engine.banner_start_hint", null, "Start it with: tona start")}` : "";
    const failed = down && job && job.state === "failed";
    return { hint, log: failed ? [job.output, job.log].filter(Boolean).join("\n\n") : "" };
  }

  // paint shows the state and returns whether to ask again soon.
  paint(status, control, job) {
    const settled = this.hasAnswered(status, job);
    const running = busy(status, job, settled);
    const text = describe(status, job, settled, this.paired);
    const down = !status.running && !running;
    const { hint, log } = this.bannerExtras(down, control, job);
    this.show(text && text + hint, down && control, log);
    this.seenStatus = true;
    this.engineDown = down;
    this.engineBusy = Boolean(status.busy);
    this.engineLoading = Boolean(running || status.loading || status.busy);
    this.paintRailStatus();
    $("engine-btns").hidden = !control;
    $("engine-start-settings").disabled = status.running || running;
    $("engine-stop").disabled = !status.running || running;
    this.notifyReadyTransition(Boolean(status.running && !status.loading && !running), status.model || "");
    return this.engineLoading;
  }

  notifyReadyTransition(isReady, model) {
    const becameReady = isReady && (!this.wasReady || model !== this.lastModel);
    this.wasReady = isReady;
    if (isReady) {
      this.lastModel = model;
    }
    if (becameReady) {
      this.onReady();
    }
  }
}
