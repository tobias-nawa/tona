// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The state of the engine: a banner above the chat, sidebar status cue, and Start/Stop in Settings. tona-app asks
// the server, which runs the fixed `tona start` or `tona stop` of the installation; nothing here names a command.
import { api } from "./api.js";
import { choose } from "./notes-dialogs.js";

const $ = (id) => document.getElementById(id);
const SLOW_MS = 15000;
const FAST_MS = 2000;
const SETTLE_MS = 60000; // a service that was started may need this long to answer

const STATUS_LABELS = {
  stopped: "Stopped",
  loading: "Loading",
  running: "Running",
  coding: "Coding active",
  idle: "Idle",
};

function engineState(s) {
  if (!s.running) {
    return "not running";
  }
  if (s.loading) {
    return "loading the model";
  }
  if (s.error) {
    return s.error;
  }
  let base = s.n_ctx ? `ready, context ${s.n_ctx} tokens` : "ready";
  if (s.lookback_enabled) {
    base = `${base} · Lookback active`;
  }
  if (s.coding_active) {
    return s.coding_project ? `${base} · coding active (${s.coding_project})` : `${base} · coding active`;
  }
  return base;
}

// busy: a job runs, or a start finished a moment ago and the engine does not answer yet.
function busy(status, job) {
  if (!job) {
    return false;
  }
  if (job.state === "running") {
    return true;
  }
  return job.state === "ok" && job.action === "start" && !status.running && Date.now() - Date.parse(job.finished) < SETTLE_MS;
}

// describe returns the banner text for a state, or "" when the engine is ready.
function describe(status, job) {
  if (busy(status, job)) {
    return job.action === "stop" ? "Stopping the engine..." : "Starting the engine...";
  }
  if (!status.running) {
    return job && job.state === "failed" ? `The engine did not ${job.action}.` : "The Tona engine is not running.";
  }
  return status.loading ? "The engine is loading its model." : "";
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
    $("engine-start").addEventListener("click", () => this.begin(api.engineStart));
    $("engine-start-settings").addEventListener("click", () => this.begin(api.engineStart));
    $("engine-stop").addEventListener("click", () => this.askStop());
    $("scheduler-yield")?.addEventListener("click", () => this.yieldGPU());
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible") {
        this.refresh();
      } else {
        clearTimeout(this.timer);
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
      btn.textContent = "Returning...";
    }
    try {
      await api.engineYield();
    } catch (err) {
      this.show(err.message, false, "");
    } finally {
      this.yielding = false;
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Return GPU";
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
    txt.textContent = sec >= 1 ? `Coding agent waiting for GPU (${sec}s)` : "Coding agent waiting for GPU";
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
    } else if (this.engineLoading) {
      state = "loading";
    } else if (this.streaming) {
      state = "running";
    } else if (this.codingActive) {
      state = "coding";
    }
    btn.dataset.state = state;
    label.textContent = STATUS_LABELS[state];
    btn.title = state === "coding" && this.codingProject ? `Coding active (${this.codingProject})` : "Engine status";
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
    $("settings").close();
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
    let fast = false;
    try {
      const data = await api.status();
      const { url, status, control, job } = data;
      this.applyScheduler(data, status);
      $("engine-url").textContent = url;
      $("engine-state").textContent = engineState(status);
      fast = this.paint(status, control, job) || this.codingWaiting > 0;
    } catch (err) {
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

  // paint shows the state and returns whether to ask again soon.
  paint(status, control, job) {
    const running = busy(status, job);
    const text = describe(status, job);
    const down = !status.running && !running;
    const hint = down && !control ? " Start it with: tona start" : "";
    const failed = down && job && job.state === "failed";
    const log = failed ? [job.output, job.log].filter(Boolean).join("\n\n") : "";
    this.show(text && text + hint, down && control, log);
    this.seenStatus = true;
    this.engineDown = down;
    this.engineLoading = Boolean(running || status.loading);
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
