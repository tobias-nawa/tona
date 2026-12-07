// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The state of the engine: a banner above the chat, and Start and Stop in Settings. tona-app asks the server, which
// runs the fixed `tona start` or `tona stop` of the installation; nothing here names a command. While a job runs or
// the model loads, the page asks every 2 seconds, else every 15.
import { api } from "./api.js";
import { choose } from "./notes-dialogs.js";

const $ = (id) => document.getElementById(id);
const SLOW_MS = 15000;
const FAST_MS = 2000;
const SETTLE_MS = 60000; // a service that was started may need this long to answer

function engineState(s) {
  if (!s.running) {
    return "not running";
  }
  if (s.loading) {
    return "loading the model";
  }
  return s.error || (s.n_ctx ? `ready, context ${s.n_ctx} tokens` : "ready");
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

function setOffline(down) {
  const offline = $("rail-offline");
  if (offline) {
    offline.hidden = !down;
  }
}

export class EngineControl {
  constructor(onReady) {
    this.onReady = onReady; // called when the engine is ready, to clear an old chat notice
    this.timer = 0;
    $("engine-start").addEventListener("click", () => this.begin(api.engineStart));
    $("engine-start-settings").addEventListener("click", () => this.begin(api.engineStart));
    $("engine-stop").addEventListener("click", () => this.askStop());
    document.addEventListener("visibilitychange", () => this.refresh());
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

  async refresh() {
    clearTimeout(this.timer);
    let fast = false;
    try {
      const { url, status, control, job } = await api.engine();
      $("engine-url").textContent = url;
      $("engine-state").textContent = engineState(status);
      fast = this.paint(status, control, job);
    } catch (err) {
      $("engine-state").textContent = err.message;
      setOffline(true);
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
    setOffline(down);
    $("engine-btns").hidden = !control;
    $("engine-start-settings").disabled = status.running || running;
    $("engine-stop").disabled = !status.running || running;
    if (status.running && !status.loading && !running) {
      this.onReady();
    }
    return Boolean(running || status.loading);
  }
}
