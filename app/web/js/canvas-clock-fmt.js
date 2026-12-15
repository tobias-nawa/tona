// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure formatting, alarm schedule math, state helpers, and shared ticker for the Canvas Clock widget (#634).
import { t } from "./i18n.js";

export const MAX_DURATION = 86400;
export const MAX_LAPS = 50;
export const FIRE_BASE_BACKOFF_MS = 2000;
export const FIRE_MAX_BACKOFF_MS = 32000;
export const FIRE_MAX_ATTEMPTS = 5;

const activeWidgets = new Set();
const fireRetryState = new Map();
let tickerId = null;

function pad2(n) {
  return String(Math.max(0, Math.floor(n))).padStart(2, "0");
}

export function formatCountdown(ms) {
  const totalSec = Math.ceil(Math.max(0, ms) / 1000);
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  return h > 0 ? `${pad2(h)}:${pad2(m)}:${pad2(s)}` : `${pad2(m)}:${pad2(s)}`;
}

export function formatStopwatchParts(ms) {
  const safe = Math.max(0, ms);
  const tenths = Math.floor((safe % 1000) / 100);
  const totalSec = Math.floor(safe / 1000);
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  const main = h > 0 ? `${pad2(h)}:${pad2(m)}:${pad2(s)}` : `${pad2(m)}:${pad2(s)}`;
  return { main, tenths: `.${tenths}` };
}

export function formatLap(ms) {
  const p = formatStopwatchParts(ms);
  return `${p.main}${p.tenths}`;
}

export function defaultAlarmTime() {
  const d = new Date(Date.now() + 3600 * 1000);
  return `${pad2(d.getHours())}:00`;
}

export function computeNextAlarm(hhmm, nowMs = Date.now()) {
  const m = /^(\d{1,2}):(\d{2})$/.exec((hhmm || "").trim());
  if (!m) {
    return null;
  }
  const hour = Number(m[1]);
  const min = Number(m[2]);
  if (hour < 0 || hour > 23 || min < 0 || min > 59) {
    return null;
  }
  const now = new Date(nowMs);
  const cand = new Date(now.getFullYear(), now.getMonth(), now.getDate(), hour, min, 0, 0);
  let tomorrow = false;
  if (cand.getTime() <= nowMs) {
    cand.setDate(cand.getDate() + 1);
    tomorrow = true;
  }
  return { hhmm: `${pad2(hour)}:${pad2(min)}`, targetAt: cand.getTime(), tomorrow };
}

export function formatAlarmStatus(cl, nowMs) {
  if (cl.fired) {
    return cl.alarm_time ? t("clock.triggered_at", { time: cl.alarm_time }) : t("clock.alarm_triggered");
  }
  if (!cl.running || !cl.target_at) {
    return t(cl.alarm_time ? "clock.alarm_off" : "clock.choose_alarm_time");
  }
  const target = new Date(cl.target_at);
  const now = new Date(nowMs);
  const sameDay =
    target.getFullYear() === now.getFullYear() &&
    target.getMonth() === now.getMonth() &&
    target.getDate() === now.getDate();
  const day = t(sameDay ? "clock.today" : "clock.tomorrow");
  const remSec = Math.max(0, Math.ceil((cl.target_at - nowMs) / 1000));
  const remH = Math.floor(remSec / 3600);
  const remM = Math.floor((remSec % 3600) / 60);
  if (remH > 0) {
    return t("clock.rings_hm", { day, time: cl.alarm_time, hours: remH, minutes: remM });
  }
  if (remM > 0) {
    return t("clock.rings_m", { day, time: cl.alarm_time, minutes: remM });
  }
  return t("clock.rings_s", { day, time: cl.alarm_time, seconds: remSec });
}

export function normalizeClockState(raw) {
  const c = raw || {};
  const mode = c.mode === "stopwatch" || c.mode === "alarm" ? c.mode : "timer";
  return {
    mode,
    duration_sec: c.duration_sec > 0 ? c.duration_sec : 300,
    alarm_time: c.alarm_time || "",
    message: c.message || "",
    running: Boolean(c.running),
    started_at: Number(c.started_at || 0),
    elapsed_ms: Number(c.elapsed_ms || 0),
    target_at: Number(c.target_at || 0),
    fired: Boolean(c.fired),
    laps: Array.isArray(c.laps) ? c.laps.map(Number) : [],
  };
}

export function timerRemainingMs(cl, nowMs) {
  const totalMs = cl.duration_sec * 1000;
  if (cl.fired) {
    return 0;
  }
  if (cl.running && cl.target_at > 0) {
    return Math.max(0, cl.target_at - nowMs);
  }
  return Math.max(0, totalMs - cl.elapsed_ms);
}

export function stopwatchElapsedMs(cl, nowMs) {
  if (cl.running && cl.started_at > 0) {
    return cl.elapsed_ms + Math.max(0, nowMs - cl.started_at);
  }
  return cl.elapsed_ms;
}

export function registerTicker(node, tick) {
  activeWidgets.add({ node, tick });
  if (tickerId !== null) {
    return;
  }
  tickerId = setInterval(() => {
    for (const entry of [...activeWidgets]) {
      if (!entry.node.isConnected) {
        activeWidgets.delete(entry);
      } else {
        entry.tick();
      }
    }
    if (activeWidgets.size === 0) {
      clearInterval(tickerId);
      tickerId = null;
    }
  }, 100);
}

export function clearClockFireRetries(widgetId, keepKey = "") {
  const prefix = `${widgetId}:`;
  for (const key of [...fireRetryState.keys()]) {
    if (key.startsWith(prefix) && key !== keepKey) {
      fireRetryState.delete(key);
    }
  }
}

export function createClockFireTrigger(widget, cl, handlers) {
  let fired = false;
  return async () => {
    if (!handlers.onFire || cl.fired || fired) {
      return;
    }
    const key = `${widget.id}:${cl.target_at}`;
    const now = Date.now();
    let state = fireRetryState.get(key);
    if (state && (state.inFlight || state.done || state.attempts >= FIRE_MAX_ATTEMPTS || now < state.nextAt)) {
      return;
    }
    if (!state) {
      state = { inFlight: false, attempts: 0, nextAt: 0, done: false };
      fireRetryState.set(key, state);
    }
    state.inFlight = true;
    let ok = false;
    try {
      const res = await handlers.onFire(widget);
      ok = res !== false;
      // A refused or missing route never succeeds on retry; stop instead of repeating until the attempt cap.
      if (res === "permanent") {
        state.attempts = FIRE_MAX_ATTEMPTS;
      }
    } catch {
      ok = false;
    } finally {
      state.inFlight = false;
      if (ok) {
        fired = true;
      }
      if (fireRetryState.get(key) === state) {
        if (ok) {
          state.done = true;
        } else {
          state.attempts += 1;
          const delay = Math.min(FIRE_MAX_BACKOFF_MS, FIRE_BASE_BACKOFF_MS * (2 ** (state.attempts - 1)));
          state.nextAt = Date.now() + delay;
        }
      }
    }
  };
}
