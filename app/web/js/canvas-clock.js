// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Interactive Canvas Clock widget: countdown timer, stopwatch with laps, and alarm (strict CSP, pure DOM).
import {
  MAX_DURATION,
  MAX_LAPS,
  computeNextAlarm,
  defaultAlarmTime,
  formatAlarmStatus,
  formatCountdown,
  formatLap,
  formatStopwatchParts,
  normalizeClockState,
  registerTicker,
  stopwatchElapsedMs,
  timerRemainingMs,
} from "./canvas-clock-fmt.js";
import { t } from "./i18n.js";

const MODES = [
  ["timer", "clock.mode_timer"],
  ["stopwatch", "clock.mode_stopwatch"],
  ["alarm", "clock.mode_alarm"],
];
const PRESETS = [
  ["5m", 300],
  ["15m", 900],
  ["25m", 1500],
];

const firingKeys = new Set();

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

function buildButton(label, cls, onClick, disabled = false) {
  const b = el("button", `clk-btn ${cls}`, label);
  b.type = "button";
  b.disabled = disabled;
  b.addEventListener("click", onClick);
  return b;
}

function buildTabs(mode, onSwitch) {
  const bar = el("div", "clk-seg");
  bar.setAttribute("role", "tablist");
  bar.setAttribute("aria-label", t("clock.mode_aria"));
  for (const [id, key] of MODES) {
    const btn = el("button", "clk-tab", t(key));
    btn.type = "button";
    btn.setAttribute("role", "tab");
    btn.setAttribute("aria-selected", String(mode === id));
    btn.dataset.mode = id;
    btn.addEventListener("click", () => {
      if (mode !== id) {
        onSwitch(id);
      }
    });
    bar.append(btn);
  }
  return bar;
}

function buildFiredBanner(cl, onDismiss, onRestart) {
  const box = el("div", "clk-fired");
  box.setAttribute("role", "status");
  const head = el("div", "clk-fired-head");
  head.append(el("span", "clk-fired-chip", t(cl.mode === "alarm" ? "clock.alarm_triggered" : "common.done")));
  const fallback = cl.mode === "alarm" ? t("clock.alarm_at", { time: cl.alarm_time }) : t("clock.countdown_complete");
  const btns = el("div", "clk-fired-actions");
  btns.append(buildButton(t("common.dismiss"), "ghost", onDismiss));
  if (cl.mode === "timer") {
    btns.append(buildButton(t("clock.restart"), "primary", onRestart));
  }
  box.append(head, el("p", "clk-fired-msg", cl.message || fallback), btns);
  return box;
}

function buildNumField(label, aria, max, value, onInput) {
  const wrap = el("label", "clk-field");
  wrap.append(el("span", "clk-field-lbl", label));
  const input = el("input", "clk-num");
  input.type = "number";
  input.min = "0";
  input.max = String(max);
  input.value = String(value);
  input.setAttribute("aria-label", aria);
  input.addEventListener("input", onInput);
  wrap.append(input);
  return { wrap, input };
}

function buildTimerConfig(draft, onDurationDraft, onPreset) {
  const wrap = el("div", "clk-config");
  const durRow = el("div", "clk-dur-row");
  let minIn;
  let secIn;
  const syncDur = () => {
    const m = Math.max(0, Math.min(1440, Number.parseInt(minIn.value, 10) || 0));
    const s = Math.max(0, Math.min(59, Number.parseInt(secIn.value, 10) || 0));
    draft.durationSec = Math.max(1, Math.min(MAX_DURATION, m * 60 + s));
    onDurationDraft();
  };
  const minF = buildNumField(t("clock.min_short"), t("clock.minutes"), 1440, Math.floor(draft.durationSec / 60), syncDur);
  const secF = buildNumField(t("clock.sec_short"), t("clock.seconds"), 59, draft.durationSec % 60, syncDur);
  minIn = minF.input;
  secIn = secF.input;

  const presets = el("div", "clk-presets");
  for (const [label, secs] of PRESETS) {
    const p = el("button", "clk-preset", label);
    p.type = "button";
    p.dataset.seconds = String(secs);
    if (draft.durationSec === secs) {
      p.setAttribute("aria-pressed", "true");
    }
    p.addEventListener("click", () => {
      draft.durationSec = secs;
      minIn.value = String(Math.floor(secs / 60));
      secIn.value = String(secs % 60);
      onPreset(secs);
    });
    presets.append(p);
  }
  durRow.append(minF.wrap, el("span", "clk-colon", ":"), secF.wrap, presets);

  const msgIn = el("input", "clk-msg-input");
  msgIn.type = "text";
  msgIn.maxLength = 200;
  msgIn.placeholder = t("clock.notification_placeholder");
  msgIn.setAttribute("aria-label", t("clock.notification_aria"));
  msgIn.value = draft.message;
  msgIn.addEventListener("input", () => {
    draft.message = msgIn.value;
  });
  wrap.append(durRow, msgIn);
  return wrap;
}

function buildAlarmConfig(draft, onTimeDraft) {
  const wrap = el("div", "clk-config");
  const row = el("div", "clk-alarm-row");
  const timeWrap = el("label", "clk-field clk-time-field");
  timeWrap.append(el("span", "clk-field-lbl", t("clock.time_label")));
  const timeIn = el("input", "clk-time-input");
  timeIn.type = "time";
  timeIn.value = draft.alarmTime;
  timeIn.setAttribute("aria-label", t("clock.alarm_time_aria"));
  timeIn.addEventListener("input", () => {
    draft.alarmTime = timeIn.value;
    onTimeDraft();
  });
  timeWrap.append(timeIn);

  const msgIn = el("input", "clk-msg-input");
  msgIn.type = "text";
  msgIn.maxLength = 200;
  msgIn.placeholder = t("clock.reminder_placeholder");
  msgIn.setAttribute("aria-label", t("clock.reminder_aria"));
  msgIn.value = draft.message;
  msgIn.addEventListener("input", () => {
    draft.message = msgIn.value;
  });
  row.append(timeWrap, msgIn);
  wrap.append(row);
  return wrap;
}

function buildLapList(laps) {
  const list = el("ol", "clk-laps");
  list.setAttribute("aria-label", t("clock.laps_aria"));
  for (let i = laps.length - 1; i >= 0; i -= 1) {
    const total = laps[i];
    const delta = Math.max(0, total - (i > 0 ? laps[i - 1] : 0));
    const li = el("li", "clk-lap");
    li.append(
      el("span", "clk-lap-num", `#${i + 1}`),
      el("span", "clk-lap-delta", `+${formatLap(delta)}`),
      el("span", "clk-lap-total", formatLap(total)),
    );
    list.append(li);
  }
  return list;
}

function updateTimerDisplay(cl, draft, nodes, nowMs, triggerFire) {
  const active = cl.running || cl.elapsed_ms > 0 || cl.fired;
  const rem = active ? timerRemainingMs(cl, nowMs) : draft.durationSec * 1000;
  const total = Math.max(1000, (cl.running || cl.elapsed_ms > 0 ? cl.duration_sec : draft.durationSec) * 1000);
  nodes.main.textContent = formatCountdown(rem);
  nodes.tenths.textContent = "";
  if (nodes.progress) {
    nodes.progress.value = Math.max(0, Math.min(1000, Math.round(((total - rem) / total) * 1000)));
  }
  if (cl.fired) {
    nodes.status.textContent = "";
  } else if (cl.running) {
    nodes.status.textContent = cl.message || t("clock.running");
  } else if (cl.elapsed_ms > 0) {
    nodes.status.textContent = cl.message ? t("clock.paused_msg", { message: cl.message }) : t("scheduled.paused");
  } else {
    nodes.status.textContent = "";
  }
  if (cl.running && !cl.fired && rem <= 0) {
    triggerFire();
  }
}

function updateClockDisplay(cl, draft, nodes, triggerFire) {
  const nowMs = Date.now();
  if (cl.mode === "timer") {
    updateTimerDisplay(cl, draft, nodes, nowMs, triggerFire);
    return;
  }
  if (cl.mode === "stopwatch") {
    const elapsed = stopwatchElapsedMs(cl, nowMs);
    const parts = formatStopwatchParts(elapsed);
    nodes.main.textContent = parts.main;
    nodes.tenths.textContent = parts.tenths;
    nodes.status.textContent = cl.running ? t("clock.running") : elapsed > 0 ? t("scheduled.paused") : "";
    return;
  }
  nodes.main.textContent = cl.running || cl.fired ? cl.alarm_time || "--:--" : draft.alarmTime || "--:--";
  nodes.tenths.textContent = "";
  nodes.status.textContent = formatAlarmStatus(cl, nowMs);
  if (cl.running && !cl.fired && cl.target_at > 0 && nowMs >= cl.target_at) {
    triggerFire();
  }
}

function idleClock(mode, durationSec, alarmTime, message, laps = []) {
  return {
    mode,
    duration_sec: durationSec,
    alarm_time: alarmTime,
    message,
    running: false,
    started_at: 0,
    elapsed_ms: 0,
    target_at: 0,
    fired: false,
    laps,
  };
}

function appendMiddleSection(root, cl, draft, updateDisplay, commit) {
  if (cl.fired) {
    const onDismiss = () => commit(idleClock(cl.mode, cl.duration_sec, cl.alarm_time, cl.message));
    const onRestart = () => {
      const now = Date.now();
      commit({
        ...idleClock("timer", cl.duration_sec, "", cl.message),
        running: true,
        started_at: now,
        target_at: now + cl.duration_sec * 1000,
      });
    };
    root.append(buildFiredBanner(cl, onDismiss, onRestart));
    return;
  }
  if (cl.mode === "timer" && !cl.running && cl.elapsed_ms === 0) {
    root.append(
      buildTimerConfig(draft, updateDisplay, (secs) => commit(idleClock("timer", secs, "", draft.message.trim()))),
    );
  } else if (cl.mode === "alarm" && !cl.running) {
    root.append(buildAlarmConfig(draft, updateDisplay));
  } else if (cl.mode === "alarm" && cl.running && cl.message) {
    root.append(el("p", "clk-msg-preview", cl.message));
  }
}

function makeCommitter(widget, handlers) {
  let saving = false;
  return async (next) => {
    if (saving || !handlers.onSave) {
      return;
    }
    saving = true;
    try {
      await handlers.onSave(widget, next);
    } finally {
      saving = false;
    }
  };
}

function makeFireTrigger(widget, cl, handlers) {
  return async () => {
    if (!handlers.onFire || cl.fired) {
      return;
    }
    const key = `${widget.id}:${cl.target_at}`;
    if (firingKeys.has(key)) {
      return;
    }
    firingKeys.add(key);
    try {
      await handlers.onFire(widget);
    } finally {
      firingKeys.delete(key);
    }
  };
}

function buildReadout(root, mode) {
  const readout = el("div", "clk-readout");
  readout.setAttribute("aria-live", "off");
  const main = el("span", "clk-digits");
  const tenths = el("span", "clk-tenths");
  readout.append(main, tenths);
  root.append(readout);
  let progress = null;
  if (mode === "timer") {
    progress = el("progress", "clk-progress");
    progress.max = 1000;
    progress.setAttribute("aria-label", t("clock.progress_aria"));
    root.append(progress);
  }
  const status = el("p", "clk-status");
  root.append(status);
  return { main, tenths, progress, status };
}

export function renderClockWidget(widget, handlers = {}) {
  const cl = normalizeClockState(widget.content?.clock);
  const root = el("div", "clk-widget");
  root.dataset.mode = cl.mode;
  root.dataset.running = String(cl.running);
  root.dataset.fired = String(cl.fired);

  const draft = { durationSec: cl.duration_sec, alarmTime: cl.alarm_time || defaultAlarmTime(), message: cl.message };
  const commit = makeCommitter(widget, handlers);
  const triggerFire = makeFireTrigger(widget, cl, handlers);
  const onSwitchMode = (mode) =>
    commit(
      idleClock(
        mode,
        draft.durationSec || 300,
        mode === "alarm" ? draft.alarmTime : cl.alarm_time,
        draft.message.trim(),
        mode === "stopwatch" ? cl.laps : [],
      ),
    );

  root.append(buildTabs(cl.mode, onSwitchMode));
  const nodes = buildReadout(root, cl.mode);
  const updateDisplay = () => updateClockDisplay(cl, draft, nodes, triggerFire);

  appendMiddleSection(root, cl, draft, updateDisplay, commit);
  if (!cl.fired) {
    root.append(buildModeActions(cl, draft, commit));
  }
  if (cl.mode === "stopwatch" && cl.laps.length > 0) {
    root.append(buildLapList(cl.laps));
  }

  updateDisplay();
  if (cl.running && !cl.fired) {
    registerTicker(root, updateDisplay);
  }
  return root;
}

function buildModeActions(cl, draft, commit) {
  const row = el("div", "clk-actions");
  if (cl.mode === "timer") {
    return buildTimerActions(row, cl, draft, commit);
  }
  if (cl.mode === "stopwatch") {
    return buildStopwatchActions(row, cl, commit);
  }
  return buildAlarmActions(row, cl, draft, commit);
}

function buildTimerActions(row, cl, draft, commit) {
  if (cl.running) {
    row.append(
      buildButton(t("scheduled.pause"), "primary", () => {
        const totalMs = cl.duration_sec * 1000;
        const rem = timerRemainingMs(cl, Date.now());
        commit({
          ...cl,
          running: false,
          started_at: 0,
          elapsed_ms: Math.min(totalMs, Math.max(0, totalMs - rem)),
          target_at: 0,
          fired: false,
        });
      }),
    );
  } else {
    row.append(
      buildButton(t(cl.elapsed_ms > 0 ? "scheduled.resume" : "common.start"), "primary", () => {
        const now = Date.now();
        const dur = cl.elapsed_ms > 0 ? cl.duration_sec : Math.max(1, Math.min(MAX_DURATION, draft.durationSec));
        const rem = cl.elapsed_ms > 0 ? Math.max(1000, dur * 1000 - cl.elapsed_ms) : dur * 1000;
        commit({
          mode: "timer",
          duration_sec: dur,
          message: (cl.elapsed_ms > 0 ? cl.message : draft.message).trim(),
          running: true,
          started_at: now,
          elapsed_ms: cl.elapsed_ms,
          target_at: now + rem,
          fired: false,
        });
      }),
    );
  }
  const active = cl.running || cl.elapsed_ms > 0;
  row.append(
    buildButton(
      t("common.reset"),
      "ghost",
      () =>
        commit(
          idleClock(
            "timer",
            active ? cl.duration_sec : draft.durationSec,
            "",
            (active ? cl.message : draft.message).trim(),
          ),
        ),
      !active,
    ),
  );
  return row;
}

function buildStopwatchActions(row, cl, commit) {
  if (cl.running) {
    row.append(
      buildButton(t("scheduled.pause"), "primary", () => {
        commit({ ...cl, running: false, started_at: 0, elapsed_ms: stopwatchElapsedMs(cl, Date.now()) });
      }),
    );
  } else {
    row.append(
      buildButton(t(cl.elapsed_ms > 0 ? "scheduled.resume" : "common.start"), "primary", () => {
        commit({ ...cl, running: true, started_at: Date.now() });
      }),
    );
  }
  row.append(
    buildButton(
      t("clock.lap"),
      "ghost",
      () => commit({ ...cl, laps: [...cl.laps, stopwatchElapsedMs(cl, Date.now())] }),
      !cl.running || cl.laps.length >= MAX_LAPS,
    ),
    buildButton(
      t("common.reset"),
      "ghost",
      () => commit({ mode: "stopwatch", running: false, started_at: 0, elapsed_ms: 0, laps: [] }),
      !cl.running && cl.elapsed_ms === 0 && cl.laps.length === 0,
    ),
  );
  return row;
}

function buildAlarmActions(row, cl, draft, commit) {
  if (cl.running) {
    row.append(buildButton(t("clock.cancel_alarm"), "ghost", () => commit(idleClock("alarm", 0, cl.alarm_time, cl.message))));
    return row;
  }
  row.append(
    buildButton(t("clock.set_alarm"), "primary", () => {
      const next = computeNextAlarm(draft.alarmTime, Date.now());
      if (!next) {
        return;
      }
      commit({
        ...idleClock("alarm", 0, next.hhmm, draft.message.trim()),
        running: true,
        started_at: Date.now(),
        target_at: next.targetAt,
      });
    }),
  );
  return row;
}
