// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// DOM rendering for canvas widgets (strict CSP: textContent and Markdown renderer only; media URLs use /media/<id>).
import { mediaUrl } from "./api.js";
import { renderCalcWidget } from "./canvas-calc.js";
import { renderChartWidget } from "./canvas-chart.js";
import { renderClockWidget } from "./canvas-clock.js";
import { formatTime } from "./canvas-codec.js";
import { t } from "./i18n.js";
import { renderMarkdown } from "./markdown.js";
import { appendAll } from "./dom-append.js";

export function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) {
    node.className = cls;
  }
  if (text !== undefined) {
    node.textContent = text;
  }
  return node;
}

const TYPE_KEYS = {
  text: "canvas.type_text",
  table: "canvas.type_table",
  chart: "canvas.type_chart",
  clock: "canvas.clock",
  image: "canvas.type_image",
  audio: "canvas.type_audio",
  transcript: "canvas.type_transcript",
  keypoints: "canvas.type_keypoints",
  calculator: "canvas.calculator",
};

export function typeName(type) {
  return t(TYPE_KEYS[type] || "canvas.type_text");
}

function mark(seconds, source, jump, cls = "t") {
  const b = el("button", cls, formatTime(seconds));
  b.type = "button";
  b.dataset.t = String(seconds);
  b.addEventListener("click", () => jump(seconds, source));
  return b;
}

function tableNode(c) {
  const cols = c?.columns || [];
  const rows = c?.rows || [];
  const table = el("table");
  const head = el("tr");
  appendAll(head, cols.map((h) => el("th", "", h ?? "")));
  const thead = el("thead");
  thead.append(head);
  const body = el("tbody");
  for (const row of rows) {
    const tr = el("tr");
    appendAll(tr, (row || []).map((cell) => el("td", "", cell ?? "")));
    body.append(tr);
  }
  table.append(thead, body);
  const wrap = el("div", "tablewrap");
  wrap.append(table);
  return wrap;
}

function mediaNode(b) {
  const c = b.content || {};
  const src = c.source || "";
  const box = el("div", "media");
  if (b.type === "image") {
    const img = el("img");
    img.src = mediaUrl(src);
    img.alt = c.caption || b.title || "";
    box.append(img);
  } else {
    const audio = el("audio");
    audio.controls = true;
    audio.preload = "metadata";
    audio.src = mediaUrl(src);
    audio.dataset.source = src;
    box.append(audio);
  }
  if (c.caption) {
    box.append(el("p", "muted small", c.caption));
  }
  return box;
}

function transcriptNode(b, jump) {
  const c = b.content || {};
  const box = el("div", "lines");
  for (const l of c.lines || []) {
    const tSec = l.t ?? 0;
    const row = el("div", "ln");
    row.dataset.t = String(tSec);
    row.append(mark(tSec, c.source || "", jump, "t tm"), el("span", "who", l.who || ""), el("span", "", l.text || ""));
    box.append(row);
  }
  return box;
}

function pointsNode(b, jump) {
  const c = b.content || {};
  const list = el("ol", "kp");
  list.dir = "auto";
  for (const p of c.points || []) {
    const li = el("li", "", p.text || "");
    if (p.t !== undefined && p.t !== null) {
      li.append(" ", mark(p.t, c.source || "", jump));
    }
    list.append(li);
  }
  return list;
}

export function bodyNode(w, jump, chartHandlers, calcHandlers, clockHandlers) {
  const c = w.content || {};
  switch (w.type) {
    case "text": {
      const box = el("div", "md");
      box.dir = "auto";
      box.append(renderMarkdown(c.text || "", new Map(), () => null));
      return box;
    }
    case "table":
      return tableNode(c);
    case "chart":
      return renderChartWidget(w, chartHandlers);
    case "calculator":
      return renderCalcWidget(w, calcHandlers);
    case "clock":
      return renderClockWidget(w, clockHandlers);
    case "image":
    case "audio":
      return mediaNode(w);
    case "transcript":
      return transcriptNode(w, jump);
    default:
      return pointsNode(w, jump);
  }
}

const SVG_NS = "http://www.w3.org/2000/svg";
const ACTION_ICONS = {
  Edit: ["M11.3 2.7a1.5 1.5 0 0 1 2.1 2.1L5.8 12.4 3 13l.6-2.8 7.7-7.5Z"],
  History: ["M3.5 8a4.5 4.5 0 1 0 1.3-3.2L3.5 6", "M3.5 3.2V6h2.8", "M8 5.8V8l1.6 1"],
  Up: ["M8 12.5v-9", "M4.5 7 8 3.5 11.5 7"],
  Down: ["M8 3.5v9", "M4.5 9 8 12.5 11.5 9"],
  Delete: ["M3.5 4.5h9", "M6 4.5V3h4v1.5", "M5 4.5l.5 8.5h5l.5-8.5"],
};

function actionIcon(label) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "ic ic-sm");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  for (const d of ACTION_ICONS[label] || []) {
    const p = document.createElementNS(SVG_NS, "path");
    p.setAttribute("d", d);
    svg.append(p);
  }
  return svg;
}

const ACTION_KEYS = {
  Edit: "common.edit",
  History: "canvas.history",
  Up: "canvas.move_up",
  Down: "canvas.move_down",
  Delete: "common.delete",
};

export function header(w, actions) {
  const h = el("div", "wh");
  h.append(el("b", "", w.title));
  const bar = el("span", "wact");
  for (const [id, run] of actions) {
    const cls = id === "Delete" ? "icon-btn icon-btn-sm is-danger" : "icon-btn icon-btn-sm";
    const a = el("button", cls);
    const label = ACTION_KEYS[id] ? t(ACTION_KEYS[id]) : id;
    a.type = "button";
    a.title = label;
    a.setAttribute("aria-label", label);
    a.append(actionIcon(id));
    a.addEventListener("click", run);
    bar.append(a);
  }
  h.append(bar);
  return h;
}
