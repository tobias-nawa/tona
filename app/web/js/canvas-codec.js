// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Text serialization for canvas widget editing: one line per row, point, or transcript utterance, separated by " | ".
import { t } from "./i18n.js";

export function formatTime(seconds) {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = String(seconds % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

// parseTime parses "12:31" or "1:02:03" (or plain seconds); returns NaN when invalid.
export function parseTime(text) {
  const parts = text.trim().split(":");
  if (parts.length > 3 || parts.some((p) => !/^\d+$/.test(p))) {
    return NaN;
  }
  return parts.reduce((total, p) => total * 60 + Number(p), 0);
}

const cells = (line) => line.split("|").map((c) => c.trim());
const lines = (text) => text.split("\n").filter((l) => l.trim() !== "");

function decodeTable(text) {
  const [head, ...rows] = lines(text);
  if (head === undefined) {
    throw new Error(t("canvas.err_table_header"));
  }
  return { columns: cells(head), rows: rows.map(cells) };
}

function decodeTranscript(text) {
  return {
    lines: lines(text).map((line) => {
      const [ts, who, ...rest] = cells(line);
      const seconds = parseTime(ts);
      if (Number.isNaN(seconds) || rest.length === 0) {
        throw new Error(t("canvas.err_transcript_line", { line }));
      }
      return { t: seconds, who, text: rest.join(" | ") };
    }),
  };
}

function decodePoints(text) {
  return {
    points: lines(text).map((line) => {
      const [first, ...rest] = cells(line);
      const seconds = rest.length > 0 ? parseTime(first) : NaN;
      return Number.isNaN(seconds) ? { text: line.trim() } : { text: rest.join(" | "), t: seconds };
    }),
  };
}

export function decode(type, text) {
  switch (type) {
    case "text":
      return { text };
    case "table":
      return decodeTable(text);
    case "transcript":
      return decodeTranscript(text);
    case "keypoints":
      return decodePoints(text);
    case "calculator":
      return { expression: text.trim() };
    default:
      return {};
  }
}

export function encode(type, content) {
  const c = content || {};
  switch (type) {
    case "text":
      return c.text || "";
    case "table":
      return [(c.columns || []).join(" | "), ...(c.rows || []).map((r) => (r || []).join(" | "))].join("\n");
    case "transcript":
      return (c.lines || []).map((l) => `${formatTime(l.t ?? 0)} | ${l.who || ""} | ${l.text || ""}`).join("\n");
    case "keypoints":
      return (c.points || []).map((p) => (p.t === undefined || p.t === null ? p.text || "" : `${formatTime(p.t)} | ${p.text || ""}`)).join("\n");
    case "calculator":
      return c.expression || "";
    default:
      return "";
  }
}

const HINT_KEYS = {
  text: "canvas.hint_text",
  table: "canvas.hint_table",
  transcript: "canvas.hint_transcript",
  keypoints: "canvas.hint_keypoints",
  calculator: "canvas.hint_calculator",
};

export function widgetHint(type) {
  return t(HINT_KEYS[type] || "canvas.hint_choose_source");
}
