// The text forms of block content for the edit dialog: one line per row, point or transcript line, parts separated by
// " | ". A time is written m:ss or h:mm:ss and kept as seconds.

export function formatTime(seconds) {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = String(seconds % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

// parseTime reads "12:31" or "1:02:03" (or plain seconds); NaN when it is neither.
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
    throw new Error("Write the column names in the first line, separated by |.");
  }
  return { columns: cells(head), rows: rows.map(cells) };
}

function decodeTranscript(text) {
  return {
    lines: lines(text).map((line) => {
      const [t, who, ...rest] = cells(line);
      const seconds = parseTime(t);
      if (Number.isNaN(seconds) || rest.length === 0) {
        throw new Error(`Write each line as: 12:31 | speaker | text. Not understood: ${line}`);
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

// decode turns the text of the dialog into content; it throws an Error with a sentence for the user.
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
    default:
      return {};
  }
}

// encode is the opposite of decode, for editing a block.
export function encode(type, c) {
  switch (type) {
    case "text":
      return c.text || "";
    case "table":
      return [c.columns.join(" | "), ...c.rows.map((r) => r.join(" | "))].join("\n");
    case "transcript":
      return c.lines.map((l) => `${formatTime(l.t)} | ${l.who || ""} | ${l.text}`).join("\n");
    case "keypoints":
      return c.points.map((p) => (p.t === undefined || p.t === null ? p.text : `${formatTime(p.t)} | ${p.text}`)).join("\n");
    default:
      return "";
  }
}

export const HINTS = {
  text: "Markdown.",
  table: "First line: the column names. Then one line per row. Separate cells with |.",
  transcript: "One line per utterance: 12:31 | speaker | text.",
  keypoints: "One line per point. Start with a time to link it to the audio: 12:31 | point.",
};
