// Drawing for the canvas: one block per card. Everything goes in with textContent or the Markdown renderer; the only
// URLs are /media/<id> for images and audio, which the app serves from Sources.
import { mediaUrl } from "./api.js";
import { formatTime } from "./canvas-codec.js";
import { renderMarkdown } from "./markdown.js";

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

export const typeName = {
  text: "Text", table: "Table", image: "Image", audio: "Audio", transcript: "Transcript", keypoints: "Key points",
};

// mark is a time mark; clicking it calls jump(seconds, source).
function mark(seconds, source, jump, cls = "t") {
  const b = el("button", cls, formatTime(seconds));
  b.type = "button";
  b.dataset.t = String(seconds);
  b.addEventListener("click", () => jump(seconds, source));
  return b;
}

function tableNode(c) {
  const table = el("table");
  const head = el("tr");
  head.append(...c.columns.map((h) => el("th", "", h)));
  const thead = el("thead");
  thead.append(head);
  const body = el("tbody");
  for (const row of c.rows) {
    const tr = el("tr");
    tr.append(...row.map((cell) => el("td", "", cell)));
    body.append(tr);
  }
  table.append(thead, body);
  const wrap = el("div", "tablewrap");
  wrap.append(table);
  return wrap;
}

function mediaNode(b) {
  const box = el("div", "media");
  if (b.type === "image") {
    const img = el("img");
    img.src = mediaUrl(b.content.source);
    img.alt = b.content.caption || b.title;
    box.append(img);
  } else {
    const audio = el("audio");
    audio.controls = true;
    audio.preload = "metadata";
    audio.src = mediaUrl(b.content.source);
    audio.dataset.source = b.content.source;
    box.append(audio);
  }
  if (b.content.caption) {
    box.append(el("p", "muted small", b.content.caption));
  }
  return box;
}

function transcriptNode(b, jump) {
  const box = el("div", "lines");
  for (const l of b.content.lines) {
    const row = el("div", "ln");
    row.dataset.t = String(l.t);
    row.append(mark(l.t, b.content.source, jump, "t tm"), el("span", "who", l.who || ""), el("span", "", l.text));
    box.append(row);
  }
  return box;
}

function pointsNode(b, jump) {
  const list = el("ol", "kp");
  for (const p of b.content.points) {
    const li = el("li", "", p.text);
    if (p.t !== undefined && p.t !== null) {
      li.append(" ", mark(p.t, b.content.source, jump));
    }
    list.append(li);
  }
  return list;
}

// bodyNode draws the content of a block by its type.
export function bodyNode(b, jump) {
  switch (b.type) {
    case "text": {
      const box = el("div", "md");
      box.append(renderMarkdown(b.content.text, new Map(), () => null));
      return box;
    }
    case "table":
      return tableNode(b.content);
    case "image":
    case "audio":
      return mediaNode(b);
    case "transcript":
      return transcriptNode(b, jump);
    default:
      return pointsNode(b, jump);
  }
}

// header is the line over a block: its title, who made it, and the quiet actions.
export function header(b, actions) {
  const h = el("div", "bh");
  const who = b.by === "you" ? "added by you" : "added by tona";
  h.append(el("b", "", b.title), el("span", "", who));
  const bar = el("span", "bact");
  for (const [label, run] of actions) {
    const a = el("button", "textlink", label);
    a.type = "button";
    a.addEventListener("click", run);
    bar.append(a);
  }
  h.append(bar);
  return h;
}
