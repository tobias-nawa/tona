// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A small Markdown renderer that builds DOM nodes and never markup: every piece of text goes in with textContent, so
// note text cannot become HTML. Links go only to other notes (a button that opens the page) or to https: addresses
// (shown as text, with a separate "open" link that opens a new tab). Nothing else becomes a link; images show as text.
//
// Supported: headings, paragraphs, lists (nested, numbered), tables, quotes, fenced code, rules, code spans, bold,
// italic, links. The link rules match internal/notes/links.go: the link text holds no brackets, and fenced code and code
// spans hide their content.

import { sourcesApi } from "./api.js";
import { buildDocLinkChip, buildNoteLinkChip, parseDocLink, parseNoteLink } from "./citations.js";
import { highlightCode } from "./code-highlight.js";
import { buildSourceChip } from "./drop-overlay.js";
import { t } from "./i18n.js";

const SOURCE_ORIGINAL = /^\/api\/sources\/([0-9a-f]{32})\/original$/;
const MAX_LABEL = 800;
const MAX_DEST = 2048;
const MAX_DEPTH = 6;
const FENCE = /^ {0,3}(`{3,}|~{3,})/;
const BULLET = /^( *)([-*+]|\d{1,9}[.)]) +(\S.*)?$/;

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

// safeHttps returns the normalised address of an https: link, or null for anything else.
export function safeHttps(dest) {
  if (dest.length > MAX_DEST || !/^https:\/\//i.test(dest)) {
    return null;
  }
  try {
    const url = new URL(dest);
    if (url.protocol !== "https:" || url.username || url.password || !url.hostname) {
      return null;
    }
    return url.href;
  } catch {
    return null;
  }
}

// skipCode returns the index after the code span that starts at i (a backtick), or after its run when none closes.
function skipCode(text, i, failed) {
  let n = 0;
  while (text[i + n] === "`") {
    n++;
  }
  if (!failed.has(n)) {
    const fence = "`".repeat(n);
    let pos = text.indexOf(fence, i + n);
    while (pos >= 0 && (text[pos - 1] === "`" || text[pos + n] === "`")) {
      pos = text.indexOf(fence, pos + 1);
    }
    if (pos >= 0) {
      return { end: pos + n, inner: text.slice(i + n, pos), n };
    }
    failed.add(n);
  }
  return { end: i + n, inner: null, n };
}

function labelEnd(text, i) {
  const failed = new Set();
  for (let j = i + 1; j < text.length && j - i <= MAX_LABEL; j++) {
    const c = text[j];
    if (c === "`") {
      j = skipCode(text, j, failed).end - 1;
    } else if (c === "\\") {
      j++;
    } else if (c === "[") {
      return -1;
    } else if (c === "]") {
      return j;
    }
  }
  return -1;
}

function skipBlanks(text, i) {
  while (text[i] === " " || text[i] === "\t") {
    i++;
  }
  return i;
}

// destination of a link after "](": <angle form> or a run without blanks and with balanced parentheses.
function parseDest(text, i) {
  i = skipBlanks(text, i);
  let start = i;
  let stop = i;
  if (text[i] === "<") {
    start++;
    stop = start;
    while (stop < text.length && stop - start <= MAX_DEST && !"<>\n".includes(text[stop])) {
      stop++;
    }
    if (text[stop] !== ">" || text.slice(start, stop).trim() === "") {
      return null;
    }
    i = stop + 1;
  } else {
    stop = plainDestEnd(text, start);
    i = stop;
  }
  if (stop === start || stop - start > MAX_DEST) {
    return null;
  }
  const end = titleAndClose(text, i);
  return end < 0 ? null : { dest: text.slice(start, stop), end };
}

function plainDestEnd(text, start) {
  let depth = 0;
  let stop = start;
  while (stop < text.length && stop - start <= MAX_DEST) {
    const c = text[stop];
    if (c <= " " || c === "\x7f") {
      break;
    }
    if (c === ")" && depth === 0) {
      break;
    }
    depth += c === "(" ? 1 : c === ")" ? -1 : 0;
    stop += c === "\\" && text[stop + 1] > " " ? 2 : 1;
  }
  return stop;
}

function titleAndClose(text, i) {
  i = skipBlanks(text, i);
  const open = text[i];
  if (open === '"' || open === "'" || open === "(") {
    const closer = open === "(" ? ")" : open;
    let j = i + 1;
    while (j < text.length && j - i <= MAX_DEST && text[j] !== closer) {
      j += text[j] === "\\" ? 2 : 1;
    }
    if (text[j] !== closer) {
      return -1;
    }
    i = skipBlanks(text, j + 1);
  }
  return text[i] === ")" ? i + 1 : -1;
}

// linkAt parses [label](dest) at text[i] === "[".
function linkAt(text, i) {
  const close = labelEnd(text, i);
  if (close < 0 || text[close + 1] !== "(") {
    return null;
  }
  const d = parseDest(text, close + 2);
  return d && { label: text.slice(i + 1, close), dest: d.dest, end: d.end };
}

function linkNode(link, ctx, depth) {
  const srcMatch = SOURCE_ORIGINAL.exec(link.dest);
  if (srcMatch) {
    return [buildSourceChip(srcMatch[1], link.label, ctx.openSource)];
  }
  const inner = inline(link.label, ctx, depth + 1);
  const href = safeHttps(link.dest);
  if (href) {
    const box = el("span", "extlink");
    const open = el("a", "ext", t("markdown.open_link"));
    open.setAttribute("href", href);
    open.setAttribute("target", "_blank");
    open.setAttribute("rel", "noopener noreferrer");
    open.title = t("markdown.open_in_new_tab", { href });
    box.append(...inner, " ", open);
    return [box];
  }
  const docTarget = ctx.onOpenDocument && parseDocLink(link.dest);
  if (docTarget) {
    return [buildDocLinkChip(inner, docTarget, ctx.onOpenDocument)];
  }
  const noteTarget = ctx.onOpenNote && parseNoteLink(link.dest);
  if (noteTarget) {
    return [buildNoteLinkChip(inner, noteTarget, ctx.onOpenNote)];
  }
  const target = ctx.links.get(link.dest);
  if (target && target.path) {
    const button = el("button", target.exists ? "notelink" : "notelink missing");
    button.type = "button";
    button.title = target.exists ? target.path : t("markdown.missing_note", { path: target.path });
    button.append(...inner);
    button.addEventListener("click", () => ctx.open(target.path));
    return [button];
  }
  return [...inner, el("span", "muted", ` (${link.dest})`)];
}

// inline turns the text of one block into nodes.
function inline(text, ctx, depth) {
  if (depth > MAX_DEPTH) {
    return [document.createTextNode(text)];
  }
  const out = [];
  let buf = "";
  const failed = new Set();
  const flush = () => {
    if (buf) {
      out.push(document.createTextNode(buf));
      buf = "";
    }
  };
  for (let i = 0; i < text.length; ) {
    const step = inlineAt(text, i, ctx, depth, failed);
    if (step.nodes) {
      flush();
      out.push(...step.nodes);
    } else {
      buf += step.text;
    }
    i = step.end;
  }
  flush();
  return out;
}

function imageNodes(link, ctx, depth) {
  if (/^\/media\/[0-9a-f]{32}$/.test(link.dest)) {
    const img = el("img", "note-img");
    img.src = link.dest;
    img.alt = link.label || t("markdown.chart_alt");
    return [img];
  }
  return [...inline(link.label, ctx, depth + 1), el("span", "muted", t("markdown.image_fallback"))];
}

// inlineAt handles the construct at text[i]: nodes for a construct, or plain text to keep.
function inlineAt(text, i, ctx, depth, failed) {
  const c = text[i];
  if (c === "\\" && i + 1 < text.length && /[!-/:-@[-`{-~]/.test(text[i + 1])) {
    return { text: text[i + 1], end: i + 2 };
  }
  if (c === "`") {
    const span = skipCode(text, i, failed);
    return span.inner === null ? { text: "`".repeat(span.n), end: span.end } : { nodes: [el("code", "", span.inner.trim())], end: span.end };
  }
  if (c === "[" || (c === "!" && text[i + 1] === "[")) {
    const at = c === "!" ? i + 1 : i;
    const link = linkAt(text, at);
    if (link) {
      const nodes = c === "!" ? imageNodes(link, ctx, depth) : linkNode(link, ctx, depth);
      return { nodes, end: link.end };
    }
  }
  if (c === "*" || c === "_") {
    const em = emphasis(text, i, ctx, depth);
    if (em) {
      return em;
    }
  }
  return { text: c, end: i + 1 };
}

function emphasis(text, i, ctx, depth) {
  const c = text[i];
  const strong = text[i + 1] === c;
  const mark = c.repeat(strong ? 2 : 1);
  if (c === "_" && /[\p{L}\p{N}]/u.test(text[i - 1] || " ")) {
    return null;
  }
  const from = i + mark.length;
  const close = text.indexOf(mark, from);
  const inner = close > from ? text.slice(from, close) : "";
  if (!inner || /^\s|\s$/.test(inner) || (!strong && inner.includes(c))) {
    return null;
  }
  const node = el(strong ? "strong" : "em");
  node.append(...inline(inner, ctx, depth + 1));
  return { nodes: [node], end: close + mark.length };
}

function isHr(line) {
  const t = line.trim();
  return t.length >= 3 && /^([-*_])(\s*\1)+$/.test(t);
}

function headingOf(line) {
  const m = /^ {0,3}(#{1,6})[ \t]+(\S.*)?$/.exec(line);
  return m && { level: m[1].length, text: (m[2] || "").replace(/[ \t]+#+[ \t]*$/, "").trim() };
}

function startsBlock(line) {
  return FENCE.test(line) || headingOf(line) || isHr(line) || line.startsWith(">") || BULLET.test(line);
}

function fenced(lines, i) {
  const m = FENCE.exec(lines[i]);
  const mark = m[1];
  const lang = lines[i].slice(m[0].length).trim().split(/\s+/)[0] || "";
  const body = [];
  let j = i + 1;
  while (j < lines.length) {
    const t = lines[j].trim();
    if (t.startsWith(mark[0].repeat(mark.length)) && new RegExp(`^[${mark[0]}]+$`).test(t)) {
      break;
    }
    body.push(lines[j]);
    j++;
  }
  const text = body.join("\n");
  const wrap = el("div", "code-block");
  const head = el("div", "code-head");
  head.append(el("span", "code-lang", lang || t("markdown.code_fallback")));
  const copy = el("button", "code-copy", t("common.copy"));
  copy.type = "button";
  copy.addEventListener("click", () => {
    if (!navigator.clipboard || !navigator.clipboard.writeText) {
      return;
    }
    navigator.clipboard.writeText(text).then(() => {
      copy.textContent = t("common.copied");
      clearTimeout(copy._timer);
      copy._timer = setTimeout(() => {
        copy.textContent = t("common.copy");
      }, 1400);
    }).catch(() => null);
  });
  head.append(copy);
  const pre = el("pre");
  const code = el("code");
  code.append(highlightCode(text, lang));
  pre.append(code);
  wrap.append(head, pre);
  return { node: wrap, next: j + 1 };
}

function quote(lines, i, ctx, depth) {
  const body = [];
  let j = i;
  while (j < lines.length && lines[j].startsWith(">")) {
    body.push(lines[j].replace(/^> ?/, ""));
    j++;
  }
  const node = el("blockquote");
  node.append(...blocks(body, ctx, depth + 1));
  return { node, next: j };
}

function paragraph(lines, i, ctx, depth) {
  const parts = [];
  let j = i;
  while (j < lines.length && lines[j].trim() !== "" && (j === i || !startsBlock(lines[j]))) {
    parts.push(lines[j].trim());
    j++;
  }
  const node = el("p");
  node.append(...inline(parts.join(" "), ctx, depth));
  return { node, next: j };
}

// list collects the lines of one list: markers at the list's indent start items, deeper or blank lines belong to the
// item before them.
function list(lines, i, ctx, depth) {
  const first = BULLET.exec(lines[i]);
  const base = first[1].length;
  const ordered = /\d/.test(first[2]);
  const items = [];
  let j = i;
  while (j < lines.length) {
    const m = BULLET.exec(lines[j]);
    if (m && m[1].length === base && /\d/.test(m[2]) === ordered) {
      items.push([lines[j].slice(base).replace(/^(\S+) +/, "")]);
    } else if (items.length && (lines[j].trim() === "" ? continues(lines, j, base) : indentOf(lines[j]) > base)) {
      items[items.length - 1].push(lines[j].slice(Math.min(indentOf(lines[j]), base + 2)));
    } else {
      break;
    }
    j++;
  }
  const node = el(ordered ? "ol" : "ul");
  for (const item of items) {
    const li = el("li");
    li.append(...blocks(item, ctx, depth + 1));
    node.append(li);
  }
  return { node, next: j };
}

function indentOf(line) {
  return line.length - line.trimStart().length;
}

function continues(lines, j, base) {
  const next = lines[j + 1];
  return next !== undefined && next.trim() !== "" && indentOf(next) > base;
}

function blocks(lines, ctx, depth) {
  const out = [];
  if (depth > MAX_DEPTH) {
    const pre = el("p", "", lines.join("\n"));
    return [pre];
  }
  for (let i = 0; i < lines.length; ) {
    const step = blockAt(lines, i, ctx, depth);
    if (step.node) {
      out.push(step.node);
    }
    i = step.next;
  }
  return out;
}

const TABLE_RULE = /^ {0,3}\|?[ \t]*:?-{3,}:?[ \t]*(\|[ \t]*:?-{3,}:?[ \t]*)*\|?[ \t]*$/;
const MAX_ROWS = 200;
const MAX_COLS = 12;

// cells splits a table row at the pipes that are not escaped.
function cells(line) {
  const t = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return t.split(/(?<!\\)\|/).slice(0, MAX_COLS).map((c) => c.replace(/\\\|/g, "|").trim());
}

function isTable(lines, i) {
  return lines[i].includes("|") && i + 1 < lines.length && lines[i + 1].includes("-") && TABLE_RULE.test(lines[i + 1]);
}

// table renders a header row, a rule row and the rows below as a table; the cells are inline text.
function table(lines, i, ctx, depth) {
  const node = el("table");
  const head = el("tr");
  for (const c of cells(lines[i])) {
    const th = el("th");
    th.append(...inline(c, ctx, depth));
    head.append(th);
  }
  const thead = el("thead");
  thead.append(head);
  node.append(thead);
  const body = el("tbody");
  let j = i + 2;
  while (j < lines.length && lines[j].includes("|") && lines[j].trim() !== "" && j - i < MAX_ROWS) {
    const tr = el("tr");
    for (const c of cells(lines[j])) {
      const td = el("td");
      td.append(...inline(c, ctx, depth));
      tr.append(td);
    }
    body.append(tr);
    j++;
  }
  node.append(body);
  return { node, next: j };
}

function blockAt(lines, i, ctx, depth) {
  const line = lines[i];
  if (line.trim() === "") {
    return { next: i + 1 };
  }
  if (FENCE.test(line)) {
    return fenced(lines, i);
  }
  const h = headingOf(line);
  if (h) {
    const node = el(`h${Math.min(h.level + 2, 6)}`);
    node.append(...inline(h.text, ctx, depth));
    return { node, next: i + 1 };
  }
  if (isHr(line)) {
    return { node: el("hr"), next: i + 1 };
  }
  if (isTable(lines, i)) {
    return table(lines, i, ctx, depth);
  }
  if (line.startsWith(">")) {
    return quote(lines, i, ctx, depth);
  }
  if (BULLET.test(line)) {
    return list(lines, i, ctx, depth);
  }
  return paragraph(lines, i, ctx, depth);
}

// renderMarkdown returns a fragment for text. links maps a link destination to {path, exists} for the links that
// name another note; open(path) is called when one is clicked. handlers may provide onOpenDocument, onOpenNote, openSource.
export function renderMarkdown(text, links, open, handlers = {}) {
  const h = typeof handlers === "function" ? { openSource: handlers } : handlers;
  const openSource = h.openSource || ((id, name) => sourcesApi.download(id, name).catch(() => null));
  const frag = document.createDocumentFragment();
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  frag.append(...blocks(lines, { links, open, onOpenDocument: h.onOpenDocument, onOpenNote: h.onOpenNote, openSource }, 0));
  return frag;
}
