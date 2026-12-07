// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// DOM rendering helpers for the Sources tab (strict CSP, textContent only).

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

export function size(bytes) {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${Math.round(bytes / 1024)} KB`;
  }
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

const KINDS = { uploaded: "uploaded", fetched: "fetched", web: "web" };
export const kindName = (kind) => KINDS[kind] || kind;
const KIND_GROUP = { uploaded: "Uploaded", fetched: "Fetched", web: "Web" };

export function day(iso) {
  return new Date(iso).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
}

function row(src, selected, pick) {
  const b = el("button", src.id === selected ? "src on" : "src");
  b.type = "button";
  b.append(el("b", "", src.name), el("span", "", `${size(src.size)} · ${kindName(src.kind)}`));
  b.addEventListener("click", () => pick(src.id));
  return b;
}

// listNodes renders sources with "Forgotten soon" items surfaced first under their own section label.
export function listNodes(sources, selected, pick) {
  const soon = sources.filter((s) => s.forgotten_soon);
  const rest = sources.filter((s) => !s.forgotten_soon);
  const out = [];
  if (soon.length > 0) {
    out.push(el("h3", "grp grp-soon", "Forgotten soon"), ...soon.map((s) => row(s, selected, pick)));
    if (rest.length > 0) {
      out.push(el("h3", "grp", "Everything else"));
    }
  }
  out.push(...rest.map((s) => row(s, selected, pick)));
  return out;
}

const TYPES = {
  pdf: "PDF",
  md: "Markdown",
  markdown: "Markdown",
  txt: "Text",
  jpg: "Image",
  jpeg: "Image",
  png: "Image",
};

export function typeName(name) {
  const ext = name.includes(".") ? name.split(".").pop().toLowerCase() : "";
  return TYPES[ext] || (ext ? ext.toUpperCase() : "File");
}

export function facts(src) {
  const parts = [`${typeName(src.name)}, ${size(src.size)}`];
  if (src.pages > 0) {
    parts.push(`${src.pages} pages`);
  }
  parts.push(src.origin, `added ${day(src.added)}`);
  parts.push(src.has_text ? "text version (.md)" : "original only");
  return parts;
}

export function pathText(src) {
  return `Sources / ${KIND_GROUP[src.kind] || src.kind}`;
}

export function usedNodes(src) {
  if (!src.used_in || src.used_in.length === 0) {
    return [el("span", "muted", "Not used yet.")];
  }
  return src.used_in.map((u) => el("span", "wl", `${u.kind === "chat" ? "Chat" : "Note"}: ${u.title || u.ref}`));
}
