// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// DOM rendering helpers for the Sources tab (strict CSP, textContent only).
import { pushAll } from "./dom-append.js";
import { formatDate, t } from "./i18n.js";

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

const KIND_KEYS = { uploaded: "sources.kind_uploaded", fetched: "sources.kind_fetched", web: "sources.kind_web" };
export const kindName = (kind) => (KIND_KEYS[kind] ? t(KIND_KEYS[kind], null, kind) : kind);
const KIND_GROUP_KEYS = { uploaded: "sources.uploaded", fetched: "sources.fetched", web: "sources.web" };

export function day(iso) {
  return formatDate(iso);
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
    out.push(el("h3", "grp grp-soon", t("sources.forgotten_soon", null, "Forgotten soon")));
    pushAll(out, soon.map((s) => row(s, selected, pick)));
    if (rest.length > 0) {
      out.push(el("h3", "grp", t("sources.everything_else", null, "Everything else")));
    }
  }
  pushAll(out, rest.map((s) => row(s, selected, pick)));
  return out;
}

const TYPES = {
  pdf: "PDF",
  md: "Markdown",
  markdown: "Markdown",
  txt: "Text",
};
const IMAGE_EXTS = new Set(["jpg", "jpeg", "png"]);

export function typeName(name) {
  const ext = name.includes(".") ? name.split(".").pop().toLowerCase() : "";
  if (IMAGE_EXTS.has(ext)) {
    return t("sources.type_image", null, "Image");
  }
  return TYPES[ext] || (ext ? ext.toUpperCase() : t("sources.type_file", null, "File"));
}

export function facts(src) {
  const parts = [`${typeName(src.name)}, ${size(src.size)}`];
  if (src.pages > 0) {
    parts.push(t("sources.pages_count", { count: src.pages }, `${src.pages} pages`));
  }
  parts.push(src.origin, t("sources.added_on", { date: day(src.added) }, `added ${day(src.added)}`));
  parts.push(src.has_text ? t("sources.has_text", null, "text version (.md)") : t("sources.original_only", null, "original only"));
  return parts;
}

export function pathText(src) {
  const grp = KIND_GROUP_KEYS[src.kind] ? t(KIND_GROUP_KEYS[src.kind], null, src.kind) : src.kind;
  return `${t("nav.sources", null, "Sources")} / ${grp}`;
}

export function usedNodes(src) {
  if (!src.used_in || src.used_in.length === 0) {
    return [el("span", "muted", t("sources.not_used", null, "Not used yet."))];
  }
  return src.used_in.map((u) => {
    const title = u.title || u.ref;
    const text = u.kind === "chat"
      ? t("sources.used_chat", { title }, `Chat: ${title}`)
      : t("sources.used_note", { title }, `Note: ${title}`);
    return el("span", "wl", text);
  });
}
