// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unified pane-scoped file dropzone overlay (flicker-free dragDepth ref-counting) and Note source chip builder.
import { sourcesApi } from "./api.js";
import { t } from "./i18n.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function makeSvg(cls, paths) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", cls);
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  for (const [tag, attrs] of paths) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, v);
    }
    svg.append(node);
  }
  return svg;
}

function hasFileTransfer(dt) {
  return Boolean(dt && Array.from(dt.types || []).includes("Files"));
}

function resolveText(v) {
  return typeof v === "function" ? String(v() || "") : String(v || "");
}

function buildOverlayNode(compact) {
  const overlay = document.createElement("div");
  overlay.className = compact ? "drop-overlay compact" : "drop-overlay";
  overlay.setAttribute("aria-hidden", "true");
  const card = document.createElement("div");
  card.className = "drop-card";
  const iconWrap = document.createElement("div");
  iconWrap.className = "drop-icon-wrap";
  iconWrap.append(
    makeSvg("drop-icon", [
      ["path", { d: "M12 15V4" }],
      ["path", { d: "m8 8 4-4 4 4" }],
      ["path", { d: "M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" }],
    ]),
  );
  const titleEl = document.createElement("div");
  titleEl.className = "drop-title";
  const subEl = document.createElement("div");
  subEl.className = "drop-sub";
  card.append(iconWrap, titleEl, subEl);
  overlay.append(card);
  return { overlay, titleEl, subEl };
}

function bindDropEvents(target, st) {
  target.addEventListener("dragenter", (ev) => {
    if (!hasFileTransfer(ev.dataTransfer) || !st.canDrop()) {
      return;
    }
    ev.preventDefault();
    st.depth++;
    st.setActive(true);
  });
  target.addEventListener("dragover", (ev) => {
    if (!hasFileTransfer(ev.dataTransfer) || !st.canDrop()) {
      return;
    }
    ev.preventDefault();
    if (ev.dataTransfer) {
      ev.dataTransfer.dropEffect = "copy";
    }
    if (st.depth === 0) {
      st.depth = 1;
    }
    st.setActive(true);
  });
  target.addEventListener("dragleave", (ev) => {
    if (!hasFileTransfer(ev.dataTransfer)) {
      return;
    }
    ev.preventDefault();
    st.depth = Math.max(0, st.depth - 1);
    if (st.depth === 0) {
      st.setActive(false);
    }
  });
  target.addEventListener("drop", (ev) => {
    if (!hasFileTransfer(ev.dataTransfer)) {
      return;
    }
    ev.preventDefault();
    ev.stopPropagation();
    const files = [...(ev.dataTransfer?.files || [])];
    st.reset();
    if (files.length > 0 && st.canDrop()) {
      st.onDrop?.(files);
    }
  });
}

// attachDropZone adds a flicker-free full-pane drop overlay to target with dragDepth ref-counting.
export function attachDropZone(target, opts) {
  if (!target) {
    return null;
  }
  const { title, subtitle = "", compact = false, canDrop = () => true, onDrop, onActiveChange } = opts;
  target.classList.add("drop-target");
  const { overlay, titleEl, subEl } = buildOverlayNode(compact);
  target.append(overlay);

  const st = {
    depth: 0,
    active: false,
    canDrop,
    onDrop,
    setActive(next) {
      if (next) {
        titleEl.textContent = resolveText(title);
        const sub = resolveText(subtitle);
        subEl.textContent = sub;
        subEl.hidden = !sub;
      }
      if (this.active === next) {
        return;
      }
      this.active = next;
      target.classList.toggle("is-dropping", next);
      onActiveChange?.(next);
    },
    reset() {
      this.depth = 0;
      this.setActive(false);
    },
  };

  bindDropEvents(target, st);
  window.addEventListener("dragend", () => st.reset());
  window.addEventListener("blur", () => st.reset());
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && st.active) {
      st.reset();
    }
  });
  return { reset: () => st.reset() };
}

// buildSourceChip renders a clickable source attachment chip inside rendered Markdown (strict CSP, DOM only).
export function buildSourceChip(id, label, onSource) {
  const cleanLabel = (label || "").trim() || t("drop.attached_file");
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "source-chip";
  btn.dataset.sourceId = id;
  btn.title = t("attach.download_name", { name: cleanLabel });
  btn.setAttribute("aria-label", t("drop.download_attached_aria", { name: cleanLabel }));
  btn.append(
    makeSvg("ic", [
      ["path", { d: "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" }],
      ["path", { d: "M14 2v6h6" }],
      ["path", { d: "M8 13h8M8 17h5" }],
    ]),
  );
  const name = document.createElement("span");
  name.className = "source-chip-name";
  name.textContent = cleanLabel;
  btn.append(
    name,
    makeSvg("ic source-chip-dl", [
      ["path", { d: "M12 4v11" }],
      ["path", { d: "m8 11 4 4 4-4" }],
      ["path", { d: "M5 19h14" }],
    ]),
  );
  btn.addEventListener("click", () => onSource?.(id, cleanLabel));
  return btn;
}

// appendSourceMarkdown appends a portable source link into unsaved Markdown text (matches notes.AppendSourceLink).
export function appendSourceMarkdown(text, name, id) {
  const dest = sourcesApi.originalUrl(id);
  if (text.includes(dest)) {
    return text;
  }
  const safe = (name || "attachment").replace(/[[\]\r\n]/g, " ").trim() || "attachment";
  const bullet = `- [${safe}](${dest})`;
  const trimmed = text.replace(/[\r\n]+$/, "");
  if (!trimmed) {
    return `## Attachments\n\n${bullet}\n`;
  }
  const headings = trimmed.split("\n").map((l) => l.trim()).filter((l) => l.startsWith("## "));
  if (headings.length > 0 && headings[headings.length - 1] === "## Attachments") {
    const sep = trimmed.endsWith("## Attachments") ? "\n\n" : "\n";
    return `${trimmed}${sep}${bullet}\n`;
  }
  return `${trimmed}\n\n## Attachments\n\n${bullet}\n`;
}

async function attachSingleFileToNote(file, targetPath, ctx, isCurrent) {
  if (!isCurrent()) return false;
  ctx.setStatus(t("drop.attaching", { name: file.name }));
  const src = await ctx.uploadSource(file);
  if (!isCurrent()) return false;
  if (ctx.isDirtyEdit()) {
    ctx.appendEditor(appendSourceMarkdown(ctx.getEditor(), src.name || file.name, src.id));
    return true;
  }
  const updated = await ctx.attachSource(targetPath, src.id);
  if (!isCurrent()) return false;
  ctx.onAttached(updated);
  return true;
}

// attachFilesToNote uploads dropped files to Sources and links each to the open note (preserving unsaved edits).
export async function attachFilesToNote(files, ctx) {
  const audio = files.find((f) => ctx.isAudio(f));
  if (audio && ctx.onAudio) {
    ctx.onAudio(audio);
    files = files.filter((f) => f !== audio);
    if (files.length === 0) return;
  }
  const page = ctx.getPage();
  if (!page) {
    ctx.notice(t("drop.open_page_first"));
    return;
  }
  const targetPath = page.path;
  const isCurrent = () => (ctx.isCurrent ? ctx.isCurrent() : ctx.getPage()?.path === targetPath);
  try {
    ctx.notice("");
    for (const file of files) {
      if (!(await attachSingleFileToNote(file, targetPath, ctx, isCurrent))) return;
    }
    if (isCurrent() && !ctx.isDirtyEdit()) {
      ctx.setStatus(t(files.length === 1 ? "drop.attached_one" : "drop.attached_other", { count: files.length }));
    }
  } catch (err) {
    if (isCurrent()) ctx.fail(err);
  }
}
