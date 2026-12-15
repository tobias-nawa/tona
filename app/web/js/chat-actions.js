// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-message 1-click actions (Copy, Save to notes, Regenerate, Edit, Scope lock) and SVG icon builders (strict CSP, DOM only).
import { t } from "./i18n.js";
import { scopeActionButton } from "./scope.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function svgIcon(paths, cls = "ic ic-sm") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", cls);
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  for (const spec of paths) {
    const node = document.createElementNS(SVG_NS, spec.tag);
    for (const [k, v] of Object.entries(spec.attrs)) {
      node.setAttribute(k, v);
    }
    svg.append(node);
  }
  return svg;
}

const ICONS = {
  copy: () => svgIcon([
    { tag: "rect", attrs: { x: "9", y: "9", width: "13", height: "13", rx: "2" } },
    { tag: "path", attrs: { d: "M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" } },
  ]),
  note: () => svgIcon([
    { tag: "path", attrs: { d: "M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z" } },
  ]),
  retry: () => svgIcon([
    { tag: "path", attrs: { d: "M3 12a9 9 0 1 0 3-6.7L3 8" } },
    { tag: "path", attrs: { d: "M3 3v5h5" } },
  ]),
  edit: () => svgIcon([
    { tag: "path", attrs: { d: "M17 3a2.83 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z" } },
  ]),
  canvas: () => svgIcon([
    { tag: "path", attrs: { d: "M5 12h14" } },
    { tag: "path", attrs: { d: "m12 5 7 7-7 7" } },
  ]),
};

function actionButton(icon, label, onClick) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "msg-act";
  btn.title = label;
  btn.setAttribute("aria-label", label);
  const text = document.createElement("span");
  text.className = "msg-act-label";
  btn.append(icon(), text);
  btn.addEventListener("click", () => onClick(btn, text));
  return btn;
}

export function flashLabel(node, text, ms = 1400) {
  node.textContent = text;
  clearTimeout(node._flashTimer);
  node._flashTimer = setTimeout(() => {
    node.textContent = "";
  }, ms);
}

export function copyText(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    return navigator.clipboard.writeText(text);
  }
  return Promise.reject(new Error(t("common.clipboard_unavailable", null, "Clipboard unavailable")));
}

// assistantActions returns the quiet action row under an assistant answer.
export function assistantActions(text, opts = {}) {
  const { canRegenerate = false, onRegenerate, onSaveNote, onSendCanvas, scope = "", onToggleScope } = opts;
  const row = document.createElement("div");
  row.className = "msg-acts";
  row.append(
    actionButton(ICONS.copy, t("chat.copy_answer", null, "Copy answer"), (_btn, label) => {
      copyText(text).then(() => flashLabel(label, t("common.copied", null, "Copied"))).catch(() => null);
    }),
  );
  if (onSaveNote) {
    row.append(
      actionButton(ICONS.note, t("chat.save_to_notes", null, "Save to notes"), async (btn, label) => {
        btn.disabled = true;
        const isLocal = Boolean(btn.closest("li.msg")?.classList.contains("is-local")) || scope === "local";
        const ok = await onSaveNote(text, { local: isLocal });
        btn.disabled = false;
        if (ok) {
          flashLabel(label, t("common.saved", null, "Saved"), 1800);
        }
      }),
    );
  }
  if (canRegenerate && onRegenerate) {
    const retryBtn = actionButton(ICONS.retry, t("chat.regenerate", null, "Regenerate"), () => onRegenerate());
    retryBtn.dataset.action = "regenerate";
    row.append(retryBtn);
  }
  if (onToggleScope) {
    row.append(scopeActionButton(scope, onToggleScope));
  }
  if (onSendCanvas) {
    const btn = actionButton(ICONS.canvas, t("chat.send_to_canvas", null, "Send to canvas"), async (b, label) => {
      b.disabled = true;
      const isLocal = Boolean(b.closest("li.msg")?.classList.contains("is-local")) || scope === "local";
      const ok = await onSendCanvas(text, { local: isLocal });
      b.disabled = false;
      if (ok) {
        b.classList.add("is-flashing");
        flashLabel(label, t("chat.sent_to_canvas", null, "Sent to canvas"), 1800);
        clearTimeout(b._canvasFlash);
        b._canvasFlash = setTimeout(() => b.classList.remove("is-flashing"), 1850);
      }
    });
    btn.classList.add("msg-act-canvas");
    row.append(btn);
  }
  return row;
}

// userActions returns the quiet action row on a user message (lock toggle on every row, Reuse prompt on last).
export function userActions(text, onEdit, opts = {}) {
  const row = document.createElement("div");
  row.className = "msg-acts msg-acts-user";
  if (opts.onToggleScope) {
    row.append(scopeActionButton(opts.scope || "", opts.onToggleScope));
  }
  if (onEdit) {
    const editBtn = actionButton(ICONS.edit, t("chat.reuse_prompt", null, "Reuse prompt"), () => onEdit(text));
    editBtn.dataset.action = "reuse";
    row.append(editBtn);
  }
  return row;
}

export function isApplePlatform() {
  const plat = navigator.userAgentData?.platform || navigator.platform || "";
  return /Mac|iPhone|iPad|iPod/i.test(plat);
}

// welcomeScreen renders the crisp centered start screen for an empty new chat.
export function welcomeScreen() {
  const li = document.createElement("li");
  li.className = "welcome";
  const h = document.createElement("h3");
  h.className = "welcome-title";
  h.textContent = t("chat.welcome_title", null, "What are you working on?");
  const p = document.createElement("p");
  p.className = "welcome-sub";
  const shortcut = isApplePlatform() ? "\u2318K" : "Ctrl K";
  p.textContent = t(
    "chat.welcome_sub",
    { shortcut },
    `Attach PDFs, images, spreadsheets, or audio, or press ${shortcut} to search.`,
  );
  li.append(h, p);
  return li;
}

// canvasTitleFrom derives a short widget title from the first heading or sentence of an assistant message.
export function canvasTitleFrom(content) {
  const lines = String(content || "").replace(/\r\n?/g, "\n").split("\n");
  let first = "";
  let inFence = false;
  for (const raw of lines) {
    const line = raw.trim();
    if (/^(`{3,}|~{3,})/.test(line)) {
      inFence = !inFence;
      continue;
    }
    if (inFence || !line) {
      continue;
    }
    const h = /^#{1,6}\s+(.+?)\s*#*$/.exec(line);
    if (h) {
      first = h[1];
      break;
    }
    if (!first) {
      first = line;
    }
  }
  const clean = first
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/^[-*+>\d.)\s]+/, "")
    .replace(/[`*_~#]/g, "")
    .replace(/\s+/g, " ")
    .trim();
  const sentence = clean.split(/(?<=[.!?])\s+/)[0] || clean;
  const clipped = sentence.length > 56 ? `${sentence.slice(0, 55).trimEnd()}…` : sentence;
  return clipped || t("chat.default_note_name", null, "Chat note");
}

// sendChatToCanvas creates a new Canvas text widget from an assistant reply without an extra LLM call.
export async function sendChatToCanvas(canvasApi, ensureChat, content, onSent, onError, opts = {}) {
  try {
    const chatId = await ensureChat();
    if (!chatId) {
      return false;
    }
    const title = canvasTitleFrom(content);
    const widgetContent = opts?.local ? { text: content, local: true } : { text: content };
    await canvasApi.add(chatId, { type: "text", title, content: widgetContent, after: "" });
    await onSent?.();
    return true;
  } catch (err) {
    onError?.(err.message || String(err));
    return false;
  }
}

// saveChatNote persists an assistant answer into Notes, adding a time suffix on name collision.
export async function saveChatNote(notesApi, base, content, onSaved, onError, opts = {}) {
  const scope = opts?.local ? "local" : "";
  try {
    await notesApi.create("", base, content, scope);
    onSaved?.();
    return true;
  } catch (err) {
    if (err.status === 409) {
      const stamp = new Date().toISOString().slice(11, 19).replaceAll(":", "");
      try {
        await notesApi.create("", `${base} ${stamp}`, content, scope);
        onSaved?.();
        return true;
      } catch (err2) {
        onError(err2.message);
        return false;
      }
    }
    onError(err.message);
    return false;
  }
}
