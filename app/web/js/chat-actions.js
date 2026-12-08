// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-message 1-click actions (Copy, Save to notes, Regenerate, Edit) and SVG icon builders (strict CSP, DOM only).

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
  return Promise.reject(new Error("Clipboard unavailable"));
}

// assistantActions returns the quiet action row under an assistant answer.
export function assistantActions(text, { canRegenerate = false, onRegenerate, onSaveNote }) {
  const row = document.createElement("div");
  row.className = "msg-acts";
  row.append(
    actionButton(ICONS.copy, "Copy answer", (_btn, label) => {
      copyText(text).then(() => flashLabel(label, "Copied")).catch(() => null);
    }),
  );
  if (onSaveNote) {
    row.append(
      actionButton(ICONS.note, "Save to notes", async (btn, label) => {
        btn.disabled = true;
        const ok = await onSaveNote(text);
        btn.disabled = false;
        if (ok) {
          flashLabel(label, "Saved", 1800);
        }
      }),
    );
  }
  if (canRegenerate && onRegenerate) {
    row.append(
      actionButton(ICONS.retry, "Regenerate", () => onRegenerate()),
    );
  }
  return row;
}

// userActions returns the quiet Reuse prompt action on the last user message.
export function userActions(text, onEdit) {
  const row = document.createElement("div");
  row.className = "msg-acts msg-acts-user";
  row.append(actionButton(ICONS.edit, "Reuse prompt", () => onEdit(text)));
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
  h.textContent = "What are you working on?";
  const p = document.createElement("p");
  p.className = "welcome-sub";
  const shortcut = isApplePlatform() ? "\u2318K" : "Ctrl K";
  p.textContent = `Attach images, spreadsheets, or audio, or press ${shortcut} to search.`;
  li.append(h, p);
  return li;
}

// saveChatNote persists an assistant answer into Notes, adding a time suffix on name collision.
export async function saveChatNote(notesApi, base, content, onSaved, onError) {
  try {
    await notesApi.create("", base, content);
    onSaved?.();
    return true;
  } catch (err) {
    if (err.status === 409) {
      const stamp = new Date().toISOString().slice(11, 19).replaceAll(":", "");
      try {
        await notesApi.create("", `${base} ${stamp}`, content);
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
