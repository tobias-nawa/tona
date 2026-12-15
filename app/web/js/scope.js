// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Monoline SVG lock icons and scope toggle helpers for chats, attachments, and notes (#606, strict CSP, DOM only).
import { t } from "./i18n.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const SCOPE_KEYS = {
  chat: ["scope.chat_only", "scope.chat_remember", "scope.chat_remembered"],
  note: ["scope.note_only", "scope.note_remember", "scope.note_remembered"],
  document: ["scope.document_only", "scope.document_remember", "scope.document_remembered"],
  source: ["scope.source_only", "scope.source_remember", "scope.source_remembered"],
};

function scopeTexts(noun = "document") {
  const [onlyKey, remKey, doneKey] = SCOPE_KEYS[noun] || SCOPE_KEYS.document;
  return { activeLabel: t(onlyKey), sharedTitle: t(remKey), localTitle: t(doneKey) };
}

// lockIcon builds a 1.5px monoline padlock SVG (closed when locked, open shackle when shared).
export function lockIcon(locked, cls = "ic ic-sm") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", cls);
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const rect = document.createElementNS(SVG_NS, "rect");
  rect.setAttribute("x", "5");
  rect.setAttribute("y", "11");
  rect.setAttribute("width", "14");
  rect.setAttribute("height", "10");
  rect.setAttribute("rx", "2");
  const shackle = document.createElementNS(SVG_NS, "path");
  shackle.setAttribute("d", locked ? "M8 11V7a4 4 0 0 1 8 0v4" : "M8 11V7a4 4 0 0 1 7.6-1.7");
  svg.append(rect, shackle);
  return svg;
}

// applyScopeButton updates icon, aria-pressed, title, and optional status label on a lock toggle button.
export function applyScopeButton(btn, locked, opts = {}) {
  const { labelEl = null, iconClass = "ic ic-sm", sharedTitle, localTitle, activeLabel = t("scope.chat_only") } = opts;
  btn.setAttribute("aria-pressed", String(locked));
  const title = locked ? localTitle : sharedTitle;
  btn.title = title;
  btn.setAttribute("aria-label", title);
  const oldIcon = btn.querySelector("svg");
  const nextIcon = lockIcon(locked, iconClass);
  if (oldIcon) {
    oldIcon.replaceWith(nextIcon);
  } else {
    btn.prepend(nextIcon);
  }
  if (labelEl) {
    labelEl.textContent = locked ? activeLabel : "";
  }
}

// syncScopeButton updates a static scope button in a note, source, or document header.
export function syncScopeButton(btnId, labelId, locked, noun = "document") {
  const btn = document.getElementById(btnId);
  if (!btn) {
    return;
  }
  applyScopeButton(btn, locked, { labelEl: document.getElementById(labelId), ...scopeTexts(noun) });
}

// scopeActionButton creates the per-message lock toggle button for chat rows.
export function scopeActionButton(initialScope, onToggle) {
  let locked = initialScope === "local";
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "msg-act msg-act-scope";
  btn.dataset.desktopOnly = ""; // PATCH .../scope is desktop-only
  const label = document.createElement("span");
  label.className = "msg-act-label";
  btn.append(lockIcon(locked, "ic ic-sm"), label);
  applyScopeButton(btn, locked, { labelEl: label, iconClass: "ic ic-sm", ...scopeTexts("chat") });
  btn.addEventListener("click", async () => {
    const next = locked ? "shared" : "local";
    btn.disabled = true;
    try {
      const ok = await onToggle(next);
      if (ok !== false) {
        locked = next === "local";
        applyScopeButton(btn, locked, { labelEl: label, iconClass: "ic ic-sm", ...scopeTexts("chat") });
        btn.closest("li.msg")?.classList.toggle("is-local", locked);
      }
    } finally {
      btn.disabled = false;
    }
  });
  return btn;
}

// attachScopeButton creates the compact lock toggle inside a composer or sent attachment chip.
export function attachScopeButton(initialScope, onToggle) {
  let locked = initialScope === "local";
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "attach-scope";
  btn.dataset.desktopOnly = "";
  const label = document.createElement("span");
  label.className = "attach-chip-badge";
  btn.append(lockIcon(locked, "ic ic-xs"), label);
  applyScopeButton(btn, locked, { labelEl: label, iconClass: "ic ic-xs", ...scopeTexts("chat") });
  btn.addEventListener("click", async (ev) => {
    ev.stopPropagation();
    const next = locked ? "shared" : "local";
    btn.disabled = true;
    try {
      const ok = await onToggle(next);
      if (ok !== false) {
        locked = next === "local";
        applyScopeButton(btn, locked, { labelEl: label, iconClass: "ic ic-xs", ...scopeTexts("chat") });
        btn.closest(".attach-chip")?.classList.toggle("is-local", locked);
      }
    } finally {
      btn.disabled = false;
    }
  });
  return btn;
}
