// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Monoline SVG lock icons and scope toggle helpers for chats, attachments, and notes (#606, strict CSP, DOM only).

const SVG_NS = "http://www.w3.org/2000/svg";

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
export function applyScopeButton(btn, locked, { labelEl = null, iconClass = "ic ic-sm", sharedTitle, localTitle }) {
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
    labelEl.textContent = locked ? "Local only" : "";
  }
}

// syncScopeButton updates a static scope button in a note, source, or document header.
export function syncScopeButton(btnId, labelId, locked, sharedTitle = "Exclude from shared search") {
  const btn = document.getElementById(btnId);
  if (!btn) {
    return;
  }
  applyScopeButton(btn, locked, {
    labelEl: document.getElementById(labelId),
    sharedTitle,
    localTitle: "Local only: excluded from shared search (click to share)",
  });
}

// scopeActionButton creates the per-message lock toggle button for chat rows.
export function scopeActionButton(initialScope, onToggle) {
  let locked = initialScope === "local";
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "msg-act msg-act-scope";
  const label = document.createElement("span");
  label.className = "msg-act-label";
  btn.append(lockIcon(locked, "ic ic-sm"), label);
  const titles = {
    sharedTitle: "Only use in this chat",
    localTitle: "Local only: excluded from shared search (click to share)",
  };
  applyScopeButton(btn, locked, { labelEl: label, iconClass: "ic ic-sm", ...titles });
  btn.addEventListener("click", async () => {
    const next = locked ? "shared" : "local";
    btn.disabled = true;
    try {
      const ok = await onToggle(next);
      if (ok !== false) {
        locked = next === "local";
        applyScopeButton(btn, locked, { labelEl: label, iconClass: "ic ic-sm", ...titles });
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
  const label = document.createElement("span");
  label.className = "attach-chip-badge";
  btn.append(lockIcon(locked, "ic ic-xs"), label);
  const titles = {
    sharedTitle: "Only use in this chat",
    localTitle: "Local only: restricted to this chat (click to share)",
  };
  applyScopeButton(btn, locked, { labelEl: label, iconClass: "ic ic-xs", ...titles });
  btn.addEventListener("click", async (ev) => {
    ev.stopPropagation();
    const next = locked ? "shared" : "local";
    btn.disabled = true;
    try {
      const ok = await onToggle(next);
      if (ok !== false) {
        locked = next === "local";
        applyScopeButton(btn, locked, { labelEl: label, iconClass: "ic ic-xs", ...titles });
        btn.closest(".attach-chip")?.classList.toggle("is-local", locked);
      }
    } finally {
      btn.disabled = false;
    }
  });
  return btn;
}
