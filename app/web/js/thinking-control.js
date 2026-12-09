// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// 4-level thinking effort selector (Off / Low / Medium / High) inside the chat composer footer.
import { onLocaleChange, t } from "./i18n.js";

const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";

export const STORAGE_KEY = "tona_thinking_effort";
export const DEFAULT_EFFORT = "none";

export const EFFORT_LEVELS = [
  { id: "none", labelKey: "chat.thinking_off", descKey: "chat.thinking_off_desc", label: "Off", desc: "Instant replies, no thinking" },
  { id: "low", labelKey: "chat.thinking_low", descKey: "chat.thinking_low_desc", label: "Low", desc: "Brief reasoning for quick checks" },
  { id: "medium", labelKey: "chat.thinking_medium", descKey: "chat.thinking_medium_desc", label: "Medium", desc: "Balanced reasoning for daily work" },
  { id: "high", labelKey: "chat.thinking_high", descKey: "chat.thinking_high_desc", label: "High", desc: "Deep reasoning for complex work" },
];

const VALID_IDS = new Set(EFFORT_LEVELS.map((lvl) => lvl.id));

export function normalizeEffort(raw) {
  const s = String(raw || "").trim().toLowerCase();
  if (s === "off") {
    return "none";
  }
  return VALID_IDS.has(s) ? s : DEFAULT_EFFORT;
}

function loadStoredEffort() {
  try {
    return normalizeEffort(localStorage.getItem(STORAGE_KEY));
  } catch {
    return DEFAULT_EFFORT;
  }
}

function saveStoredEffort(effort) {
  try {
    localStorage.setItem(STORAGE_KEY, effort);
  } catch {
    // Private browsing or disabled storage keeps the in-memory selection.
  }
}

function checkIcon() {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "ic ic-sm ic-teal");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", "M20 6 9 17l-5-5");
  svg.append(path);
  return svg;
}

function optionNode(lvl, selected, onPick) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "think-opt";
  btn.dataset.effort = lvl.id;
  btn.setAttribute("role", "option");
  btn.setAttribute("aria-selected", String(selected));
  const copy = document.createElement("span");
  copy.className = "think-opt-copy";
  const name = document.createElement("span");
  name.className = "think-opt-name";
  name.textContent = t(lvl.labelKey, null, lvl.label);
  const desc = document.createElement("span");
  desc.className = "think-opt-desc";
  desc.textContent = t(lvl.descKey, null, lvl.desc);
  copy.append(name, desc);
  const check = document.createElement("span");
  check.className = "think-opt-check";
  if (selected) {
    check.append(checkIcon());
  }
  btn.append(copy, check);
  btn.addEventListener("click", () => onPick(lvl.id));
  return btn;
}

export class ThinkingControl {
  constructor() {
    this.btn = $("think-btn");
    this.label = $("think-label");
    this.menu = $("think-menu");
    this.effort = loadStoredEffort();
    if (!this.btn || !this.label || !this.menu) {
      return;
    }
    this.wire();
    this.paint();
    onLocaleChange(() => this.paint());
  }

  value() {
    return this.effort;
  }

  set(raw) {
    const next = normalizeEffort(raw);
    this.effort = next;
    saveStoredEffort(next);
    this.paint();
  }

  wire() {
    this.btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      this.toggle();
    });
    this.btn.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowUp" || ev.key === "ArrowDown") {
        ev.preventDefault();
        this.openAndFocus();
      }
    });
    this.menu.addEventListener("keydown", (ev) => this.onMenuKey(ev));
    document.addEventListener("click", (ev) => {
      if (!this.menu.hidden && !this.menu.contains(ev.target) && !this.btn.contains(ev.target)) {
        this.close();
      }
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !this.menu.hidden) {
        ev.preventDefault();
        this.close();
        this.btn.focus();
      }
    });
  }

  onMenuKey(ev) {
    const opts = [...this.menu.querySelectorAll(".think-opt")];
    const idx = opts.indexOf(document.activeElement);
    if (ev.key === "ArrowDown") {
      ev.preventDefault();
      opts[(idx + 1 + opts.length) % opts.length]?.focus();
    } else if (ev.key === "ArrowUp") {
      ev.preventDefault();
      opts[(idx - 1 + opts.length) % opts.length]?.focus();
    } else if (ev.key === "Home") {
      ev.preventDefault();
      opts[0]?.focus();
    } else if (ev.key === "End") {
      ev.preventDefault();
      opts[opts.length - 1]?.focus();
    }
  }

  paint() {
    const cur = EFFORT_LEVELS.find((l) => l.id === this.effort) || EFFORT_LEVELS[0];
    const lbl = t(cur.labelKey, null, cur.label);
    const aria = t("chat.thinking_label", { level: lbl }, `Thinking effort: ${lbl}`);
    this.label.textContent = lbl;
    this.btn.dataset.effort = cur.id;
    this.btn.setAttribute("aria-label", aria);
    this.btn.title = aria;
    const nodes = EFFORT_LEVELS.map((lvl) =>
      optionNode(lvl, lvl.id === cur.id, (id) => {
        this.set(id);
        this.close();
        this.btn.focus();
      }),
    );
    this.menu.replaceChildren(...nodes);
  }

  toggle() {
    if (this.menu.hidden) {
      this.openAndFocus();
    } else {
      this.close();
    }
  }

  openAndFocus() {
    this.menu.hidden = false;
    this.btn.setAttribute("aria-expanded", "true");
    const sel = this.menu.querySelector('.think-opt[aria-selected="true"]') || this.menu.querySelector(".think-opt");
    sel?.focus();
  }

  close() {
    this.menu.hidden = true;
    this.btn.setAttribute("aria-expanded", "false");
  }
}
