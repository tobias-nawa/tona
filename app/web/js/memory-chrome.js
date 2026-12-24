// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The state panel, the notice, and the status line of the project memory page (#1642).
import { t } from "./i18n.js";

const $ = (id) => document.getElementById(id);

// showState replaces the page body with one plain panel: a title, a text, a small extra line, and an optional action.
export function showState({ title, text = "", extra = "", action = null }) {
  $("mem-body").hidden = true;
  $("mem-adopt").hidden = true;
  $("mem-switch-wrap").hidden = true;
  $("mem-correct").hidden = true;
  $("mem-picker-wrap").hidden = true;
  $("mem-wipe").hidden = true;
  $("mem-sub").textContent = "";
  $("mem-state").hidden = false;
  $("mem-state-title").textContent = title;
  $("mem-state-text").textContent = text;
  $("mem-state-text").hidden = !text;
  $("mem-state-extra").textContent = extra;
  $("mem-state-extra").hidden = !extra;
  const btn = $("mem-state-action");
  btn.hidden = !action;
  btn.textContent = action ? action.label : "";
  btn.onclick = action ? action.run : null;
}

export function hideState() {
  $("mem-state").hidden = true;
}

export function showError(text) {
  const node = $("mem-error");
  node.textContent = text;
  node.hidden = !text;
}

export function showMsg(text, withUndo = false) {
  $("mem-msg-text").textContent = text;
  $("mem-undo").hidden = !withUndo;
}

// reasonText says in plain words why an entry was not saved.
export function reasonText(reason) {
  const known = { secret: "memory.refused_secret", too_long: "memory.refused_too_long", empty: "memory.refused_empty" };
  return t(known[reason] || "memory.refused_other");
}
