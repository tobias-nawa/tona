// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The questions of the notes screen, as promises. They are dialogs in the page, never confirm() or prompt().
import { parentOptions } from "./notes-view.js";

const $ = (id) => document.getElementById(id);

// choose shows a dialog and resolves with the value of the button that was pressed, or null when it was closed.
export function choose(dialog, choices) {
  return new Promise((resolve) => {
    const ctl = new AbortController();
    let answer = null;
    for (const [id, value] of Object.entries(choices)) {
      $(id).addEventListener("click", () => {
        answer = value;
        dialog.close();
      }, { signal: ctl.signal });
    }
    dialog.addEventListener("close", () => {
      ctl.abort();
      resolve(answer);
    }, { once: true });
    dialog.showModal();
  });
}

export function confirmDelete(text) {
  $("note-delete-text").textContent = text;
  return choose($("note-delete-dialog"), { "note-delete-confirm": true, "note-delete-cancel": false });
}

// askDirty resolves "save", "discard" or null (stay).
export function askDirty() {
  return choose($("note-dirty-dialog"), {
    "note-dirty-save": "save",
    "note-dirty-discard": "discard",
    "note-dirty-cancel": null,
  });
}

// askName asks for a name, a parent page or both: opts {title, button, name (value or null), parents (tree) or null,
// skip, selected}. It resolves {name, parent} or null.
export function askName(opts) {
  const dialog = $("note-name-dialog");
  const form = $("note-name-form");
  $("note-name-title").textContent = opts.title;
  $("note-name-ok").textContent = opts.button;
  $("note-name-row").hidden = opts.name === null;
  $("note-name-input").required = opts.name !== null;
  $("note-name-input").value = opts.name || "";
  $("note-parent-row").hidden = !opts.parents;
  if (opts.parents) {
    parentOptions($("note-parent"), opts.parents, opts.skip, opts.selected);
  }
  return new Promise((resolve) => {
    const ctl = new AbortController();
    let answer = null;
    form.addEventListener("submit", (ev) => {
      ev.preventDefault();
      answer = { name: $("note-name-input").value.trim(), parent: $("note-parent").value };
      dialog.close();
    }, { signal: ctl.signal });
    $("note-name-cancel").addEventListener("click", () => dialog.close(), { signal: ctl.signal });
    dialog.addEventListener("close", () => {
      ctl.abort();
      resolve(answer);
    }, { once: true });
    dialog.showModal();
    $("note-name-input").focus();
  });
}
