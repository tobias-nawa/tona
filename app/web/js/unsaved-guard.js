// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unsaved-note guard: asks before section navigation and warns on reload or tab close.

// Settings returns to the open note with its draft (ShellChrome.restoreView), so it needs no question.
const KEEPS_DRAFT = new Set(["notes", "settings"]);

// leaveGuard returns the router hook: leaving the notes section with unsaved text asks save/discard/cancel.
export function leaveGuard(notes) {
  return async (target, fromSection) => {
    if (fromSection !== "notes" || KEEPS_DRAFT.has(target.section) || !notes.dirty) return true;
    return notes.settle();
  };
}

// warnOnUnload makes the browser ask before reload or close while the note has unsaved text.
export function warnOnUnload(notes) {
  window.addEventListener("beforeunload", (ev) => {
    if (!notes.dirty) return;
    ev.preventDefault();
    ev.returnValue = "";
  });
}
