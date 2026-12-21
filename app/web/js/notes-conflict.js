// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Recovery after a note save hit a newer version (409 "changed"), and the notes errors in the interface language.
import { notesApi as api } from "./api.js";
import { t } from "./i18n.js";

// adoptChangedRev takes the newer rev and keeps the typed text, so the next save overwrites on purpose.
export async function adoptChangedRev(notes, path, loadSeq, editor) {
  try {
    const fresh = await api.page(path);
    if (loadSeq !== notes.loadSeq || !notes.page || notes.page.path !== path) return;
    notes.page = fresh;
    notes.dirty = editor.value !== fresh.text;
    notes.notice(t("notes.changed_elsewhere"));
    notes.mode();
  } catch (err) {
    notes.fail(err);
  }
}

const NOTE_ERROR_KEYS = {
  exists: "notes.err_exists", not_found: "notes.err_not_found", changed: "notes.err_changed",
  conflict: "notes.err_conflict", too_large: "notes.err_too_large", invalid: "notes.err_invalid",
  unsafe: "notes.err_unsafe", store: "notes.err_store",
};

// noteErrorText prefers the localized text of a known server code over the server's English message.
export function noteErrorText(err) {
  if (err?.code === "has_children") {
    const count = Number(err.data?.count) || 0;
    return t(count === 1 ? "notes.err_has_children_one" : "notes.err_has_children_other", { count });
  }
  const key = NOTE_ERROR_KEYS[err?.code];
  return key ? t(key) : err?.message || String(err);
}
