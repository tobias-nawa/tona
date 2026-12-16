// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Recovery after a note save hit a newer version (409 "changed").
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
