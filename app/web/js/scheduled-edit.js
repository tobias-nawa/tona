// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The edit dialog of a scheduled entry: stays open with its edits when a save fails, and blocks Save while a typed
// schedule does not parse.
import { scheduledApi } from "./api.js";
import { t } from "./i18n.js";

const $ = (id) => document.getElementById(id);

export class ScheduledEditDialog {
  constructor(view) {
    this.view = view; // the Scheduled view: parse preview helpers, refresh and notice
    this.id = "";
    this.whenOk = true;
    this.timer = null;
  }

  wire() {
    const when = $("sched-edit-when");
    when.addEventListener("input", () => {
      clearTimeout(this.timer);
      const preview = $("sched-edit-preview");
      this.view.nextParseSeq(preview);
      const val = when.value.trim();
      this.whenOk = !val;
      this.syncSave();
      if (!val) {
        this.view.showPreview(preview, "", false);
        return;
      }
      this.timer = setTimeout(() => this.view.parseInto(val, preview, (ok) => {
        this.whenOk = ok;
        this.syncSave();
      }), 180);
    });
    $("sched-edit-cancel").addEventListener("click", () => $("sched-edit-dialog").close());
    $("sched-edit-delete").addEventListener("click", () => this.remove());
    $("sched-edit-form").addEventListener("submit", (ev) => this.submit(ev));
  }

  // A blank "when" keeps the current schedule; a typed one must parse, as in quick-add.
  syncSave() {
    $("sched-edit-save").disabled = !this.whenOk;
  }

  showError(msg) {
    const n = $("sched-edit-error");
    n.textContent = msg;
    n.hidden = !msg;
  }

  open(item) {
    clearTimeout(this.timer);
    this.view.nextParseSeq($("sched-edit-preview"));
    this.id = item.id;
    $("sched-edit-name").value = item.title;
    $("sched-edit-details").value = item.details || "";
    $("sched-edit-when").value = "";
    $("sched-edit-policy").value = item.missed_policy || "catch_up";
    this.view.showPreview($("sched-edit-preview"), "", false);
    this.whenOk = true;
    this.syncSave();
    this.showError("");
    $("sched-edit-dialog").showModal();
  }

  async submit(ev) {
    ev.preventDefault();
    const body = {
      title: $("sched-edit-name").value.trim(),
      details: $("sched-edit-details").value.trim(),
      missed_policy: $("sched-edit-policy").value,
    };
    const when = $("sched-edit-when").value.trim();
    if (when) body.when = when;
    this.showError("");
    try {
      await scheduledApi.update(this.id, body);
    } catch (err) {
      // Keep the dialog open so the typed edits survive the failure.
      this.showError(err?.message || t("scheduled.err_update"));
      return;
    }
    $("sched-edit-dialog").close();
    await this.view.refresh();
  }

  async remove() {
    $("sched-edit-dialog").close();
    try {
      await scheduledApi.remove(this.id);
      await this.view.refresh();
    } catch (err) {
      this.view.notice(err.message);
    }
  }
}
