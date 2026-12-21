// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The "restore finished" block of the Verify & restore dialog (#1306).
import { t } from "./i18n.js";

const $ = (id) => document.getElementById(id);

let reloadOnClose = false;

// Fills and shows the block. The server reopens its stores itself, so the page only reloads when the dialog closes;
// an app without that support (restart_recommended) asks for a restart instead.
export function showRestoreDone(res) {
  $("backup-restore-done-files").textContent = t("backup.done_files", { count: res.restored_files });
  $("backup-restore-done-safety").textContent = res.safety_backup || t("backup.new_workspace");
  reloadOnClose = !res.restart_recommended;
  $("backup-restore-done-live").hidden = !reloadOnClose;
  $("backup-restore-done-restart").hidden = reloadOnClose;
  $("backup-restore-done").hidden = false;
}

// Every view (Todos, Notes, Chats, settings) still shows the workspace from before the restore.
export function reloadAfterRestore() {
  if (reloadOnClose) window.location.reload();
}
