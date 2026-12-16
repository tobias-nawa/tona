// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Localized text for the backup error codes of the server, and the "last backup" status line.
import { t } from "./i18n.js";

const BACKUP_ERROR_KEYS = {
  backup_too_large: "backup.err_too_large",
  plaintext_archive: "backup.err_plaintext",
  remote_encryption_required: "backup.err_remote_plaintext",
};

// backupErrorText prefers the localized text of a known server code over the server's English message.
export function backupErrorText(err, fallbackKey) {
  const key = BACKUP_ERROR_KEYS[err?.code];
  return key ? t(key) : err?.message || t(fallbackKey);
}

// lastBackupText names the last successful backup and appends the server's warning about skipped files.
export function lastBackupText(cfg, when) {
  const base = cfg.last_file ? t("backup.last_backup_file", { when, file: cfg.last_file }) : t("backup.last_backup", { when });
  return cfg.last_warning ? `${base} ${t("backup.last_warning", { warning: cfg.last_warning })}` : base;
}
