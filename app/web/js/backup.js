// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Settings -> Backup & Restore: manual download, local scheduled backups, verify and restore dialog (#680).
import { backupApi } from "./api.js";

const $ = (id) => document.getElementById(id);

function formatBytes(bytes) {
  const n = Number(bytes || 0);
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function formatTime(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toISOString().replace("T", " ").slice(0, 16) + " UTC";
}

function formatHour(hour) {
  return `${String(Number(hour) || 0).padStart(2, "0")}:00`;
}

function scheduleHeadText(cfg) {
  if (!cfg.enabled || cfg.schedule === "off") return "Schedule off";
  const label = cfg.schedule === "weekly" ? "Weekly" : "Daily";
  return `${label} at ${formatHour(cfg.hour)}`;
}

export class BackupPanel {
  constructor() {
    this.wired = false;
    this.schedule = "off";
    this.hasPassphrase = false;
    this.dialogFolderFile = "";
    this.verified = false;
  }

  wire() {
    if (this.wired) return;
    this.wired = true;
    this.populateHours();
    $("backup-download-btn")?.addEventListener("click", () => this.downloadNow());
    $("backup-dl-encrypt")?.addEventListener("click", () => this.toggleDownloadEncrypt());
    $("backup-sched-encrypt")?.addEventListener("click", () => this.toggleSchedEncrypt());
    $("backup-save-btn")?.addEventListener("click", () => this.saveConfig());
    $("backup-run-now-btn")?.addEventListener("click", () => this.runFolderBackup());
    $("backup-restore-open")?.addEventListener("click", () => this.openRestoreDialog(""));
    this.wireScheduleSeg();
    this.wireRestoreDialog();
  }

  populateHours() {
    const sel = $("backup-hour");
    if (!sel || sel.options.length > 0) return;
    for (let h = 0; h < 24; h++) {
      const opt = document.createElement("option");
      opt.value = String(h);
      opt.textContent = formatHour(h);
      sel.append(opt);
    }
  }

  wireScheduleSeg() {
    const seg = $("backup-schedule-seg");
    if (!seg) return;
    const btns = [...seg.querySelectorAll("[data-backup-sched]")];
    for (const btn of btns) {
      btn.addEventListener("click", () => this.setScheduleUI(btn.dataset.backupSched));
    }
  }

  wireRestoreDialog() {
    $("backup-restore-cancel")?.addEventListener("click", () => $("backup-restore-dialog").close());
    $("backup-restore-switch-file")?.addEventListener("click", () => this.setDialogSource(""));
    $("backup-restore-file")?.addEventListener("change", () => this.resetVerification());
    $("backup-restore-pass")?.addEventListener("input", () => this.resetVerification());
    $("backup-verify-btn")?.addEventListener("click", () => this.verifyArchive());
    $("backup-restore-confirm")?.addEventListener("click", () => this.confirmRestore());
  }

  async load() {
    this.wire();
    this.setNotice("", "");
    try {
      const cfg = await backupApi.config();
      this.applyConfig(cfg);
    } catch (err) {
      this.setNotice(err?.message || "Could not load backup settings.", "error");
    }
  }

  applyConfig(cfg) {
    this.hasPassphrase = Boolean(cfg.has_passphrase);
    const sched = cfg.enabled ? cfg.schedule || "off" : "off";
    this.setScheduleUI(sched);
    $("backup-head-status").textContent = scheduleHeadText(cfg);
    $("backup-hour").value = String(Number(cfg.hour ?? 2));
    $("backup-target-dir").value = cfg.target_dir || "";
    $("backup-keep-count").value = String(Number(cfg.keep_count || 7));
    const enc = Boolean(cfg.encrypt_enabled);
    $("backup-sched-encrypt").setAttribute("aria-checked", String(enc));
    $("backup-sched-pass-row").hidden = !enc;
    const passInput = $("backup-sched-pass");
    passInput.value = "";
    passInput.placeholder = this.hasPassphrase
      ? "Passphrase saved (leave blank to keep)"
      : "Enter passphrase for scheduled backups";
    this.renderLastStatus(cfg);
    this.renderBackups(cfg.backups || []);
  }

  setScheduleUI(sched) {
    this.schedule = sched === "daily" || sched === "weekly" ? sched : "off";
    const seg = $("backup-schedule-seg");
    if (seg) {
      for (const btn of seg.querySelectorAll("[data-backup-sched]")) {
        const on = btn.dataset.backupSched === this.schedule;
        btn.setAttribute("aria-checked", String(on));
        btn.tabIndex = on ? 0 : -1;
      }
    }
    const hourWrap = $("backup-hour-wrap");
    if (hourWrap) hourWrap.hidden = this.schedule === "off";
  }

  renderLastStatus(cfg) {
    const el = $("backup-last-status");
    if (!el) return;
    if (!cfg.last_run_at && !cfg.last_status) {
      el.textContent = "No automatic backups created yet.";
      return;
    }
    const when = formatTime(cfg.last_run_at);
    if (cfg.last_status === "error") {
      el.textContent = `Last run failed (${when}): ${cfg.last_error || "unknown error"}`;
      return;
    }
    const filePart = cfg.last_file ? ` · ${cfg.last_file}` : "";
    el.textContent = `Last backup: ${when}${filePart}`;
  }

  renderBackups(list) {
    const ul = $("backup-list");
    if (!ul) return;
    ul.replaceChildren();
    if (!Array.isArray(list) || list.length === 0) {
      ul.hidden = true;
      return;
    }
    for (const item of list) {
      ul.append(this.buildBackupRow(item));
    }
    ul.hidden = false;
  }

  buildBackupRow(item) {
    const li = document.createElement("li");
    li.className = "backup-item";
    const main = document.createElement("div");
    main.className = "backup-item-main";
    const name = document.createElement("span");
    name.className = "backup-item-name";
    name.textContent = item.filename;
    const meta = document.createElement("span");
    meta.className = "backup-item-meta";
    const encText = item.encrypted ? "Encrypted" : "Zip";
    meta.textContent = `${formatTime(item.modified_at)} · ${formatBytes(item.size)} · ${encText}`;
    main.append(name, meta);

    const acts = document.createElement("div");
    acts.className = "backup-item-acts";
    const verifyBtn = document.createElement("button");
    verifyBtn.type = "button";
    verifyBtn.className = "plain";
    verifyBtn.textContent = "Verify";
    verifyBtn.addEventListener("click", () => this.openRestoreDialog(item.filename, true));
    const restoreBtn = document.createElement("button");
    restoreBtn.type = "button";
    restoreBtn.className = "ghost sm";
    restoreBtn.textContent = "Restore";
    restoreBtn.addEventListener("click", () => this.openRestoreDialog(item.filename, false));
    acts.append(verifyBtn, restoreBtn);
    li.append(main, acts);
    return li;
  }

  toggleDownloadEncrypt() {
    const sw = $("backup-dl-encrypt");
    const next = sw.getAttribute("aria-checked") !== "true";
    sw.setAttribute("aria-checked", String(next));
    $("backup-dl-pass-row").hidden = !next;
    if (next) {
      $("backup-dl-pass")?.focus();
    } else if ($("backup-dl-pass")) {
      $("backup-dl-pass").value = "";
    }
  }

  toggleSchedEncrypt() {
    const sw = $("backup-sched-encrypt");
    const next = sw.getAttribute("aria-checked") !== "true";
    sw.setAttribute("aria-checked", String(next));
    $("backup-sched-pass-row").hidden = !next;
    if (next) $("backup-sched-pass")?.focus();
  }

  async downloadNow() {
    this.setNotice("", "");
    const enc = $("backup-dl-encrypt").getAttribute("aria-checked") === "true";
    const pass = enc ? $("backup-dl-pass").value : "";
    if (enc && !pass) {
      this.setNotice("Enter a passphrase to download an encrypted backup.", "error");
      $("backup-dl-pass")?.focus();
      return;
    }
    const btn = $("backup-download-btn");
    btn.disabled = true;
    try {
      const filename = await backupApi.download(pass);
      this.setNotice(`Downloaded ${filename}.`, "ok");
    } catch (err) {
      this.setNotice(err?.message || "Could not create workspace backup.", "error");
    } finally {
      btn.disabled = false;
    }
  }

  async saveConfig() {
    this.setNotice("", "");
    const enc = $("backup-sched-encrypt").getAttribute("aria-checked") === "true";
    const payload = {
      enabled: this.schedule !== "off",
      schedule: this.schedule,
      hour: Number($("backup-hour").value || 0),
      target_dir: $("backup-target-dir").value.trim(),
      keep_count: Number($("backup-keep-count").value || 7),
      encrypt_enabled: enc,
    };
    const pass = $("backup-sched-pass").value;
    if (enc && pass) {
      payload.passphrase = pass;
    }
    const btn = $("backup-save-btn");
    btn.disabled = true;
    try {
      const cfg = await backupApi.updateConfig(payload);
      this.applyConfig(cfg);
      this.setNotice("Backup settings saved.", "ok");
    } catch (err) {
      this.setNotice(err?.message || "Could not save backup settings.", "error");
    } finally {
      btn.disabled = false;
    }
  }

  async runFolderBackup() {
    this.setNotice("", "");
    const btn = $("backup-run-now-btn");
    btn.disabled = true;
    try {
      const res = await backupApi.createInFolder();
      if (res.config) {
        this.applyConfig(res.config);
      } else {
        await this.load();
      }
      this.setNotice(`Created ${res.filename} (${res.file_count} files, ${formatBytes(res.size)}).`, "ok");
    } catch (err) {
      this.setNotice(err?.message || "Backup run failed.", "error");
    } finally {
      btn.disabled = false;
    }
  }

  openRestoreDialog(folderFilename, autoVerify = false) {
    this.setDialogSource(folderFilename || "");
    $("backup-restore-pass").value = "";
    $("backup-restore-file").value = "";
    $("backup-restore-done").hidden = true;
    this.setDialogError("");
    this.resetVerification();
    $("backup-restore-dialog").showModal();
    if (autoVerify && folderFilename && !folderFilename.endsWith(".tona-backup")) {
      this.verifyArchive();
    }
  }

  setDialogSource(folderFilename) {
    this.dialogFolderFile = folderFilename || "";
    const hasFolderFile = Boolean(this.dialogFolderFile);
    $("backup-restore-folder-row").hidden = !hasFolderFile;
    $("backup-restore-file-row").hidden = hasFolderFile;
    if (hasFolderFile) {
      $("backup-restore-folder-name").textContent = this.dialogFolderFile;
    }
    this.resetVerification();
  }

  resetVerification() {
    this.verified = false;
    $("backup-verify-summary").hidden = true;
    $("backup-restore-confirm").disabled = true;
    $("backup-restore-done").hidden = true;
    this.setDialogError("");
  }

  async verifyArchive() {
    this.setDialogError("");
    $("backup-verify-summary").hidden = true;
    $("backup-restore-confirm").disabled = true;
    const pass = $("backup-restore-pass").value;
    const file = $("backup-restore-file").files?.[0] || null;
    if (!this.dialogFolderFile && !file) {
      this.setDialogError("Choose a .zip or .tona-backup file first.");
      return;
    }
    const btn = $("backup-verify-btn");
    btn.disabled = true;
    try {
      const res = this.dialogFolderFile
        ? await backupApi.verifyFolderFile(this.dialogFolderFile, pass)
        : await backupApi.verifyUpload(file, pass);
      this.renderVerifySummary(res);
      this.verified = true;
      $("backup-restore-confirm").disabled = false;
    } catch (err) {
      this.setDialogError(err?.message || "Backup verification failed.");
    } finally {
      btn.disabled = false;
    }
  }

  renderVerifySummary(res) {
    $("backup-sum-created").textContent = formatTime(res.created_at) || res.created_at || "Unknown";
    $("backup-sum-files").textContent = `${res.file_count} files (${formatBytes(res.total_bytes)})`;
    const dbWord = res.db_count === 1 ? "SQLite database" : "SQLite databases";
    $("backup-sum-dbs").textContent = res.db_checks_ok
      ? `${res.db_count} ${dbWord} passed integrity check`
      : "Integrity check failed";
    $("backup-sum-enc").textContent = res.encrypted ? "Encrypted (.tona-backup)" : "Unencrypted (.zip)";
    $("backup-verify-summary").hidden = false;
  }

  async confirmRestore() {
    if (!this.verified) return;
    this.setDialogError("");
    const pass = $("backup-restore-pass").value;
    const file = $("backup-restore-file").files?.[0] || null;
    const btn = $("backup-restore-confirm");
    btn.disabled = true;
    try {
      const res = this.dialogFolderFile
        ? await backupApi.restoreFolderFile(this.dialogFolderFile, pass)
        : await backupApi.restoreUpload(file, pass);
      $("backup-restore-done-files").textContent = `Restored ${res.restored_files} files.`;
      $("backup-restore-done-safety").textContent = res.safety_backup || "(new workspace)";
      $("backup-restore-done").hidden = false;
      this.verified = false;
    } catch (err) {
      this.setDialogError(err?.message || "Workspace restore failed.");
      btn.disabled = false;
    }
  }

  setNotice(msg, kind) {
    const el = $("backup-notice");
    if (!el) return;
    el.textContent = msg;
    el.hidden = !msg;
    el.classList.toggle("is-error", kind === "error");
    el.classList.toggle("is-ok", kind === "ok");
  }

  setDialogError(msg) {
    const el = $("backup-restore-error");
    if (!el) return;
    el.textContent = msg;
    el.hidden = !msg;
  }
}
