// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Settings -> Backup & Restore: manual download, local and remote scheduled backups, verify and restore (#680, #681).
import { backupApi } from "./api.js";
import { backupErrorText, lastBackupText } from "./backup-errors.js";
import { BackupRemoteForm } from "./backup-remote.js";
import { onLocaleChange, t } from "./i18n.js";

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
  if (!cfg.enabled || cfg.schedule === "off") return t("backup.schedule_off");
  const label = t(cfg.schedule === "weekly" ? "backup.sched_weekly" : "backup.sched_daily");
  return t("backup.schedule_at", { schedule: label, hour: formatHour(cfg.hour) });
}

export class BackupPanel {
  constructor() {
    this.wired = false;
    this.schedule = "off";
    this.hasPassphrase = false;
    this.localEncryptEnabled = false;
    this.dialogSourceFile = "";
    this.dialogSourceIsRemote = false;
    this.verified = false;
    this.verifiedTarget = null;
    this.verifySeq = 0;
    this.archivesSeq = 0;
    this.lastCfg = null;
    this.lastBackups = [];
    this.lastRemote = false;
    this.remote = new BackupRemoteForm(
      (kind) => this.syncEncryptionForTarget(kind),
      (msg, kind) => this.setNotice(msg, kind),
    );
    onLocaleChange(() => this.relocalize());
  }

  wire() {
    if (this.wired) return;
    this.wired = true;
    this.populateHours();
    this.remote.wire();
    $("backup-download-btn")?.addEventListener("click", () => this.downloadNow());
    $("backup-dl-encrypt")?.addEventListener("click", () => this.toggleDownloadEncrypt());
    $("backup-sched-encrypt")?.addEventListener("click", () => this.toggleSchedEncrypt());
    $("backup-save-btn")?.addEventListener("click", () => this.saveConfig());
    $("backup-run-now-btn")?.addEventListener("click", () => this.runBackupNow());
    $("backup-refresh-list-btn")?.addEventListener("click", () => this.loadRemoteArchives(true));
    $("backup-restore-open")?.addEventListener("click", () => this.openRestoreDialog("", false));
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
    const buttons = [...seg.querySelectorAll("[data-backup-sched]")];
    buttons.forEach((btn, i) => {
      btn.addEventListener("click", () => this.setScheduleUI(btn.dataset.backupSched));
      btn.addEventListener("keydown", (ev) => {
        const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[ev.key];
        if (!step) return;
        ev.preventDefault();
        const next = buttons[(i + step + buttons.length) % buttons.length];
        this.setScheduleUI(next.dataset.backupSched);
        next.focus();
      });
    });
  }

  wireRestoreDialog() {
    $("backup-restore-dialog")?.addEventListener("close", () => this.resetVerification());
    $("backup-restore-cancel")?.addEventListener("click", () => $("backup-restore-dialog").close());
    $("backup-restore-switch-file")?.addEventListener("click", () => this.setDialogSource("", false));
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
      if (cfg.target_type && cfg.target_type !== "local") {
        await this.loadRemoteArchives(false);
      }
    } catch (err) {
      this.setNotice(err?.message || t("backup.err_load"), "error");
    }
  }

  applyConfig(cfg) {
    this.archivesSeq += 1;
    const refreshBtn = $("backup-refresh-list-btn");
    if (refreshBtn) refreshBtn.disabled = false;
    this.lastCfg = cfg;
    this.hasPassphrase = Boolean(cfg.has_passphrase);
    const sched = cfg.enabled ? cfg.schedule || "off" : "off";
    this.setScheduleUI(sched);
    $("backup-head-status").textContent = scheduleHeadText(cfg);
    $("backup-hour").value = String(Number(cfg.hour ?? 2));
    $("backup-target-dir").value = cfg.target_dir || "";
    $("backup-keep-count").value = String(Number(cfg.keep_count || 7));
    const isLocal = !cfg.target_type || cfg.target_type === "local";
    if (isLocal) this.localEncryptEnabled = Boolean(cfg.encrypt_enabled);
    const enc = isLocal ? this.localEncryptEnabled : true;
    $("backup-sched-encrypt").setAttribute("aria-checked", String(enc));
    this.remote.applyConfig(cfg);
    $("backup-sched-pass").value = "";
    this.syncPassPlaceholder();
    this.renderLastStatus(cfg);
    this.renderBackups(isLocal ? cfg.backups || [] : [], !isLocal);
  }

  syncPassPlaceholder() {
    const passInput = $("backup-sched-pass");
    if (passInput) {
      passInput.placeholder = t(this.hasPassphrase ? "backup.sched_pass_saved_placeholder" : "backup.sched_pass_placeholder");
    }
  }

  relocalize() {
    if (!this.lastCfg) return;
    $("backup-head-status").textContent = scheduleHeadText(this.lastCfg);
    this.syncPassPlaceholder();
    this.remote.relocalize();
    this.renderLastStatus(this.lastCfg);
    this.renderBackups(this.lastBackups, this.lastRemote);
  }

  syncEncryptionForTarget(kind) {
    const isRemote = kind !== "local";
    $("backup-sched-encrypt-row").hidden = isRemote;
    if (isRemote) {
      $("backup-sched-encrypt").setAttribute("aria-checked", "true");
      $("backup-sched-pass-row").hidden = false;
    } else {
      $("backup-sched-encrypt").setAttribute("aria-checked", String(this.localEncryptEnabled));
      $("backup-sched-pass-row").hidden = !this.localEncryptEnabled;
    }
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
      el.textContent = t("backup.no_auto_yet");
      return;
    }
    const when = formatTime(cfg.last_run_at);
    if (cfg.last_status === "error") {
      el.textContent = t("backup.last_failed", { when, error: cfg.last_error || t("backup.unknown_error") });
      return;
    }
    el.textContent = lastBackupText(cfg, when);
  }

  renderBackups(list, isRemote) {
    this.lastBackups = Array.isArray(list) ? list.slice() : [];
    this.lastRemote = Boolean(isRemote);
    const ul = $("backup-list");
    if (!ul) return;
    ul.replaceChildren(...this.lastBackups.map((item) => this.buildBackupRow(item, this.lastRemote)));
    ul.hidden = this.lastBackups.length === 0;
  }

  buildBackupRow(item, isRemote) {
    const li = document.createElement("li");
    li.className = "backup-item";
    const main = document.createElement("div");
    main.className = "backup-item-main";
    const name = document.createElement("span");
    name.className = "backup-item-name";
    name.textContent = item.filename;
    const meta = document.createElement("span");
    meta.className = "backup-item-meta";
    const encText = t(item.encrypted ? "backup.kind_encrypted" : "backup.kind_zip");
    meta.textContent = `${formatTime(item.modified_at)} · ${formatBytes(item.size)} · ${encText}`;
    main.append(name, meta);

    const acts = document.createElement("div");
    acts.className = "backup-item-acts";
    const verifyBtn = document.createElement("button");
    verifyBtn.type = "button";
    verifyBtn.className = "plain";
    verifyBtn.textContent = t("backup.verify_btn");
    verifyBtn.addEventListener("click", () => this.openRestoreDialog(item.filename, isRemote, true));
    const restoreBtn = document.createElement("button");
    restoreBtn.type = "button";
    restoreBtn.className = "ghost sm";
    restoreBtn.textContent = t("backup.restore_btn");
    restoreBtn.addEventListener("click", () => this.openRestoreDialog(item.filename, isRemote, false));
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
    if (this.remote.isRemote()) return;
    const sw = $("backup-sched-encrypt");
    const next = sw.getAttribute("aria-checked") !== "true";
    this.localEncryptEnabled = next;
    sw.setAttribute("aria-checked", String(next));
    $("backup-sched-pass-row").hidden = !next;
    if (next) $("backup-sched-pass")?.focus();
  }

  async downloadNow() {
    this.setNotice("", "");
    const enc = $("backup-dl-encrypt").getAttribute("aria-checked") === "true";
    const pass = enc ? $("backup-dl-pass").value : "";
    if (enc && !pass) {
      this.setNotice(t("backup.err_need_pass"), "error");
      $("backup-dl-pass")?.focus();
      return;
    }
    const btn = $("backup-download-btn");
    btn.disabled = true;
    try {
      const { name, warning } = await backupApi.download(pass);
      const done = t("backup.msg_downloaded", { file: name });
      this.setNotice(warning ? `${done} ${t("backup.last_warning", { warning })}` : done, "ok");
    } catch (err) {
      this.setNotice(backupErrorText(err, "backup.err_create"), "error");
    } finally {
      btn.disabled = false;
    }
  }

  async saveConfig() {
    this.setNotice("", "");
    const isRemote = this.remote.isRemote();
    const enc = isRemote || $("backup-sched-encrypt").getAttribute("aria-checked") === "true";
    const payload = {
      ...this.remote.buildPayload(),
      enabled: this.schedule !== "off",
      schedule: this.schedule,
      hour: Number($("backup-hour").value || 0),
      target_dir: $("backup-target-dir").value.trim(),
      keep_count: Number($("backup-keep-count").value || 7),
      encrypt_enabled: enc,
    };
    const pass = $("backup-sched-pass").value;
    if (enc && pass) payload.passphrase = pass;
    const btn = $("backup-save-btn");
    btn.disabled = true;
    try {
      const cfg = await backupApi.updateConfig(payload);
      this.applyConfig(cfg);
      this.setNotice(t("backup.msg_saved"), "ok");
      if (isRemote) await this.loadRemoteArchives(false);
    } catch (err) {
      this.setNotice(err?.message || t("backup.err_save"), "error");
    } finally {
      btn.disabled = false;
    }
  }

  async runBackupNow() {
    this.setNotice("", "");
    const btn = $("backup-run-now-btn");
    btn.disabled = true;
    try {
      const res = await backupApi.runNow();
      if (res.config) {
        this.applyConfig(res.config);
      } else {
        await this.load();
      }
      if (this.remote.isRemote()) await this.loadRemoteArchives(false);
      this.setNotice(t("backup.msg_created", { file: res.filename, count: res.file_count, size: formatBytes(res.size) }), "ok");
    } catch (err) {
      this.setNotice(backupErrorText(err, "backup.err_run"), "error");
    } finally {
      btn.disabled = false;
    }
  }

  async loadRemoteArchives(showErrors) {
    const seq = ++this.archivesSeq;
    if (this.remote.isRemote()) this.renderBackups([], true);
    const btn = $("backup-refresh-list-btn");
    if (btn) btn.disabled = true;
    try {
      const res = await backupApi.archives();
      if (seq !== this.archivesSeq || !this.remote.isRemote()) return;
      this.renderBackups(res.archives || [], res.target_type && res.target_type !== "local");
    } catch (err) {
      if (seq !== this.archivesSeq) return;
      if (showErrors) this.setNotice(err?.message || t("backup.err_list_remote"), "error");
    } finally {
      if (seq === this.archivesSeq && btn) btn.disabled = false;
    }
  }

  openRestoreDialog(filename, isRemote = false, autoVerify = false) {
    this.verifySeq += 1;
    this.setDialogSource(filename || "", isRemote);
    $("backup-restore-pass").value = "";
    $("backup-restore-file").value = "";
    $("backup-restore-done").hidden = true;
    this.setDialogError("");
    this.resetVerification();
    $("backup-restore-dialog").showModal();
    if (autoVerify && filename && !filename.endsWith(".tona-backup")) {
      this.verifyArchive();
    }
  }

  setDialogSource(filename, isRemote) {
    this.dialogSourceFile = filename || "";
    this.dialogSourceIsRemote = Boolean(filename && isRemote);
    const hasFile = Boolean(this.dialogSourceFile);
    $("backup-restore-folder-row").hidden = !hasFile;
    $("backup-restore-file-row").hidden = hasFile;
    if (hasFile) {
      $("backup-restore-folder-name").textContent = this.dialogSourceFile;
    }
    this.resetVerification();
  }

  currentRestoreTarget() {
    return {
      sourceFile: this.dialogSourceFile,
      isRemote: this.dialogSourceIsRemote,
      file: this.dialogSourceFile ? null : ($("backup-restore-file").files?.[0] || null),
      pass: $("backup-restore-pass").value,
    };
  }

  targetsMatch(a, b) {
    return Boolean(a && b)
      && a.sourceFile === b.sourceFile
      && a.isRemote === b.isRemote
      && a.file === b.file
      && a.pass === b.pass;
  }

  resetVerification() {
    this.verifySeq += 1;
    this.verified = false;
    this.verifiedTarget = null;
    $("backup-verify-summary").hidden = true;
    $("backup-restore-confirm").disabled = true;
    $("backup-verify-btn").disabled = false;
    $("backup-restore-done").hidden = true;
    this.setDialogError("");
  }

  async verifyArchive() {
    const seq = ++this.verifySeq;
    this.verified = false;
    this.verifiedTarget = null;
    this.setDialogError("");
    $("backup-verify-summary").hidden = true;
    $("backup-restore-confirm").disabled = true;
    const target = this.currentRestoreTarget();
    if (!target.sourceFile && !target.file) {
      this.setDialogError(t("backup.err_choose_file"));
      return;
    }
    const btn = $("backup-verify-btn");
    btn.disabled = true;
    try {
      const res = await this.callVerifyAPI(target);
      if (seq !== this.verifySeq || !$("backup-restore-dialog").open) return;
      if (!this.targetsMatch(target, this.currentRestoreTarget())) return;
      this.renderVerifySummary(res);
      const ok = Boolean(res && res.db_checks_ok);
      this.verified = ok;
      this.verifiedTarget = ok ? target : null;
      $("backup-restore-confirm").disabled = !ok;
    } catch (err) {
      if (seq !== this.verifySeq || !$("backup-restore-dialog").open) return;
      this.setDialogError(backupErrorText(err, "backup.err_verify"));
    } finally {
      if (seq === this.verifySeq) btn.disabled = false;
    }
  }

  callVerifyAPI(target) {
    if (!target.sourceFile) return backupApi.verifyUpload(target.file, target.pass);
    if (target.isRemote) return backupApi.verifyRemoteFile(target.sourceFile, target.pass);
    return backupApi.verifyFolderFile(target.sourceFile, target.pass);
  }

  renderVerifySummary(res) {
    $("backup-sum-created").textContent = formatTime(res.created_at) || res.created_at || t("common.unknown");
    $("backup-sum-files").textContent = t("backup.sum_files", { count: res.file_count, size: formatBytes(res.total_bytes) });
    $("backup-sum-dbs").textContent = res.db_checks_ok
      ? t(res.db_count === 1 ? "backup.sum_dbs_ok_one" : "backup.sum_dbs_ok_other", { count: res.db_count })
      : t("backup.sum_dbs_fail");
    $("backup-sum-enc").textContent = t(res.encrypted ? "backup.format_encrypted" : "backup.format_unencrypted");
    $("backup-verify-summary").hidden = false;
  }

  async confirmRestore() {
    const target = this.currentRestoreTarget();
    if (!this.verified || !this.targetsMatch(this.verifiedTarget, target)) {
      this.resetVerification();
      return;
    }
    this.setDialogError("");
    const btn = $("backup-restore-confirm");
    btn.disabled = true;
    try {
      const res = await this.callRestoreAPI(target);
      $("backup-restore-done-files").textContent = t("backup.done_files", { count: res.restored_files });
      $("backup-restore-done-safety").textContent = res.safety_backup || t("backup.new_workspace");
      $("backup-restore-done").hidden = false;
      this.verified = false;
      this.verifiedTarget = null;
    } catch (err) {
      this.setDialogError(backupErrorText(err, "backup.err_restore"));
      btn.disabled = false;
    }
  }

  callRestoreAPI(target) {
    if (!target.sourceFile) return backupApi.restoreUpload(target.file, target.pass);
    if (target.isRemote) return backupApi.restoreRemoteFile(target.sourceFile, target.pass);
    return backupApi.restoreFolderFile(target.sourceFile, target.pass);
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
