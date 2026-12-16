// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Remote backup target form controller (S3, WebDAV, SFTP) and SFTP host-key trust flow (#681).
import { backupApi } from "./api.js";
import { t } from "./i18n.js";

const $ = (id) => document.getElementById(id);

function setSwitch(id, on) {
  const el = $(id);
  if (el) el.setAttribute("aria-checked", String(Boolean(on)));
}

function getSwitch(id) {
  return $(id)?.getAttribute("aria-checked") === "true";
}

function toggleSwitch(id) {
  setSwitch(id, !getSwitch(id));
}

export class BackupRemoteForm {
  constructor(onTargetChange, setNotice) {
    this.targetType = "local";
    this.pendingFingerprint = "";
    this.lastSecrets = {};
    this.onTargetChange = onTargetChange;
    this.setNotice = setNotice;
  }

  wire() {
    this.wireTargetSeg();
    $("backup-s3-path-style")?.addEventListener("click", () => toggleSwitch("backup-s3-path-style"));
    $("backup-s3-allow-http")?.addEventListener("click", () => toggleSwitch("backup-s3-allow-http"));
    $("backup-webdav-allow-http")?.addEventListener("click", () => toggleSwitch("backup-webdav-allow-http"));
    $("backup-webdav-auth")?.addEventListener("change", () => this.syncWebDAVAuthUI());
    $("backup-sftp-auth")?.addEventListener("change", () => this.syncSFTPAuthUI());
    $("backup-sftp-trust-btn")?.addEventListener("click", () => this.trustPendingHostKey());
    $("backup-test-btn")?.addEventListener("click", () => this.testConnection());
  }

  wireTargetSeg() {
    const seg = $("backup-target-seg");
    if (!seg) return;
    const buttons = [...seg.querySelectorAll("[data-backup-target]")];
    buttons.forEach((btn, i) => {
      btn.addEventListener("click", () => this.setTargetUI(btn.dataset.backupTarget));
      btn.addEventListener("keydown", (ev) => {
        const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[ev.key];
        if (!step) return;
        ev.preventDefault();
        const next = buttons[(i + step + buttons.length) % buttons.length];
        this.setTargetUI(next.dataset.backupTarget);
        next.focus();
      });
    });
  }

  isRemote() {
    return this.targetType !== "local";
  }

  setTargetUI(kind) {
    const valid = kind === "s3" || kind === "webdav" || kind === "sftp" ? kind : "local";
    this.targetType = valid;
    const seg = $("backup-target-seg");
    if (seg) {
      for (const btn of seg.querySelectorAll("[data-backup-target]")) {
        const on = btn.dataset.backupTarget === valid;
        btn.setAttribute("aria-checked", String(on));
        btn.tabIndex = on ? 0 : -1;
      }
    }
    $("backup-local-fields").hidden = valid !== "local";
    $("backup-s3-fields").hidden = valid !== "s3";
    $("backup-webdav-fields").hidden = valid !== "webdav";
    $("backup-sftp-fields").hidden = valid !== "sftp";
    $("backup-remote-enc-note").hidden = valid === "local";
    $("backup-test-btn").hidden = valid === "local";
    $("backup-refresh-list-btn").hidden = valid === "local";
    if (valid !== "sftp") this.hideTrustBox();
    this.onTargetChange(valid);
  }

  applyConfig(cfg) {
    const sec = cfg.remote_secrets || {};
    this.lastSecrets = sec;
    this.applyS3(cfg.s3 || {}, sec);
    this.applyWebDAV(cfg.webdav || {}, sec);
    this.applySFTP(cfg.sftp || {}, sec);
    this.setTargetUI(cfg.target_type || "local");
  }

  relocalize() {
    const sec = this.lastSecrets || {};
    const setPh = (id, saved, fallback) => {
      const el = $(id);
      if (el) el.placeholder = t(saved ? "backup.secret_saved_placeholder" : fallback);
    };
    setPh("backup-s3-secret-key", sec.has_s3_secret_key, "backup.s3_secret_key_placeholder");
    setPh("backup-webdav-pass", sec.has_webdav_password, "backup.webdav_pass_placeholder");
    setPh("backup-sftp-key", sec.has_sftp_private_key, "backup.sftp_key_placeholder");
    setPh("backup-sftp-key-pass", sec.has_sftp_key_passphrase, "backup.sftp_key_pass_placeholder");
    setPh("backup-sftp-pass", sec.has_sftp_password, "backup.sftp_pass_placeholder");
    this.syncWebDAVAuthUI();
  }

  applyS3(s3, sec) {
    $("backup-s3-endpoint").value = s3.endpoint || "";
    $("backup-s3-bucket").value = s3.bucket || "";
    $("backup-s3-region").value = s3.region || "";
    $("backup-s3-prefix").value = s3.prefix || "";
    $("backup-s3-access-key").value = s3.access_key || "";
    const secretEl = $("backup-s3-secret-key");
    secretEl.value = "";
    secretEl.placeholder = t(sec.has_s3_secret_key ? "backup.secret_saved_placeholder" : "backup.s3_secret_key_placeholder");
    setSwitch("backup-s3-path-style", s3.path_style);
    setSwitch("backup-s3-allow-http", s3.allow_insecure_http);
  }

  applyWebDAV(dav, sec) {
    $("backup-webdav-url").value = dav.url || "";
    $("backup-webdav-prefix").value = dav.prefix || "";
    $("backup-webdav-auth").value = dav.auth_mode === "bearer" ? "bearer" : "basic";
    $("backup-webdav-user").value = dav.username || "";
    const passEl = $("backup-webdav-pass");
    passEl.value = "";
    passEl.placeholder = t(sec.has_webdav_password ? "backup.secret_saved_placeholder" : "backup.webdav_pass_placeholder");
    setSwitch("backup-webdav-allow-http", dav.allow_insecure_http);
    this.syncWebDAVAuthUI();
  }

  applySFTP(sftp, sec) {
    $("backup-sftp-host").value = sftp.host || "";
    $("backup-sftp-port").value = String(Number(sftp.port || 22));
    $("backup-sftp-user").value = sftp.username || "";
    $("backup-sftp-path").value = sftp.remote_path || "";
    $("backup-sftp-auth").value = sftp.auth_mode === "password" ? "password" : "key";
    $("backup-sftp-fp").value = sftp.host_key_fingerprint || "";
    const keyEl = $("backup-sftp-key");
    keyEl.value = "";
    keyEl.placeholder = t(sec.has_sftp_private_key ? "backup.secret_saved_placeholder" : "backup.sftp_key_placeholder");
    const kpEl = $("backup-sftp-key-pass");
    kpEl.value = "";
    kpEl.placeholder = t(sec.has_sftp_key_passphrase ? "backup.secret_saved_placeholder" : "backup.sftp_key_pass_placeholder");
    const passEl = $("backup-sftp-pass");
    passEl.value = "";
    passEl.placeholder = t(sec.has_sftp_password ? "backup.secret_saved_placeholder" : "backup.sftp_pass_placeholder");
    this.hideTrustBox();
    this.syncSFTPAuthUI();
  }

  syncWebDAVAuthUI() {
    const bearer = $("backup-webdav-auth")?.value === "bearer";
    $("backup-webdav-user-wrap").hidden = bearer;
    $("backup-webdav-pass-label").textContent = t(bearer ? "backup.bearer_token_label" : "backup.password_label");
  }

  syncSFTPAuthUI() {
    const passMode = $("backup-sftp-auth")?.value === "password";
    $("backup-sftp-key-wrap").hidden = passMode;
    $("backup-sftp-pass-wrap").hidden = !passMode;
  }

  buildPayload() {
    const out = { target_type: this.targetType };
    if (this.targetType === "s3") this.fillS3Payload(out);
    if (this.targetType === "webdav") this.fillWebDAVPayload(out);
    if (this.targetType === "sftp") this.fillSFTPPayload(out);
    return out;
  }

  fillS3Payload(out) {
    out.s3 = {
      endpoint: $("backup-s3-endpoint").value.trim(),
      bucket: $("backup-s3-bucket").value.trim(),
      region: $("backup-s3-region").value.trim(),
      prefix: $("backup-s3-prefix").value.trim(),
      access_key: $("backup-s3-access-key").value.trim(),
      path_style: getSwitch("backup-s3-path-style"),
      allow_insecure_http: getSwitch("backup-s3-allow-http"),
    };
    const secret = $("backup-s3-secret-key").value;
    if (secret) out.s3_secret_key = secret;
  }

  fillWebDAVPayload(out) {
    out.webdav = {
      url: $("backup-webdav-url").value.trim(),
      prefix: $("backup-webdav-prefix").value.trim(),
      auth_mode: $("backup-webdav-auth").value || "basic",
      username: $("backup-webdav-user").value.trim(),
      allow_insecure_http: getSwitch("backup-webdav-allow-http"),
    };
    const pass = $("backup-webdav-pass").value;
    if (pass) out.webdav_password = pass;
  }

  fillSFTPPayload(out) {
    out.sftp = {
      host: $("backup-sftp-host").value.trim(),
      port: Number($("backup-sftp-port").value || 22),
      username: $("backup-sftp-user").value.trim(),
      remote_path: $("backup-sftp-path").value.trim(),
      auth_mode: $("backup-sftp-auth").value || "key",
      host_key_fingerprint: $("backup-sftp-fp").value.trim(),
    };
    const key = $("backup-sftp-key").value;
    if (key) out.sftp_private_key = key;
    const keyPass = $("backup-sftp-key-pass").value;
    if (keyPass) out.sftp_key_passphrase = keyPass;
    const pass = $("backup-sftp-pass").value;
    if (pass) out.sftp_password = pass;
  }

  showTrustBox(fp, keyType) {
    this.pendingFingerprint = fp;
    $("backup-sftp-trust-fp").textContent = keyType ? `${keyType} ${fp}` : fp;
    $("backup-sftp-trust-box").hidden = false;
  }

  hideTrustBox() {
    this.pendingFingerprint = "";
    const box = $("backup-sftp-trust-box");
    if (box) box.hidden = true;
  }

  async trustPendingHostKey() {
    if (!this.pendingFingerprint) return;
    $("backup-sftp-fp").value = this.pendingFingerprint;
    this.hideTrustBox();
    await this.testConnection();
  }

  async testConnection() {
    if (!this.isRemote()) return;
    this.setNotice("", "");
    const btn = $("backup-test-btn");
    btn.disabled = true;
    try {
      const res = await backupApi.testRemote(this.buildPayload());
      if (res.needs_host_key_trust && res.host_key_fingerprint) {
        this.showTrustBox(res.host_key_fingerprint, res.host_key_type || "");
        this.setNotice(t("backup.sftp_trust_needed"), "info");
        return;
      }
      this.hideTrustBox();
      this.setNotice(t("backup.msg_remote_ok"), "ok");
    } catch (err) {
      this.setNotice(err?.message || t("backup.err_remote_test"), "error");
    } finally {
      btn.disabled = false;
    }
  }
}
