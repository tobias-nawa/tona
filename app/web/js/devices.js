// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Settings -> Connect phone & Devices: LAN/public URL info, single-use QR pairing, paired device list
// with individual revocation, and Sign out all devices (#668, #710).
import { api } from "./api.js";
import { formatDate, onLocaleChange, t } from "./i18n.js";

const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";

const PLATFORM_BRANDS = {
  ios: "iOS",
  android: "Android",
  web: "Web",
};

function platformLabel(platform) {
  return PLATFORM_BRANDS[platform] || t("settings.device_platform_other", null, "Device");
}

async function copyTextToClipboard(text) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fallback below when clipboard permission is unavailable on plain HTTP.
    }
  }
  const area = document.createElement("textarea");
  area.value = text;
  area.className = "sr";
  area.setAttribute("readonly", "");
  document.body.append(area);
  area.select?.();
  let ok = false;
  try {
    ok = typeof document.execCommand === "function" && Boolean(document.execCommand("copy"));
  } catch {
    ok = false;
  }
  area.remove();
  return ok;
}

function buildQRSVG(modules) {
  const size = Array.isArray(modules) ? modules.length : 0;
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "qr-svg");
  svg.setAttribute("viewBox", `0 0 ${size} ${size}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", t("settings.qr_aria", null, "Phone pairing QR code"));
  svg.setAttribute("shape-rendering", "crispEdges");

  const bg = document.createElementNS(SVG_NS, "rect");
  bg.setAttribute("width", String(size));
  bg.setAttribute("height", String(size));
  bg.setAttribute("fill", "#ffffff");
  svg.append(bg);

  const parts = [];
  for (let r = 0; r < size; r++) {
    const row = modules[r] || [];
    let c = 0;
    while (c < size) {
      if (!row[c]) {
        c++;
        continue;
      }
      const start = c;
      while (c < size && row[c]) {
        c++;
      }
      parts.push(`M${start} ${r}h${c - start}v1h-${c - start}z`);
    }
  }
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("fill", "#0f1722");
  path.setAttribute("d", parts.join(""));
  svg.append(path);
  return svg;
}

function formatExpiry(msLeft) {
  if (msLeft <= 0) {
    return t("settings.qr_expired", null, "Link expired · generate a new QR code");
  }
  const secs = Math.ceil(msLeft / 1000);
  if (secs >= 295) {
    return t("settings.qr_expires_5m", null, "Expires in 5 min · single use");
  }
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  if (mins > 0) {
    return t("settings.qr_expires_ms", { mins, secs: String(rem).padStart(2, "0") }, `Expires in ${mins}m ${String(rem).padStart(2, "0")}s · single use`);
  }
  return t("settings.qr_expires_s", { secs: rem }, `Expires in ${rem}s · single use`);
}

function formatLastSeen(iso) {
  const ts = Date.parse(iso || "");
  if (!Number.isFinite(ts)) {
    return t("settings.device_recently_active", null, "Recently active");
  }
  const diffSec = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diffSec < 60) {
    return t("settings.device_last_seen_now", null, "Last seen just now");
  }
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) {
    return t("settings.device_last_seen_min", { count: diffMin }, `Last seen ${diffMin}m ago`);
  }
  const diffHours = Math.floor(diffMin / 60);
  if (diffHours < 24) {
    return t("settings.device_last_seen_hours", { count: diffHours }, `Last seen ${diffHours}h ago`);
  }
  const formatted = formatDate(ts, { month: "short", day: "numeric" });
  return t("settings.device_last_seen_date", { date: formatted }, `Last seen ${formatted}`);
}

export class DevicesPanel {
  constructor() {
    this.wired = false;
    this.lastInfo = null;
    this.lastDevices = null;
    this.pairURL = "";
    this.expiresAt = 0;
    this.timer = null;
    this.copyTimer = null;
  }

  wire() {
    if (this.wired) {
      return;
    }
    this.wired = true;
    $("devices-qr-btn")?.addEventListener("click", () => this.showQR());
    $("devices-qr-refresh")?.addEventListener("click", () => this.showQR());
    $("devices-qr-hide")?.addEventListener("click", () => this.hideQR());
    $("devices-qr-copy")?.addEventListener("click", () => this.copyLink());
    $("devices-revoke-all")?.addEventListener("click", () => this.revokeAll());
    onLocaleChange(() => {
      if (this.lastInfo) {
        this.renderInfo(this.lastInfo);
      }
      if (this.lastDevices) {
        this.renderDevices(this.lastDevices);
      }
      if (this.expiresAt > 0) {
        const el = $("devices-qr-meta");
        if (el) {
          el.textContent = formatExpiry(this.expiresAt - Date.now());
        }
      }
    });
  }

  async load() {
    this.wire();
    this.setError("");
    let info;
    try {
      info = await api.devicesInfo();
      this.renderInfo(info);
    } catch (err) {
      this.setError(err?.message || t("error.load_devices", null, "Could not load device status."));
      return;
    }
    if (info?.paired_device) {
      this.setDesktopManageVisible(false);
      return;
    }
    try {
      const listRes = await api.devices();
      this.setDesktopManageVisible(true);
      this.renderDevices(listRes?.devices || []);
    } catch (err) {
      if (err?.status === 403 || err?.code === "desktop_only") {
        this.setDesktopManageVisible(false);
        return;
      }
      this.setError(err?.message || t("error.load_devices", null, "Could not load device status."));
    }
  }

  setDesktopManageVisible(show) {
    const qrBtn = $("devices-qr-btn");
    if (qrBtn) qrBtn.hidden = !show;
    if (!show) this.hideQR();
    const pairedSec = $("devices-list")?.closest?.(".devices-paired-section");
    if (pairedSec) {
      pairedSec.hidden = !show;
      return;
    }
    const emptyEl = $("devices-empty");
    if (emptyEl) emptyEl.hidden = !show;
    const listEl = $("devices-list");
    if (listEl) listEl.hidden = !show;
  }

  renderInfo(info) {
    this.lastInfo = info;
    const countEl = $("devices-sessions-count");
    const n = Number(info.active_sessions || 0);
    if (countEl) {
      countEl.textContent = n === 1
        ? t("settings.sessions_one", null, "1 active session")
        : t("settings.sessions_other", { count: n }, `${n} active sessions`);
    }
    const remote = Boolean(info.lan_enabled || info.public_url);
    $("devices-local-row").hidden = remote;
    $("devices-lan-row").hidden = !remote;
    if (remote) {
      $("devices-base-url").textContent = info.base_url || "";
      $("devices-http-note").hidden = Boolean(info.https);
    } else {
      this.hideQR();
      $("devices-http-note").hidden = true;
    }
  }

  renderDevices(list) {
    const emptyEl = $("devices-empty");
    const listEl = $("devices-list");
    if (!emptyEl || !listEl) {
      return;
    }
    const items = Array.isArray(list) ? list : [];
    this.lastDevices = items;
    emptyEl.hidden = items.length > 0;
    listEl.hidden = items.length === 0;
    const nodes = items.map((dev) => this.buildDeviceRow(dev));
    listEl.replaceChildren(...nodes);
  }

  buildDeviceRow(dev) {
    const li = document.createElement("li");
    li.className = "devices-item";
    li.dataset.deviceId = dev.id || "";

    const info = document.createElement("div");
    info.className = "devices-item-info";

    const fallbackName = t("settings.paired_device_default", null, "Paired device");
    const baseName = dev.name || fallbackName;
    const name = document.createElement("span");
    name.className = "devices-item-name";
    name.textContent = dev.current
      ? t("settings.device_current", { name: baseName }, `${baseName} (This device)`)
      : baseName;

    const meta = document.createElement("span");
    meta.className = "devices-item-meta";
    meta.textContent = `${platformLabel(dev.platform)} · ${formatLastSeen(dev.last_seen_at)}`;

    info.append(name, meta);

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "btn btn-sm btn-danger-ghost devices-remove-btn";
    removeBtn.textContent = t("settings.remove_device", null, "Remove");
    removeBtn.setAttribute("aria-label", t("settings.remove_device_aria", { name: baseName }, `Remove ${baseName}`));
    removeBtn.addEventListener("click", () => this.revokeOne(dev, removeBtn));

    li.append(info, removeBtn);
    return li;
  }

  async revokeOne(dev, btn) {
    this.setError("");
    if (btn) btn.disabled = true;
    try {
      await api.revokeDevice(dev.id);
      if (dev.current) {
        location.reload();
        return;
      }
      await this.load();
    } catch (err) {
      this.setError(err?.message || t("error.remove_device", null, "Could not remove paired device."));
      if (btn) btn.disabled = false;
    }
  }

  async showQR() {
    this.setError("");
    const btn = $("devices-qr-btn");
    const refresh = $("devices-qr-refresh");
    if (btn) btn.disabled = true;
    if (refresh) refresh.disabled = true;
    try {
      const res = await api.createPair();
      const plate = $("devices-qr-plate");
      plate.replaceChildren(buildQRSVG(res.modules));
      this.pairURL = res.url || "";
      this.expiresAt = Date.parse(res.expires_at) || Date.now() + (res.expires_in_seconds || 300) * 1000;
      $("devices-qr-panel").dataset.pairUrl = this.pairURL;
      $("devices-qr-panel").hidden = false;
      this.startCountdown();
    } catch (err) {
      this.setError(err?.message || t("error.create_qr", null, "Could not create a pairing QR code."));
    } finally {
      if (btn) btn.disabled = false;
      if (refresh) refresh.disabled = false;
    }
  }

  hideQR() {
    this.pairURL = "";
    this.expiresAt = 0;
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
    const panel = $("devices-qr-panel");
    if (panel) {
      delete panel.dataset.pairUrl;
      panel.hidden = true;
    }
    $("devices-qr-plate")?.replaceChildren();
  }

  startCountdown() {
    if (this.timer) {
      clearInterval(this.timer);
    }
    const tick = () => {
      const left = this.expiresAt - Date.now();
      const el = $("devices-qr-meta");
      if (el) {
        el.textContent = formatExpiry(left);
      }
      if (left <= 0 && this.timer) {
        clearInterval(this.timer);
        this.timer = null;
      }
    };
    tick();
    this.timer = setInterval(tick, 1000);
  }

  async copyLink() {
    if (!this.pairURL) {
      return;
    }
    const btn = $("devices-qr-copy");
    try {
      this.setError("");
      if (!(await copyTextToClipboard(this.pairURL))) {
        throw new Error("copy_failed");
      }
      if (btn) {
        btn.textContent = t("common.copied", null, "Copied");
        clearTimeout(this.copyTimer);
        this.copyTimer = setTimeout(() => {
          btn.textContent = t("settings.copy_link", null, "Copy link");
        }, 1500);
      }
    } catch {
      this.setError(t("error.copy_link", null, "Could not copy link to the clipboard."));
    }
  }

  async revokeAll() {
    this.setError("");
    const btn = $("devices-revoke-all");
    if (btn) btn.disabled = true;
    try {
      await api.revokeAllSessions();
      location.reload();
    } catch (err) {
      this.setError(err?.message || t("error.sign_out_all", null, "Could not sign out all devices."));
      if (btn) btn.disabled = false;
    }
  }

  setError(msg) {
    const el = $("devices-error");
    if (!el) return;
    el.textContent = msg;
    el.hidden = !msg;
  }
}
