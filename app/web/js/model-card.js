// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inline chat card to download a missing model: shows size, license and rate from the offer data,
// runs the server's two-step license-first flow, and lets the user choose Download or Not now (#244).
import { modelsApi } from "./api.js";
import { t } from "./i18n.js";

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) {
    node.className = cls;
  }
  if (text !== undefined) {
    node.textContent = text;
  }
  return node;
}

function formatSize(gb) {
  if (!gb || gb <= 0) {
    return t("modelcard.size_unknown");
  }
  const rounded = gb >= 10 ? Math.round(gb * 10) / 10 : Math.round(gb * 100) / 100;
  return `${rounded} GB`;
}

function formatRate(model) {
  const lo = model.decode_tok_s || 0;
  const hi = model.decode_tok_s_high || 0;
  if (lo <= 0 && hi <= 0) {
    return "";
  }
  const range = hi > 0 && hi !== lo ? `${Math.round(lo)}–${Math.round(hi)} tok/s` : `${Math.round(lo || hi)} tok/s`;
  return model.speed_basis ? `${range} (${model.speed_basis})` : range;
}

function safeHttpsURL(raw) {
  if (!raw) {
    return "";
  }
  try {
    const u = new URL(raw);
    return u.protocol === "https:" ? u.href : "";
  } catch {
    return "";
  }
}

function renderLicense(dd, license) {
  dd.replaceChildren();
  const href = safeHttpsURL(license.url);
  if (href) {
    const a = el("a", "mc-link", license.name || t("modelcard.license"));
    a.href = href;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    dd.append(a);
  } else {
    dd.append(document.createTextNode(license.name || t("modelcard.see_license")));
  }
  if (license.condition) {
    dd.append(el("span", "mc-cond", ` · ${license.condition}`));
  }
}

function addFact(dl, label, value, mono = false) {
  dl.append(el("dt", "", label));
  const dd = el("dd", mono ? "mc-mono" : "", value);
  dl.append(dd);
  return dd;
}

export function buildModelCard({ model, task = "", onInstalled = () => {} }) {
  const li = el("li", "msg model-card");
  li.setAttribute("role", "region");
  li.setAttribute("aria-label", t("modelcard.download_aria", { name: model.name || model.id }));

  const eyebrow = task ? t("modelcard.needed_for", { task }) : t("modelcard.recommended");
  li.append(el("p", "mc-eyebrow", eyebrow));
  li.append(el("h4", "mc-title", model.name || model.id));

  const dl = el("dl", "mc-facts");
  const sizeDD = addFact(dl, t("modelcard.size"), formatSize(model.size_gb), true);
  const rate = formatRate(model);
  if (rate) {
    addFact(dl, t("modelcard.rate"), rate, true);
  }
  const licDD = addFact(dl, t("modelcard.license"), t("modelcard.checking_license"));
  li.append(dl);

  const status = el("p", "mc-status", "");
  status.hidden = true;
  const progress = el("p", "mc-progress", "");
  progress.hidden = true;
  li.append(status, progress);

  const btns = el("div", "mc-btns");
  const dlBtn = el("button", "send", t("common.download"));
  dlBtn.type = "button";
  dlBtn.disabled = true;
  const skipBtn = el("button", "ghost", t("modelcard.not_now"));
  skipBtn.type = "button";
  btns.append(dlBtn, skipBtn);
  li.append(btns);

  const ctrl = new CardController({ model, sizeDD, licDD, status, progress, btns, dlBtn, skipBtn, onInstalled });
  ctrl.startPreview();
  return li;
}

class CardController {
  constructor(refs) {
    this.r = refs;
    this.stopped = false;
    this.timer = null;
    this.r.dlBtn.addEventListener("click", () => this.startDownload());
    this.r.skipBtn.addEventListener("click", () => this.dismiss());
  }

  clearPoll() {
    if (this.timer) {
      clearTimeout(this.timer);
      this.timer = null;
    }
  }

  setStatus(text, kind = "") {
    this.r.status.textContent = text;
    this.r.status.className = kind ? `mc-status ${kind}` : "mc-status";
    this.r.status.hidden = !text;
  }

  dismiss() {
    this.stopped = true;
    this.clearPoll();
    this.r.btns.hidden = true;
    this.r.progress.hidden = true;
    this.setStatus(t("modelcard.dismissed"), "muted");
  }

  async startPreview({ preserveStatus = false } = {}) {
    if (this.stopped) {
      return;
    }
    this.r.dlBtn.disabled = true;
    if (!preserveStatus) {
      this.setStatus("");
    }
    try {
      await modelsApi.preview(this.r.model.id);
      if (this.stopped) {
        return;
      }
      this.poll("preview");
    } catch (err) {
      if (this.stopped) {
        return;
      }
      this.showError(err.message);
    }
  }

  async startDownload() {
    if (this.stopped) {
      return;
    }
    this.r.dlBtn.disabled = true;
    this.r.skipBtn.disabled = true;
    this.r.dlBtn.textContent = t("modelcard.downloading");
    this.setStatus("");
    try {
      await modelsApi.install(this.r.model.id);
      if (this.stopped) {
        return;
      }
      this.poll("download");
    } catch (err) {
      if (this.stopped) {
        return;
      }
      this.r.skipBtn.disabled = false;
      this.r.dlBtn.textContent = t("common.download");
      if (err.code === "licence_first" || err.code === "licence_changed") {
        this.setStatus(err.message, "err");
        this.startPreview({ preserveStatus: true });
        return;
      }
      this.showError(err.message);
    }
  }

  stopIfDetached() {
    if (this.stopped || !this.r.status.isConnected) {
      this.stopped = true;
      this.clearPoll();
      return true;
    }
    return false;
  }

  poll(phase) {
    if (this.stopIfDetached()) {
      return;
    }
    this.clearPoll();
    this.timer = setTimeout(() => this.checkJob(phase), 150);
  }

  async checkJob(phase) {
    if (this.stopIfDetached()) {
      return;
    }
    try {
      const { job } = await modelsApi.job();
      if (this.stopIfDetached()) {
        return;
      }
      if (!job || job.id !== this.r.model.id) {
        this.showError(t("modelcard.job_lost"));
        return;
      }
      this.applyJob(job, phase);
    } catch (err) {
      if (this.stopIfDetached()) {
        return;
      }
      this.showError(err.message);
    }
  }

  applyJob(job, phase) {
    if (this.stopped) {
      return;
    }
    if (job.size_gb > 0) {
      this.r.sizeDD.textContent = formatSize(job.size_gb);
    }
    if (job.licence) {
      renderLicense(this.r.licDD, job.licence);
    }
    if (job.line) {
      this.r.progress.textContent = job.line;
      this.r.progress.hidden = false;
    }
    if (job.state === "running") {
      this.poll(phase);
    } else if (job.state === "needs_confirm") {
      this.r.dlBtn.textContent = t("common.download");
      this.r.dlBtn.disabled = false;
      this.r.skipBtn.disabled = false;
    } else if (job.state === "ok") {
      this.r.btns.hidden = true;
      this.r.progress.hidden = true;
      this.setStatus(t("modelcard.installed"), "ok");
      this.r.onInstalled();
    } else if (job.state === "failed") {
      this.showError(job.message || t("modelcard.download_failed"));
    }
  }

  showError(msg) {
    if (this.stopped) {
      return;
    }
    this.r.dlBtn.textContent = t("common.try_again");
    this.r.dlBtn.disabled = false;
    this.r.skipBtn.disabled = false;
    this.setStatus(msg, "err");
  }
}
