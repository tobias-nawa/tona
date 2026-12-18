// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Quiet model switcher inside the composer footer: backed by GET /api/models and POST /api/models/use.
import { ApiError, modelsApi } from "./api.js";
import { onLocaleChange, t } from "./i18n.js";
import { choose } from "./notes-dialogs.js";

const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";

function checkIcon() {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "ic ic-sm ic-teal");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", "M20 6 9 17l-5-5");
  svg.append(path);
  return svg;
}

function formatSize(gb) {
  if (!gb || gb <= 0) {
    return "";
  }
  return `${Math.round(gb * 10) / 10} GB`;
}

export class ModelSwitcher {
  constructor({ onSwitched, onError }) {
    this.onSwitched = onSwitched;
    this.onError = onError;
    this.btn = $("model-btn");
    this.label = $("model-name");
    this.menu = $("model-menu");
    this.models = [];
    this.active = null;
    this.control = false;
    this.switching = false;
    this.loaded = false;
    this.timer = null;
    this.wire();
    onLocaleChange(() => this.paint());
  }

  wire() {
    this.btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      this.toggle();
    });
    document.addEventListener("click", (ev) => {
      if (!this.menu.hidden && !this.menu.contains(ev.target) && ev.target !== this.btn) {
        this.close();
      }
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !this.menu.hidden) {
        ev.preventDefault();
        this.close();
        this.btn.focus();
      }
    });
  }

  async refresh() {
    this.loaded = true;
    try {
      const { models = [], control = true } = await modelsApi.list(true);
      this.control = control !== false;
      this.models = models.filter((m) => m.state === "loaded" || m.state === "installed");
    } catch {
      this.control = false;
      this.models = [];
    }
    // Without a loaded model (engine stopped) the app does not know which one the configuration names: show no
    // model as selected instead of the first one in the list.
    this.active = this.models.find((m) => m.state === "loaded") || null;
    this.paint();
  }

  paint() {
    if (this.switching) {
      this.label.textContent = t("chat.switching_model", null, "Switching...");
      this.btn.disabled = true;
      this.btn.classList.remove("has-models");
      return;
    }
    if (!this.active && this.models.length > 0) {
      this.label.textContent = t("chat.choose_model", null, "Choose a model");
      const canSwitch = this.control;
      this.btn.disabled = !canSwitch;
      this.btn.classList.toggle("has-models", canSwitch);
      if (canSwitch) {
        this.renderMenu();
      } else {
        this.close();
      }
      return;
    }
    if (!this.active) {
      this.label.textContent = t("chat.no_model", null, "No model");
      this.btn.disabled = true;
      this.btn.classList.remove("has-models");
      this.close();
      return;
    }
    this.label.textContent = this.active.name || this.active.id;
    const canSwitch = this.control && this.models.length > 0;
    this.btn.disabled = !canSwitch;
    this.btn.classList.toggle("has-models", canSwitch);
    if (canSwitch) {
      this.renderMenu();
    } else {
      this.close();
    }
  }

  renderMenu() {
    const items = this.models.map((m) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "model-opt";
      btn.setAttribute("role", "option");
      const isCurrent = this.active && m.id === this.active.id;
      btn.setAttribute("aria-selected", String(Boolean(isCurrent)));
      const left = document.createElement("span");
      left.className = "model-opt-name";
      left.textContent = m.name || m.id;
      const right = document.createElement("span");
      right.className = "model-opt-meta";
      const size = formatSize(m.size_gb);
      if (size) {
        const s = document.createElement("span");
        s.className = "model-opt-size";
        s.textContent = size;
        right.append(s);
      }
      if (isCurrent) {
        right.append(checkIcon());
      }
      btn.append(left, right);
      btn.addEventListener("click", () => this.choose(m));
      return btn;
    });
    this.menu.replaceChildren(...items);
  }

  toggle() {
    if (this.btn.disabled) {
      return;
    }
    if (this.menu.hidden) {
      this.menu.hidden = false;
      this.btn.setAttribute("aria-expanded", "true");
    } else {
      this.close();
    }
  }

  close() {
    this.menu.hidden = true;
    this.btn.setAttribute("aria-expanded", "false");
  }

  async choose(model, force = false) {
    this.close();
    if (this.switching || (this.active && model.id === this.active.id)) {
      return;
    }
    this.switching = true;
    this.paint();
    try {
      const job = await modelsApi.use(model.id, force);
      if (job.state === "ok") {
        await this.finish();
        return;
      }
      this.poll(model.id);
    } catch (err) {
      this.switching = false;
      this.paint();
      if (!force && err instanceof ApiError && err.status === 409 && err.code === "coding_active") {
        await this.confirmCodingSwitch(model, err.data || {});
        return;
      }
      this.onError?.(err.message);
    }
  }

  async confirmCodingSwitch(model, info) {
    const dlg = $("switch-confirm-dialog");
    const msg = $("switch-confirm-text");
    if (!dlg || !msg) {
      return;
    }
    msg.textContent = info.coding_project
      ? t("chat.switch_model_body_project", { project: info.coding_project })
      : t("chat.switch_model_body");
    const yes = await choose(dlg, { "switch-confirm-ok": true, "switch-confirm-cancel": false });
    if (yes) {
      await this.choose(model, true);
    }
  }

  poll(id) {
    clearTimeout(this.timer);
    this.timer = setTimeout(async () => {
      try {
        const { job } = await modelsApi.list(); // GET /api/models carries the job and is open to paired devices
        if (!job || job.id !== id || job.state === "ok") {
          await this.finish();
        } else if (job.state === "running") {
          this.poll(id);
        } else {
          this.switching = false;
          this.paint();
          this.onError?.(job.message || t("error.switch_models", null, "Could not switch models."));
        }
      } catch (err) {
        this.switching = false;
        this.paint();
        this.onError?.(err.message);
      }
    }, 250);
  }

  async finish() {
    clearTimeout(this.timer);
    this.switching = false;
    await this.refresh();
    this.onSwitched?.();
  }
}
