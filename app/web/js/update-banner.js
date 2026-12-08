// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Classic dismissible top update banner backed by GET /api/update-status (zero network calls, strict CSP).
import { api } from "./api.js";
import { copyText } from "./chat-actions.js";

const $ = (id) => document.getElementById(id);
const DISMISS_KEY = "tona_update_dismissed";

export class UpdateBanner {
  constructor() {
    this.el = $("update-banner");
    this.verEl = $("update-version");
    this.cmdEl = $("update-cmd");
    this.copyBtn = $("update-copy");
    this.dismissBtn = $("update-dismiss");
    this.version = "";
    this.command = "tona update";
    this.copyTimer = null;
    this.wire();
  }

  wire() {
    if (!this.el) {
      return;
    }
    this.copyBtn?.addEventListener("click", () => this.copyCommand());
    this.dismissBtn?.addEventListener("click", () => this.dismiss());
  }

  async check() {
    if (!this.el) {
      return;
    }
    try {
      const status = await api.updateStatus();
      this.apply(status);
    } catch {
      this.el.hidden = true;
    }
  }

  apply(status) {
    if (!status || !status.available || !status.version) {
      this.el.hidden = true;
      return;
    }
    if (this.readDismissed() === status.version) {
      this.el.hidden = true;
      return;
    }
    this.version = status.version;
    this.command = status.command || "tona update";
    this.verEl.textContent = `Update available: v${this.version}`;
    this.cmdEl.textContent = this.command;
    this.el.hidden = false;
  }

  copyCommand() {
    copyText(this.command)
      .then(() => {
        if (!this.copyBtn) {
          return;
        }
        this.copyBtn.textContent = "Copied";
        clearTimeout(this.copyTimer);
        this.copyTimer = setTimeout(() => {
          this.copyBtn.textContent = "Copy";
        }, 1400);
      })
      .catch(() => null);
  }

  dismiss() {
    if (this.version) {
      try {
        localStorage.setItem(DISMISS_KEY, this.version);
      } catch {
        // ignore storage errors in private mode
      }
    }
    this.el.hidden = true;
  }

  readDismissed() {
    try {
      return localStorage.getItem(DISMISS_KEY) || "";
    } catch {
      return "";
    }
  }
}
