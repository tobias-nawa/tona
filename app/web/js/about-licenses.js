// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Settings -> About & Third-Party Licenses section backed by GET /api/licenses (strict CSP, DOM only).
import { api } from "./api.js";
import { getLocale, t } from "./i18n.js";

const $ = (id) => document.getElementById(id);

export class AboutLicenses {
  constructor() {
    this.loaded = false;
  }

  async load() {
    if (this.loaded) {
      return;
    }
    const verEl = $("about-version");
    const noticeEl = $("about-notice");
    const textEl = $("about-licenses-text");
    if (!verEl || !noticeEl || !textEl) {
      return;
    }
    try {
      const info = await api.licenses();
      const ver = info.version && info.version !== "dev" ? `v${info.version}` : "dev";
      const lic = info.license || "MIT";
      verEl.textContent = `${ver} · ${lic}`;
      if (info.notice && getLocale() === "en") {
        noticeEl.textContent = info.notice;
      }
      textEl.textContent = info.third_party_text || "MIT License";
      this.loaded = true;
    } catch {
      textEl.textContent = t("error.load_licenses", null, "Could not load third-party license text.");
    }
  }
}
