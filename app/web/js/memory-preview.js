// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a new chat starts with (#1642): the preview of the project memory page, mixed into ProjectMemory.
import { memoryApi } from "./api.js";
import { t } from "./i18n.js";
import { el, useRows } from "./memory-render.js";

const $ = (id) => document.getElementById(id);
const PREVIEW_DELAY_MS = 250;

export const previewMethods = {
  previewLater() {
    clearTimeout(this.previewTimer);
    this.previewTimer = setTimeout(() => this.previewNow(), PREVIEW_DELAY_MS);
  },

  async previewNow() {
    const d = this.detail;
    if (!d || !d.enabled) return;
    const seq = ++this.previewSeq;
    let res;
    try {
      res = await memoryApi.preview(this.key, $("mem-req").value);
    } catch {
      if (seq === this.previewSeq) {
        $("mem-use").replaceChildren();
        $("mem-sum").textContent = t("memory.preview_failed");
      }
      return;
    }
    if (seq !== this.previewSeq) return;
    const byID = new Map((d.entries || []).map((e) => [e.id, e]));
    const rows = useRows(res.entries || [], byID);
    if (!rows.length) rows.push(el("li", "mem-use-row muted", t("memory.use_none")));
    $("mem-use").replaceChildren(...rows);
    const total = this.entries().length;
    $("mem-sum").textContent = t("memory.use_summary", { used: (res.entries || []).length, total, tokens: res.tokens || 0 });
  },
};
