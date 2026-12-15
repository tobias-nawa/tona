// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Ultra-calm inline document version switcher: trigger pill, inline history bar, historical preview/download/restore,
// drag-drop new version upload on open detail pane, and split/attach actions. Strict CSP: zero innerHTML or inline styles.
import { docsApi } from "./api.js";
import { el } from "./documents-meta.js";
import { attachDropZone } from "./drop-overlay.js";
import { onLocaleChange, t } from "./i18n.js";
import { isPaired } from "./paired.js";

const $ = (id) => document.getElementById(id);

export class DocumentsVersions {
  constructor(cb) {
    this.cb = cb; // { onSelectVersion(fv), onChanged(toast), onOpenDoc(id, toast), onNotice(msg) }
    this.doc = null;
    this.fileVersions = [];
    this.selected = null; // null or FileVersion (historical when !selected.is_current)
    this.open = false;
    this.wire();
    onLocaleChange(() => this.doc && this.render());
  }

  wire() {
    $("doc-version-btn")?.addEventListener("click", () => this.toggleBar());
    $("doc-version-upload-btn")?.addEventListener("click", () => $("doc-version-file-input")?.click());
    $("doc-act-upload-ver")?.addEventListener("click", () => $("doc-version-file-input")?.click());
    $("doc-version-file-input")?.addEventListener("change", (ev) => {
      const file = ev.target.files?.[0];
      ev.target.value = "";
      if (file) this.uploadFile(file);
    });
    $("doc-ver-download")?.addEventListener("click", () => this.downloadSelected());
    $("doc-ver-restore")?.addEventListener("click", () => this.restoreSelected());
    $("doc-ver-latest")?.addEventListener("click", () => this.selectLatest());
    $("doc-ver-split")?.addEventListener("click", () => this.splitAutoAttached());
    $("doc-ver-attach")?.addEventListener("click", () => this.resolveCandidate("attach"));
    $("doc-ver-separate")?.addEventListener("click", () => this.resolveCandidate("keep_separate"));

    attachDropZone($("doc-detail-main"), {
      title: () => t("docs.ver_drop_title"),
      subtitle: () => t("docs.ver_drop_sub"),
      canDrop: () => Boolean(this.doc) && !isPaired(),
      onDrop: (files) => {
        if (files?.[0]) this.uploadFile(files[0]);
      },
    });
  }

  setDocument(doc, fileVersions) {
    const sameDoc = this.doc?.id === doc?.id;
    this.doc = doc;
    this.fileVersions = Array.isArray(fileVersions) && fileVersions.length ? fileVersions : fallbackVersions(doc);
    if (!sameDoc) {
      this.open = false;
      this.selected = null;
    } else if (this.selected) {
      const match = this.fileVersions.find((v) => v.version_num === this.selected.version_num);
      this.selected = match && !match.is_current ? match : null;
    }
    this.render();
  }

  clear() {
    this.doc = null;
    this.fileVersions = [];
    this.selected = null;
    this.open = false;
    const bar = $("doc-version-bar");
    if (bar) bar.hidden = true;
  }

  activeVersion() {
    return this.selected && !this.selected.is_current ? this.selected : null;
  }

  toggleBar(force = null) {
    if (!this.doc) return;
    this.open = force === null ? !this.open : Boolean(force);
    this.render();
  }

  selectVersion(fv) {
    if (!fv || fv.is_current) {
      this.selectLatest();
      return;
    }
    this.selected = fv;
    this.render();
    this.cb.onSelectVersion?.(fv);
  }

  selectLatest() {
    this.selected = null;
    this.render();
    this.cb.onSelectVersion?.(null);
  }

  render() {
    const d = this.doc;
    const btn = $("doc-version-btn");
    const label = $("doc-version-label");
    const bar = $("doc-version-bar");
    if (!d || !btn || !label || !bar) return;

    const count = Math.max(1, Number(d.version_count || this.fileVersions.length || 1));
    const cur = this.activeVersion();
    label.textContent = cur ? `v${cur.version_num}/${count}` : `v${count}`;
    btn.title = count > 1 ? t("docs.ver_history_count", { count }) : t("docs.ver_single_title");
    btn.setAttribute("aria-expanded", String(this.open));
    btn.classList.toggle("is-historical", Boolean(cur));

    bar.hidden = !this.open;
    if (!this.open) return;

    const cap = $("doc-version-bar-count");
    if (cap) cap.textContent = count === 1 ? t("docs.ver_count_one") : t("docs.ver_count_other", { count });
    this.renderList();
    this.renderHistActionBar();
  }

  renderList() {
    const list = $("doc-version-list");
    if (!list) return;
    list.replaceChildren();
    const activeNum = this.selected ? this.selected.version_num : Math.max(1, Number(this.doc?.version_count || 1));
    for (const fv of this.fileVersions) {
      list.append(this.buildVersionRow(fv, fv.version_num === activeNum));
    }
  }

  buildVersionRow(fv, isSelected) {
    const row = el("button", `doc-ver-row${isSelected ? " is-selected" : ""}`);
    row.type = "button";
    row.dataset.versionNum = String(fv.version_num);
    row.setAttribute("aria-current", isSelected ? "true" : "false");
    row.addEventListener("click", () => this.selectVersion(fv));

    const left = el("span", "doc-ver-row-left");
    left.append(el("span", "doc-ver-num mono", `v${fv.version_num}`));
    if (fv.is_current) left.append(el("span", "doc-ver-current", t("docs.ver_current")));
    const meta = formatVersionMeta(fv);
    if (meta) left.append(el("span", "doc-ver-meta", meta));
    row.append(left);

    const rightText = isSelected ? t("docs.ver_viewing") : fv.orig_name || "";
    row.append(el("span", isSelected ? "doc-ver-cue is-active" : "doc-ver-cue mono", rightText));
    return row;
  }

  renderHistActionBar() {
    const bar = $("doc-version-hist-bar");
    if (!bar) return;
    const cur = this.activeVersion();
    bar.hidden = !cur;
    if (!cur) return;
    $("doc-ver-viewing-label").textContent = cur.orig_name
      ? t("docs.ver_viewing_label", { num: cur.version_num, name: cur.orig_name })
      : t("docs.ver_viewing_short", { num: cur.version_num });
    $("doc-ver-download").textContent = t("docs.ver_download_num", { num: cur.version_num });
  }

  async uploadFile(file) {
    if (!this.doc || !file) return;
    const docId = this.doc.id;
    const prevCount = this.doc.version_count || 1;
    try {
      this.cb.onNotice?.("");
      const res = await docsApi.uploadVersion(docId, file);
      const next = res.document?.version_count || prevCount + 1;
      if (this.doc?.id === docId) {
        this.selected = null;
        this.open = true;
      }
      this.cb.onChanged?.({ msg: t("docs.ver_toast_uploaded", { num: next, name: file.name }) });
    } catch (err) {
      this.cb.onNotice?.(err.message);
    }
  }

  async downloadSelected() {
    const cur = this.activeVersion();
    if (!this.doc || !cur) return;
    const docId = this.doc.id;
    const fallbackName = cur.orig_name || this.doc.orig_name || "document";
    try {
      await docsApi.downloadVersion(docId, cur.version_num, fallbackName);
    } catch (err) {
      this.cb.onNotice?.(err.message);
    }
  }

  async restoreSelected() {
    const cur = this.activeVersion();
    if (!this.doc || !cur) return;
    const docId = this.doc.id;
    const prevCount = this.doc.version_count || 1;
    try {
      this.cb.onNotice?.("");
      const res = await docsApi.restoreVersion(docId, cur.version_num);
      const next = res.document?.version_count || prevCount + 1;
      if (this.doc?.id === docId) {
        this.selected = null;
      }
      this.cb.onChanged?.({ msg: t("docs.ver_toast_restored", { from: cur.version_num, to: next }) });
    } catch (err) {
      this.cb.onNotice?.(err.message);
    }
  }

  async splitAutoAttached() {
    if (!this.doc || !this.doc.version_count || this.doc.version_count < 2) return;
    const docId = this.doc.id;
    const num = this.doc.auto_attached_version || this.doc.version_count;
    try {
      this.cb.onNotice?.("");
      const res = await docsApi.splitVersion(docId, num);
      const msg = t("docs.ver_toast_split", { num });
      if (this.doc?.id !== docId) {
        this.cb.onChanged?.({ msg });
        return;
      }
      this.selected = null;
      this.open = false;
      this.cb.onOpenDoc?.(res.document?.id || docId, msg);
    } catch (err) {
      this.cb.onNotice?.(err.message);
    }
  }

  async resolveCandidate(action) {
    if (!this.doc) return;
    const docId = this.doc.id;
    try {
      this.cb.onNotice?.("");
      const res = await docsApi.resolveVersion(docId, action);
      const targetId = res.document?.id || docId;
      const msg =
        action === "attach"
          ? t("docs.ver_toast_attached", { num: res.document?.version_count || 2 })
          : t("docs.ver_toast_kept_separate");
      if (this.doc?.id !== docId) {
        this.cb.onChanged?.({ msg });
        return;
      }
      this.cb.onOpenDoc?.(targetId, msg);
    } catch (err) {
      this.cb.onNotice?.(err.message);
    }
  }
}

function fallbackVersions(d) {
  if (!d) return [];
  return [
    {
      document_id: d.id,
      version_num: Math.max(1, Number(d.version_count || 1)),
      is_current: true,
      orig_name: d.orig_name,
      file_ext: d.file_ext,
      size_bytes: d.size_bytes,
      page_count: d.page_count,
      has_preview: d.has_preview,
      pages: d.pages || [],
      summary: d.summary || "",
      note: d.version_note || "Initial version",
      created_at: d.updated_at || d.created_at || "",
    },
  ];
}

function formatVersionMeta(fv) {
  const parts = [];
  if (fv.created_at) parts.push(formatShortDate(fv.created_at));
  if (fv.size_bytes) parts.push(formatBytes(fv.size_bytes));
  if (fv.note && fv.note !== "Initial version") parts.push(fv.note);
  return parts.join(" · ");
}

function formatShortDate(iso) {
  if (!iso) return "";
  return String(iso).slice(0, 10);
}

function formatBytes(n) {
  const bytes = Number(n || 0);
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
