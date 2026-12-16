// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Documents workspace and workspace backup API clients.
import { call, json, postForm, postRaw, q, saveBlob, sid } from "./api-http.js";

// Documents workspace: hierarchical folders, auto-sort, versions, deadlines, duplicates, and AI reorganize.
export const docsApi = {
  list: (view, folder, type) => {
    const params = {};
    if (view) params.view = view;
    if (folder) params.folder = folder;
    if (type) params.type = type;
    const qs = q(params);
    return json("GET", qs ? `/api/documents?${qs}` : "/api/documents");
  },
  upload: (filename, contentBase64) => json("POST", "/api/documents", { filename, content_base64: contentBase64 }),
  uploadFile: (file) => postRaw(`/api/documents?${q({ name: file.name })}`, file),
  get: (id) => json("GET", `/api/documents/${sid(id)}`),
  previewUrl: (id, ver = 1) => {
    const base = `/api/documents/${sid(id)}/preview`;
    return ver > 1 ? `${base}?v=${Number(ver)}` : base;
  },
  pageUrl: (id, page, ver = 1) => {
    const base = `/api/documents/${sid(id)}/page/${Number(page)}`;
    return ver > 1 ? `${base}?v=${Number(ver)}` : base;
  },
  versions: (id) => json("GET", `/api/documents/${sid(id)}/versions`),
  uploadVersion(id, file, note = "") {
    const form = new FormData();
    form.append("file", file, file.name || "document");
    if (note) form.append("note", note);
    return postForm(`/api/documents/${sid(id)}/versions`, form);
  },
  versionPreviewUrl: (id, num, page = 1) => {
    const base = `/api/documents/${sid(id)}/versions/${Number(num)}/preview`;
    return page > 1 ? `${base}?page=${Number(page)}` : base;
  },
  async downloadVersion(id, num, name) {
    const res = await call("GET", `/api/documents/${sid(id)}/versions/${Number(num)}/download`);
    saveBlob(await res.blob(), name || "document");
  },
  restoreVersion: (id, num) => json("POST", `/api/documents/${sid(id)}/versions/${Number(num)}/restore`, {}),
  splitVersion: (id, num) => json("POST", `/api/documents/${sid(id)}/versions/${Number(num)}/split`, {}),
  resolveVersion: (id, action) => json("POST", `/api/documents/${sid(id)}/resolve-version`, { action }),
  async download(id, name) {
    const res = await call("GET", `/api/documents/${sid(id)}/download`);
    saveBlob(await res.blob(), name || "document");
  },
  patch: (id, patch) => json("PATCH", `/api/documents/${sid(id)}`, patch),
  setScope: (id, scope, scopeOwner = "") =>
    json("PATCH", `/api/documents/${sid(id)}/scope`, { scope, scope_owner: scopeOwner }),
  file: (id) => json("POST", `/api/documents/${sid(id)}/file`, {}),
  retry: (id) => json("POST", `/api/documents/${sid(id)}/retry`, {}),
  undo: (id) => json("POST", `/api/documents/${sid(id)}/undo`, {}),
  remove: (id) => json("DELETE", `/api/documents/${sid(id)}`),
  updateSettings: (settings) => json("PATCH", "/api/documents/settings", settings),
  createFolder: (path) => json("POST", "/api/documents/folders", { path }),
  deleteFolder: (path) => json("DELETE", `/api/documents/folders?${q({ path })}`),
  reorgPropose: (instruction = "", history = []) =>
    json("POST", "/api/documents/reorganize/propose", { instruction, history }),
  reorgApply: (moves, preferences = "") => json("POST", "/api/documents/reorganize/apply", { moves, preferences }),
  reorgUndo: (batchId = "") => json("POST", "/api/documents/reorganize/undo", { batch_id: batchId }),
  deadlines: () => json("GET", "/api/documents/deadlines"),
  async exportICS() {
    const res = await call("GET", "/api/documents/deadlines.ics");
    saveBlob(await res.blob(), "tona-deadlines.ics");
  },
  retention: () => json("GET", "/api/documents/retention"),
  updateRetention: (policies) => json("PUT", "/api/documents/retention", { policies }),
  resolveDuplicate: (id, action) => json("POST", `/api/documents/${sid(id)}/resolve-duplicate`, { action }),
  rules: () => json("GET", "/api/documents/rules"),
  createRule: (rule) => json("POST", "/api/documents/rules", rule),
  updateRule: (id, rule) => json("PUT", `/api/documents/rules/${sid(id)}`, rule),
  deleteRule: (id) => json("DELETE", `/api/documents/rules/${sid(id)}`),
  lineItems: (id) => json("GET", `/api/documents/${sid(id)}/line-items`),
  updateLineItems: (id, items) => json("PUT", `/api/documents/${sid(id)}/line-items`, { line_items: items }),
  query: (body) => json("POST", "/api/documents/query", body),
};

// Workspace backup, verification, restore, and local/remote backup targets (#680, #681).
export const backupApi = {
  config: () => json("GET", "/api/backup/config"),
  updateConfig: (body) => json("PATCH", "/api/backup/config", body),
  runNow: (passphrase = "") => json("POST", "/api/backup/run", passphrase ? { passphrase } : {}),
  archives: () => json("GET", "/api/backup/archives"),
  testRemote: (body) => json("POST", "/api/backup/remote/test", body),
  createInFolder: (passphrase = "") =>
    json("POST", "/api/backup/create", passphrase ? { mode: "folder", passphrase } : { mode: "folder" }),
  async download(passphrase = "") {
    const body = passphrase ? { mode: "download", passphrase } : { mode: "download" };
    const res = await call("POST", "/api/backup/create", body);
    const name = res.headers.get("X-Backup-Filename") || (passphrase ? "tona-backup.tona-backup" : "tona-backup.zip");
    saveBlob(await res.blob(), name);
    let warning = "";
    if (Number(res.headers.get("X-Backup-Warnings")) > 0) {
      try {
        warning = decodeURIComponent(res.headers.get("X-Backup-Warning-Summary") || "");
      } catch {
        warning = "";
      }
    }
    return { name, warning };
  },
  verifyFolderFile: (filename, passphrase = "") =>
    json("POST", "/api/backup/verify", passphrase ? { filename, passphrase } : { filename }),
  restoreFolderFile: (filename, passphrase = "") =>
    json("POST", "/api/backup/restore", passphrase ? { filename, passphrase, confirm: true } : { filename, confirm: true }),
  verifyRemoteFile: (filename, passphrase = "") =>
    json("POST", "/api/backup/remote/verify", passphrase ? { filename, passphrase } : { filename }),
  restoreRemoteFile: (filename, passphrase = "") =>
    json(
      "POST",
      "/api/backup/remote/restore",
      passphrase ? { filename, passphrase, confirm: true } : { filename, confirm: true },
    ),
  verifyUpload(file, passphrase = "") {
    const form = new FormData();
    form.append("file", file, file.name || "backup.zip");
    if (passphrase) form.append("passphrase", passphrase);
    return postForm("/api/backup/verify", form);
  },
  restoreUpload(file, passphrase = "") {
    const form = new FormData();
    form.append("file", file, file.name || "backup.zip");
    form.append("confirm", "true");
    if (passphrase) form.append("passphrase", passphrase);
    return postForm("/api/backup/restore", form);
  },
};
