// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Calls to tona-app. Every request carries the X-Tona-App header the server demands; the session is an HttpOnly
// cookie, so no script ever holds a secret.

export class ApiError extends Error {
  constructor(status, code, message, data = null) {
    super(message);
    this.status = status;
    this.code = code;
    this.data = data;
  }
}

async function call(method, path, body, signal) {
  const init = { method, headers: { "X-Tona-App": "1" }, credentials: "same-origin", signal };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const res = await fetch(path, init);
  if (!res.ok) {
    throw await errorOf(res);
  }
  return res;
}

let formatStatusError = (status) => `tona-app answered ${status}`;

export function setStatusErrorFormatter(fn) {
  if (typeof fn === "function") {
    formatStatusError = fn;
  }
}

async function errorOf(res) {
  try {
    const body = await res.json();
    return new ApiError(res.status, body.error || "error", body.message || res.statusText, body);
  } catch {
    return new ApiError(res.status, "error", formatStatusError(res.status));
  }
}

async function json(method, path, body) {
  const res = await call(method, path, body);
  return res.status === 204 ? null : res.json();
}

export const api = {
  signIn: (token) => json("POST", "/api/session", { token }),
  session: () => json("GET", "/api/session"),
  signOut: () => json("DELETE", "/api/session"),
  engine: () => json("GET", "/api/engine"),
  status: () => json("GET", "/api/status"),
  engineStart: () => json("POST", "/api/engine/start", {}),
  engineStop: () => json("POST", "/api/engine/stop", { confirm: true }),
  engineYield: () => json("POST", "/api/engine/yield", {}),
  chats: () => json("GET", "/api/chats"),
  createChat: () => json("POST", "/api/chats", { title: "" }),
  chat: (id) => json("GET", `/api/chats/${encodeURIComponent(id)}`),
  rename: (id, title) => json("PATCH", `/api/chats/${encodeURIComponent(id)}`, { title }),
  compact: (id) => json("POST", `/api/chats/${encodeURIComponent(id)}/compact`, {}),
  setMessageScope: (id, index, scope) => json("PATCH", `/api/chats/${encodeURIComponent(id)}/messages/${index}/scope`, { scope }),
  setAttachmentScope: (id, index, attachmentIndex, scope) =>
    json("PATCH", `/api/chats/${encodeURIComponent(id)}/messages/${index}/scope`, { scope, attachment_index: attachmentIndex }),
  remove: (id) => json("DELETE", `/api/chats/${encodeURIComponent(id)}`),
  updateStatus: () => json("GET", "/api/update-status"),
  licenses: () => json("GET", "/api/licenses"),
  devicesInfo: () => json("GET", "/api/devices/info"),
  devices: () => json("GET", "/api/devices"),
  revokeDevice: (id) => json("DELETE", `/api/devices/${encodeURIComponent(id)}`),
  createPair: () => json("POST", "/api/pair/create", {}),
  revokeAllSessions: () => json("POST", "/api/sessions/revoke-all", {}),
  i18n: (locale = "") => json("GET", locale ? `/api/i18n?${q({ locale })}` : "/api/i18n"),
  settings: () => json("GET", "/api/settings"),
  updateSettings: (patch) => json("PATCH", "/api/settings", patch),
};

// search answers the search field with hits of every kind, a few per kind.
api.search = async (query, signal) => (await call("GET", `/api/search?${new URLSearchParams({ q: query })}`, undefined, signal)).json();

const q = (params) => new URLSearchParams(params).toString();

// The notes. Page paths travel in the query or the body, never in the URL path.
export const notesApi = {
  tree: () => json("GET", "/api/notes"),
  page: (path) => json("GET", `/api/notes/page?${q({ path })}`),
  create: (parent, name, text) => json("POST", "/api/notes/pages", { parent, name, text }),
  save: (path, text, rev) => json("PUT", "/api/notes/page", { path, text, rev }),
  setScope: (path, scope) => json("PATCH", `/api/notes/scope?${q({ path })}`, { scope }),
  rename: (path, name) => json("POST", "/api/notes/rename", { path, name }),
  move: (path, parent) => json("POST", "/api/notes/move", { path, parent }),
  remove: (path, children) => json("POST", "/api/notes/delete", { path, children }),
  versions: (path) => json("GET", `/api/notes/versions?${q({ path })}`),
  version: (path, id) => json("GET", `/api/notes/version?${q({ path, id })}`),
  restore: (path, version) => json("POST", "/api/notes/restore", { path, version }),
  journal: () => json("GET", "/api/notes/journal"),
  undo: () => json("POST", "/api/notes/undo", {}),
  untrash: (entry) => json("POST", "/api/notes/trash/restore", { entry }),
  chat: () => json("GET", "/api/notes/chat"),
  chatReset: () => json("POST", "/api/notes/chat/reset", {}),
  chatAnswer: (id, allow) => json("POST", "/api/notes/chat/answer", { id, allow }),
  undoTask: (task) => json("POST", "/api/notes/undo-task", { task }),
  attachSource: (path, source_id) => json("POST", "/api/notes/attach-source", { path, source_id }),
};

// Scheduled reminders, agent jobs and document deadlines (#290).
export const scheduledApi = {
  list: () => json("GET", "/api/scheduled"),
  parse: (text) => json("POST", "/api/scheduled/parse", { text }),
  create: (body) => json("POST", "/api/scheduled", body),
  update: (id, body) => json("PATCH", `/api/scheduled/${encodeURIComponent(id)}`, body),
  remove: (id) => json("DELETE", `/api/scheduled/${encodeURIComponent(id)}`),
  done: (id) => json("POST", `/api/scheduled/${encodeURIComponent(id)}/done`, {}),
  later: (id, minutes = 60) => json("POST", `/api/scheduled/${encodeURIComponent(id)}/later`, { minutes }),
  pause: (id, paused) => json("POST", `/api/scheduled/${encodeURIComponent(id)}/pause`, { paused }),
  dismissCatchUp: () => json("POST", "/api/scheduled/catch-up/dismiss", {}),
  resolveApproval: (id, allow) => json("POST", "/api/scheduled/approval", { id, allow }),
  runs: (id) => json("GET", `/api/scheduled/${encodeURIComponent(id)}/runs`),
  runNow: (id) => json("POST", `/api/scheduled/${encodeURIComponent(id)}/run`, {}),
  undoRun: (id, runId) => json("POST", `/api/scheduled/${encodeURIComponent(id)}/runs/${encodeURIComponent(runId)}/undo`, {}),
  agentStatus: () => json("GET", "/api/agent/status"),
  updateNotifications: (body) => json("POST", "/api/agent/notifications", body),
};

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
  async uploadFile(file) {
    const res = await fetch(`/api/documents?${q({ name: file.name })}`, {
      method: "POST",
      headers: { "X-Tona-App": "1", "Content-Type": "application/octet-stream" },
      credentials: "same-origin",
      body: file,
    });
    if (!res.ok) {
      throw await errorOf(res);
    }
    return res.json();
  },
  get: (id) => json("GET", `/api/documents/${encodeURIComponent(id)}`),
  previewUrl: (id, ver = 1) => {
    const base = `/api/documents/${encodeURIComponent(id)}/preview`;
    return ver > 1 ? `${base}?v=${Number(ver)}` : base;
  },
  pageUrl: (id, page, ver = 1) => {
    const base = `/api/documents/${encodeURIComponent(id)}/page/${Number(page)}`;
    return ver > 1 ? `${base}?v=${Number(ver)}` : base;
  },
  versions: (id) => json("GET", `/api/documents/${encodeURIComponent(id)}/versions`),
  async uploadVersion(id, file, note = "") {
    const form = new FormData();
    form.append("file", file, file.name || "document");
    if (note) form.append("note", note);
    const res = await fetch(`/api/documents/${encodeURIComponent(id)}/versions`, {
      method: "POST",
      headers: { "X-Tona-App": "1" },
      credentials: "same-origin",
      body: form,
    });
    if (!res.ok) {
      throw await errorOf(res);
    }
    return res.json();
  },
  versionPreviewUrl: (id, num, page = 1) => {
    const base = `/api/documents/${encodeURIComponent(id)}/versions/${Number(num)}/preview`;
    return page > 1 ? `${base}?page=${Number(page)}` : base;
  },
  async downloadVersion(id, num, name) {
    const res = await call("GET", `/api/documents/${encodeURIComponent(id)}/versions/${Number(num)}/download`);
    saveBlob(await res.blob(), name || "document");
  },
  restoreVersion: (id, num) => json("POST", `/api/documents/${encodeURIComponent(id)}/versions/${Number(num)}/restore`, {}),
  splitVersion: (id, num) => json("POST", `/api/documents/${encodeURIComponent(id)}/versions/${Number(num)}/split`, {}),
  resolveVersion: (id, action) => json("POST", `/api/documents/${encodeURIComponent(id)}/resolve-version`, { action }),
  async download(id, name) {
    const res = await call("GET", `/api/documents/${encodeURIComponent(id)}/download`);
    saveBlob(await res.blob(), name || "document");
  },
  patch: (id, patch) => json("PATCH", `/api/documents/${encodeURIComponent(id)}`, patch),
  setScope: (id, scope, scopeOwner = "") => json("PATCH", `/api/documents/${encodeURIComponent(id)}/scope`, { scope, scope_owner: scopeOwner }),
  file: (id) => json("POST", `/api/documents/${encodeURIComponent(id)}/file`, {}),
  retry: (id) => json("POST", `/api/documents/${encodeURIComponent(id)}/retry`, {}),
  undo: (id) => json("POST", `/api/documents/${encodeURIComponent(id)}/undo`, {}),
  remove: (id) => json("DELETE", `/api/documents/${encodeURIComponent(id)}`),
  updateSettings: (settings) => json("PATCH", "/api/documents/settings", settings),
  createFolder: (path) => json("POST", "/api/documents/folders", { path }),
  deleteFolder: (path) => json("DELETE", `/api/documents/folders?${q({ path })}`),
  reorgPropose: (instruction = "", history = []) => json("POST", "/api/documents/reorganize/propose", { instruction, history }),
  reorgApply: (moves, preferences = "") => json("POST", "/api/documents/reorganize/apply", { moves, preferences }),
  reorgUndo: (batchId = "") => json("POST", "/api/documents/reorganize/undo", { batch_id: batchId }),
  deadlines: () => json("GET", "/api/documents/deadlines"),
  async exportICS() {
    const res = await call("GET", "/api/documents/deadlines.ics");
    saveBlob(await res.blob(), "tona-deadlines.ics");
  },
  retention: () => json("GET", "/api/documents/retention"),
  updateRetention: (policies) => json("PUT", "/api/documents/retention", { policies }),
  resolveDuplicate: (id, action) => json("POST", `/api/documents/${encodeURIComponent(id)}/resolve-duplicate`, { action }),
  rules: () => json("GET", "/api/documents/rules"),
  createRule: (rule) => json("POST", "/api/documents/rules", rule),
  updateRule: (id, rule) => json("PUT", `/api/documents/rules/${encodeURIComponent(id)}`, rule),
  deleteRule: (id) => json("DELETE", `/api/documents/rules/${encodeURIComponent(id)}`),
  lineItems: (id) => json("GET", `/api/documents/${encodeURIComponent(id)}/line-items`),
  updateLineItems: (id, items) => json("PUT", `/api/documents/${encodeURIComponent(id)}/line-items`, { line_items: items }),
  query: (body) => json("POST", "/api/documents/query", body),
};

// Model offer and two-step licence-first download (#245, #244).
export const modelsApi = {
  list: () => json("GET", "/api/models"),
  recommend: (task = "") => json("GET", task ? `/api/models/recommend?${q({ task })}` : "/api/models/recommend"),
  job: () => json("GET", "/api/models/install"),
  preview: (id) => json("POST", "/api/models/install", { id, confirm: false }),
  install: (id) => json("POST", "/api/models/install", { id, confirm: true }),
  use: (id, force = false) => json("POST", "/api/models/use", { id, model: id, force }),
};

// Audio dictation and recording transcription (#47).
export const audioApi = {
  async transcribe(file, { language = "", diarize = false } = {}) {
    const form = new FormData();
    form.append("response_format", "verbose_json");
    if (language) {
      form.append("language", language);
    }
    if (diarize) {
      form.append("diarize", "true");
    }
    form.append("file", file, file.name || "recording.wav");
    const res = await fetch("/api/audio/transcriptions", {
      method: "POST",
      headers: { "X-Tona-App": "1" },
      credentials: "same-origin",
      body: form,
    });
    if (!res.ok) {
      throw await errorOf(res);
    }
    return res.json();
  },
};

// send posts a message (plus optional attachments and { force, reasoningEffort }) and calls onEvent for each SSE event.
export async function send(id, content, signal, onEvent, attachments = [], opts = false) {
  const { force = false, reasoningEffort = "" } = typeof opts === "boolean" ? { force: opts } : opts || {};
  const body = { content };
  if (attachments && attachments.length > 0) {
    body.attachments = attachments;
  }
  if (force) {
    body.force = true;
  }
  if (reasoningEffort) {
    body.reasoning_effort = reasoningEffort;
  }
  return stream(`/api/chats/${encodeURIComponent(id)}/messages`, body, signal, onEvent);
}

// stream posts a JSON body and calls onEvent(name, data) for each server-sent event of the answer.
export async function stream(path, body, signal, onEvent) {
  const res = await call("POST", path, body, signal);
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      let end;
      while ((end = buffer.indexOf("\n\n")) >= 0) {
        dispatch(buffer.slice(0, end), onEvent);
        buffer = buffer.slice(end + 2);
      }
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

function dispatch(block, onEvent) {
  let name = "message";
  const data = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event: ")) {
      name = line.slice(7);
    } else if (line.startsWith("data: ")) {
      data.push(line.slice(6));
    }
  }
  if (data.length > 0) {
    onEvent(name, JSON.parse(data.join("\n")));
  }
}

// Sources: IDs travel in the URL path (32 hex digits); uploaded files travel as raw binary bodies.
const sid = (id) => encodeURIComponent(id);

export const sourcesApi = {
  list: (query, kind) => json("GET", `/api/sources?${q({ q: query, kind })}`),
  get: (id) => json("GET", `/api/sources/${sid(id)}`),
  text: (id) => json("GET", `/api/sources/${sid(id)}/text`),
  keep: (id, keep) => json("PUT", `/api/sources/${sid(id)}/keep`, { keep }),
  setScope: (id, scope, scopeOwner = "") => json("PATCH", `/api/sources/${sid(id)}/scope`, { scope, scope_owner: scopeOwner }),
  remove: (id) => json("DELETE", `/api/sources/${sid(id)}`),
  settings: () => json("GET", "/api/sources/settings"),
  setForget: (days) => json("PUT", "/api/sources/settings", { forget_days: days }),
  sheets: (id) => json("GET", `/api/sources/${sid(id)}/sheets`),
  async upload(file) {
    const res = await fetch(`/api/sources?${q({ name: file.name })}`, {
      method: "POST",
      headers: { "X-Tona-App": "1", "Content-Type": "application/octet-stream" },
      credentials: "same-origin",
      body: file,
    });
    if (!res.ok) {
      throw await errorOf(res);
    }
    return res.json();
  },
  // download saves the stored original as a browser download, never rendered on this origin.
  async download(id, name) {
    const res = await call("GET", `/api/sources/${sid(id)}/original`);
    saveBlob(await res.blob(), name);
  },
};

export function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

// Canvas of a chat. IDs are generated by the app (hex) and travel in the URL path.
const cv = (chat, widget = "") => `/api/chats/${sid(chat)}/canvas${widget ? `/${sid(widget)}` : ""}`;

export const canvasApi = {
  list: (chat) => json("GET", cv(chat)),
  add: (chat, body) => json("POST", cv(chat), body),
  edit: (chat, widget, body) => json("PUT", cv(chat, widget), body),
  remove: (chat, widget) => json("DELETE", cv(chat, widget)),
  move: (chat, widget, to) => json("POST", `${cv(chat, widget)}/move`, { to }),
  undelete: (chat, widget) => json("POST", `${cv(chat, widget)}/undelete`, {}),
  versions: (chat, widget) => json("GET", `${cv(chat, widget)}/versions`),
  restore: (chat, widget, version) => json("POST", `${cv(chat, widget)}/restore`, { version }),
  createChart: (chat, body) => json("POST", `${cv(chat)}/chart`, body),
  updateChart: (chat, widget, body) => json("PUT", `${cv(chat, widget)}/chart`, body),
  insertChartNote: (chat, widget, body) => json("POST", `${cv(chat, widget)}/insert-note`, body),
  fireClock: (chat, widget) => json("POST", `${cv(chat, widget)}/clock/fire`, {}),
  async exportChart(chat, widget, ext, filename, theme = "") {
    const qs = theme ? `?${q({ theme })}` : "";
    const res = await call("GET", `${cv(chat, widget)}/chart.${ext}${qs}`);
    saveBlob(await res.blob(), filename);
  },
};

// mediaUrl serves an image or audio source by ID without exposing a filename.
export const mediaUrl = (source) => `/media/${sid(source)}`;

// Web search approval and automatic-skip settings (#106).
export const webSearchApi = {
  settings: () => json("GET", "/api/web-search/settings"),
  setSettings: (autoApprove) => json("PUT", "/api/web-search/settings", { auto_approve_search: autoApprove }),
  resolve: (id, body) => json("POST", `/api/web-search/approvals/${sid(id)}`, body),
};

// Workspace knowledge graph (#638) and Lookback v2 ledger compatibility (#113, #74).
export const knowledgeApi = {
  list: (kind = "", query = "") => {
    const params = {};
    if (kind && kind !== "all") {
      params.kind = kind;
    }
    if (query) {
      params.q = query;
    }
    const qs = q(params);
    return json("GET", qs ? `/api/knowledge?${qs}` : "/api/knowledge");
  },
  entity: (id) => json("GET", `/api/knowledge/entities/${sid(id)}`),
  pin: (id) => json("POST", `/api/knowledge/entities/${sid(id)}/pin`, {}),
  ask: (query, entityID = "") => json("POST", "/api/knowledge/ask", entityID ? { query, entity_id: entityID } : { query }),
  rebuild: () => json("POST", "/api/knowledge/rebuild", {}),
  reset: (rebuild = false) => json("POST", "/api/knowledge/reset", { rebuild }),
  async exportJSON() {
    const res = await call("GET", "/api/knowledge/export");
    saveBlob(await res.blob(), "tona-knowledge.json");
  },
  graph: (includePersisted = true) => json("GET", `/api/knowledge/graph?include_persisted=${includePersisted ? "1" : "0"}`),
  mutateItem: (session, id, action) => json("POST", "/api/knowledge/ledger/item", { session, id, action }),
};

// Folder batch background jobs (#61).
export const batchJobsApi = {
  preview: (body) => json("POST", "/api/batch-jobs/preview", body),
  list: () => json("GET", "/api/batch-jobs"),
  create: (body) => json("POST", "/api/batch-jobs", body),
  get: (id, status = "all") => json("GET", `/api/batch-jobs/${sid(id)}?${q({ status: status === "all" ? "" : status })}`),
  pause: (id) => json("POST", `/api/batch-jobs/${sid(id)}/pause`, {}),
  resume: (id) => json("POST", `/api/batch-jobs/${sid(id)}/resume`, {}),
  cancel: (id) => json("POST", `/api/batch-jobs/${sid(id)}/cancel`, {}),
  retry: (id) => json("POST", `/api/batch-jobs/${sid(id)}/retry`, {}),
  remove: (id) => json("DELETE", `/api/batch-jobs/${sid(id)}`),
};

// Unified Workspace Todos (#637).
export const todosApi = {
  list: (view = "today", list = "") => {
    const params = { view };
    if (list) params.list = list;
    return json("GET", `/api/todos?${q(params)}`);
  },
  create: (body) => json("POST", "/api/todos", body),
  update: (id, body) => json("PATCH", `/api/todos/${sid(id)}`, body),
  toggle: (id) => json("POST", `/api/todos/${sid(id)}/toggle`, {}),
  remove: (id) => json("DELETE", `/api/todos/${sid(id)}`),
  restore: (todo) => json("POST", "/api/todos/restore", todo),
  createList: (name) => json("POST", "/api/todos/lists", { name }),
  proposePlan: (body) => json("POST", "/api/todos/plan/propose", body),
  applyPlan: (body) => json("POST", "/api/todos/plan/apply", body),
  askList: (body, signal, onEvent) => stream("/api/todos/ask", body, signal, onEvent),
  ask: (id, body, signal, onEvent) => stream(`/api/todos/${sid(id)}/ask`, body, signal, onEvent),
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
    return name;
  },
  verifyFolderFile: (filename, passphrase = "") =>
    json("POST", "/api/backup/verify", passphrase ? { filename, passphrase } : { filename }),
  restoreFolderFile: (filename, passphrase = "") =>
    json("POST", "/api/backup/restore", passphrase ? { filename, passphrase, confirm: true } : { filename, confirm: true }),
  verifyRemoteFile: (filename, passphrase = "") =>
    json("POST", "/api/backup/remote/verify", passphrase ? { filename, passphrase } : { filename }),
  restoreRemoteFile: (filename, passphrase = "") =>
    json("POST", "/api/backup/remote/restore", passphrase ? { filename, passphrase, confirm: true } : { filename, confirm: true }),
  async verifyUpload(file, passphrase = "") {
    const form = new FormData();
    form.append("file", file, file.name || "backup.zip");
    if (passphrase) form.append("passphrase", passphrase);
    const res = await fetch("/api/backup/verify", {
      method: "POST",
      headers: { "X-Tona-App": "1" },
      credentials: "same-origin",
      body: form,
    });
    if (!res.ok) throw await errorOf(res);
    return res.json();
  },
  async restoreUpload(file, passphrase = "") {
    const form = new FormData();
    form.append("file", file, file.name || "backup.zip");
    form.append("confirm", "true");
    if (passphrase) form.append("passphrase", passphrase);
    const res = await fetch("/api/backup/restore", {
      method: "POST",
      headers: { "X-Tona-App": "1" },
      credentials: "same-origin",
      body: form,
    });
    if (!res.ok) throw await errorOf(res);
    return res.json();
  },
};
