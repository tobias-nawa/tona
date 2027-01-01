// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Calls to tona-app. Every request carries the X-Tona-App header the server demands; the session is an HttpOnly
// cookie, so no script ever holds a secret.
import { ApiError, call, json, postForm, postRaw, q, saveBlob, sendKeepalive, setStatusErrorFormatter, setUnreachableFormatter, sid, stream } from "./api-http.js";
import { backupApi, docsApi } from "./api-documents.js";

export { ApiError, backupApi, docsApi, saveBlob, setStatusErrorFormatter, setUnreachableFormatter, stream };

export const api = {
  signIn: (token) => json("POST", "/api/session", { token }),
  session: () => json("GET", "/api/session"),
  signOut: () => json("DELETE", "/api/session"),
  engine: () => json("GET", "/api/engine"),
  status: () => json("GET", "/api/status"),
  engineState: () => json("GET", "/api/engine/state"),
  engineStart: () => json("POST", "/api/engine/start", {}),
  engineStop: () => json("POST", "/api/engine/stop", { confirm: true }),
  engineYield: () => json("POST", "/api/engine/yield", {}),
  chats: () => json("GET", "/api/chats"),
  createChat: () => json("POST", "/api/chats", { title: "" }),
  chat: (id, signal) => json("GET", `/api/chats/${sid(id)}`, undefined, signal),
  rename: (id, title) => json("PATCH", `/api/chats/${sid(id)}`, { title }),
  compact: (id) => json("POST", `/api/chats/${sid(id)}/compact`, {}),
  // expect is { role, time } of the stored message; the server answers 409 message_changed when the index moved.
  setMessageScope: (id, index, scope, expect) =>
    json("PATCH", `/api/chats/${sid(id)}/messages/${index}/scope`, expect ? { scope, expect } : { scope }),
  setAttachmentScope: (id, index, attachmentIndex, scope, expect) =>
    json("PATCH", `/api/chats/${sid(id)}/messages/${index}/scope`, { scope, attachment_index: attachmentIndex, ...(expect ? { expect } : {}) }),
  remove: (id) => json("DELETE", `/api/chats/${sid(id)}`),
  updateStatus: () => json("GET", "/api/update-status"),
  licenses: () => json("GET", "/api/licenses"),
  devicesInfo: () => json("GET", "/api/devices/info"),
  devices: () => json("GET", "/api/devices"),
  revokeDevice: (id) => json("DELETE", `/api/devices/${sid(id)}`),
  createPair: () => json("POST", "/api/pair/create", {}),
  revokeAllSessions: () => json("POST", "/api/sessions/revoke-all", {}),
  i18n: (locale = "") => json("GET", locale ? `/api/i18n?${q({ locale })}` : "/api/i18n"),
  settings: () => json("GET", "/api/settings"),
  updateSettings: (patch) => json("PATCH", "/api/settings", patch),
};

// search answers the search field with hits of every kind, a few per kind.
// opts.kinds ("note") and opts.limit narrow it to one kind and a longer list.
api.search = async (query, signal, opts = {}) => (await call("GET", `/api/search?${q({ q: query, ...opts })}`, undefined, signal)).json();

// The notes. Page paths travel in the query or the body, never in the URL path.
export const notesApi = {
  tree: () => json("GET", "/api/notes"),
  page: (path) => json("GET", `/api/notes/page?${q({ path })}`),
  create: (parent, name, text, scope = "") =>
    json("POST", "/api/notes/pages", scope ? { parent, name, text, scope } : { parent, name, text }),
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
  chat: (page = "") => json("GET", page ? `/api/notes/chat?${q({ page })}` : "/api/notes/chat"),
  chatSend: (page, content, signal, onEvent) => stream("/api/notes/chat", { page, content }, signal, onEvent),
  chatReset: (page = "") => json("POST", "/api/notes/chat/reset", page ? { page } : {}),
  chatAnswer: (id, allow) => json("POST", "/api/notes/chat/answer", { id, allow }),
  undoTask: (task) => json("POST", "/api/notes/undo-task", { task }),
  attachSource: (path, source_id) => json("POST", "/api/notes/attach-source", { path, source_id }),
};

// Scheduled reminders, agent jobs and document deadlines (#290).
export const scheduledApi = {
  list: () => json("GET", "/api/scheduled"),
  parse: (text) => json("POST", "/api/scheduled/parse", { text }),
  create: (body) => json("POST", "/api/scheduled", body),
  update: (id, body) => json("PATCH", `/api/scheduled/${sid(id)}`, body),
  remove: (id) => json("DELETE", `/api/scheduled/${sid(id)}`),
  done: (id) => json("POST", `/api/scheduled/${sid(id)}/done`, {}),
  later: (id, minutes = 60) => json("POST", `/api/scheduled/${sid(id)}/later`, { minutes }),
  pause: (id, paused) => json("POST", `/api/scheduled/${sid(id)}/pause`, { paused }),
  dismissCatchUp: () => json("POST", "/api/scheduled/catch-up/dismiss", {}),
  resolveApproval: (id, allow) => json("POST", "/api/scheduled/approval", { id, allow }),
  runs: (id) => json("GET", `/api/scheduled/${sid(id)}/runs`),
  runNow: (id) => json("POST", `/api/scheduled/${sid(id)}/run`, {}),
  undoRun: (id, runId) => json("POST", `/api/scheduled/${sid(id)}/runs/${sid(runId)}/undo`, {}),
  agentStatus: () => json("GET", "/api/agent/status"),
  updateNotifications: (body) => json("POST", "/api/agent/notifications", body),
};

// Model offer and two-step licence-first download (#245, #244).
export const modelsApi = {
  // fresh: skip the server's short cache, for the moment the engine changed state
  list: (fresh = false) => json("GET", fresh ? "/api/models?fresh=1" : "/api/models"),
  recommend: (task = "") => json("GET", task ? `/api/models/recommend?${q({ task })}` : "/api/models/recommend"),
  job: () => json("GET", "/api/models/install"),
  preview: (id) => json("POST", "/api/models/install", { id, confirm: false }),
  install: (id) => json("POST", "/api/models/install", { id, confirm: true }),
  use: (id, force = false) => json("POST", "/api/models/use", { id, model: id, force }),
};

// Audio dictation and recording transcription (#47). When the engine cannot read the format on this system (AAC on
// Linux), the page decodes the file in the browser and sends a 16 kHz mono WAV instead.
export const audioApi = {
  async transcribe(file, { language = "", diarize = false, signal, onProgress } = {}) {
    try {
      return await postAudio(file, { language, diarize, signal });
    } catch (err) {
      if (err?.code !== "unsupported_audio_format") throw err;
      const { decodeToWav16k, BrowserDecodeError } = await import("./audio-browser-decode.js");
      let wav;
      try {
        wav = await decodeToWav16k(file, { signal, onProgress });
      } catch (decodeErr) {
        if (decodeErr instanceof BrowserDecodeError) throw new ApiError(415, "unsupported_audio_format", `${err.message} ${decodeErr.message}`);
        throw decodeErr;
      }
      return postAudio(wav, { language, diarize, signal });
    }
  },
};

function postAudio(file, { language, diarize, signal }) {
  const form = new FormData();
  form.append("response_format", "verbose_json");
  if (language) {
    form.append("language", language);
  }
  if (diarize) {
    form.append("diarize", "true");
  }
  form.append("file", file, file.name || "recording.wav");
  return postForm("/api/audio/transcriptions", form, signal);
}

// send posts a message (plus optional attachments and { force, reasoningEffort, scope }) and calls onEvent for each SSE event.
export async function send(id, content, signal, onEvent, attachments = [], opts = false) {
  const { force = false, reasoningEffort = "", scope = "" } = typeof opts === "boolean" ? { force: opts } : opts || {};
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
  if (scope) {
    body.scope = scope;
  }
  return stream(`/api/chats/${sid(id)}/messages`, body, signal, onEvent);
}

// Sources: IDs travel in the URL path (32 hex digits); uploaded files travel as raw binary bodies.
export const sourcesApi = {
  list: (query, kind, owner = "") => {
    const params = { q: query, kind };
    if (owner) {
      params.owner = owner;
    }
    return json("GET", `/api/sources?${q(params)}`);
  },
  get: (id) => json("GET", `/api/sources/${sid(id)}`),
  text: (id) => json("GET", `/api/sources/${sid(id)}/text`),
  keep: (id, keep) => json("PUT", `/api/sources/${sid(id)}/keep`, { keep }),
  setScope: (id, scope, scopeOwner = "") =>
    json("PATCH", `/api/sources/${sid(id)}/scope`, { scope, scope_owner: scopeOwner }),
  remove: (id) => json("DELETE", `/api/sources/${sid(id)}`),
  settings: () => json("GET", "/api/sources/settings"),
  setForget: (days) => json("PUT", "/api/sources/settings", { forget_days: days }),
  sheets: (id, chatId = "") =>
    json("GET", chatId ? `/api/sources/${sid(id)}/sheets?${q({ chat_id: chatId })}` : `/api/sources/${sid(id)}/sheets`),
  upload: (file, opts = {}) => {
    const params = { name: file.name };
    if (opts?.scope) {
      params.scope = opts.scope;
    }
    if (opts?.scopeOwner) {
      params.scope_owner = opts.scopeOwner;
    }
    return postRaw(`/api/sources?${q(params)}`, file);
  },
  originalUrl: (id) => `/api/sources/${sid(id)}/original`,
  // download saves the stored original as a browser download, never rendered on this origin.
  async download(id, name) {
    const res = await call("GET", sourcesApi.originalUrl(id));
    saveBlob(await res.blob(), name);
  },
};

// Canvas of a chat. IDs are generated by the app (hex) and travel in the URL path.
const cv = (chat, widget = "") => `/api/chats/${sid(chat)}/canvas${widget ? `/${sid(widget)}` : ""}`;

export const canvasApi = {
  list: (chat, signal) => json("GET", cv(chat), undefined, signal),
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

// Web search approval, auto-approve, and disable settings (#106).
export const webSearchApi = {
  settings: () => json("GET", "/api/web-search/settings"),
  setSettings: (autoApprove, disabled = false) =>
    json("PUT", "/api/web-search/settings", { auto_approve_search: Boolean(autoApprove), disabled: Boolean(disabled) }),
  resolve: (id, body) => json("POST", `/api/web-search/approvals/${sid(id)}`, body),
};

// Workspace knowledge graph (#638) and Lookback v2 ledger compatibility (#113, #74).
export const knowledgeApi = {
  list: (kind = "", query = "") => {
    const params = {};
    if (kind && kind !== "all") params.kind = kind;
    if (query) params.q = query;
    const qs = q(params);
    return json("GET", qs ? `/api/knowledge?${qs}` : "/api/knowledge");
  },
  entity: (id) => json("GET", `/api/knowledge/entities/${sid(id)}`),
  pin: (id) => json("POST", `/api/knowledge/entities/${sid(id)}/pin`, {}),
  ask: (query, entityID = "") =>
    json("POST", "/api/knowledge/ask", entityID ? { query, entity_id: entityID } : { query }),
  rebuild: () => json("POST", "/api/knowledge/rebuild", {}),
  reset: (rebuild = false) => json("POST", "/api/knowledge/reset", { rebuild }),
  async exportJSON() {
    const res = await call("GET", "/api/knowledge/export");
    saveBlob(await res.blob(), "tona-knowledge.json");
  },
  graph: (includePersisted = true) =>
    json("GET", `/api/knowledge/graph?include_persisted=${includePersisted ? "1" : "0"}`),
  mutateItem: (session, id, action) => json("POST", "/api/knowledge/ledger/item", { session, id, action }),
};

// Project memory (#1642): the lasting rules and decisions of one project. Entries are user data, always text.
const mem = (key) => `/api/memory/projects/${sid(key)}`;
export const memoryApi = {
  projects: () => json("GET", "/api/memory/projects"),
  get: (key) => json("GET", mem(key)),
  setEnabled: (key, enabled) => json("PUT", mem(key), { enabled }),
  add: (key, kind, text) => json("POST", `${mem(key)}/entries`, { kind, text }),
  edit: (key, id, text) => json("PATCH", `${mem(key)}/entries/${sid(id)}`, { text }),
  makeSure: (key, id) => json("PATCH", `${mem(key)}/entries/${sid(id)}`, { strength: "sure" }),
  setDefault: (enabled) => json("PUT", "/api/memory/default", { enabled }),
  remove: (key, id) => json("DELETE", `${mem(key)}/entries/${sid(id)}`),
  // removeNow is the delete sent when the page closes: keepalive lets the request outlive the page.
  removeNow: (key, id) => sendKeepalive("DELETE", `${mem(key)}/entries/${sid(id)}`),
  removeAll: (key) => json("DELETE", mem(key)),
  preview: (key, text) => json("POST", `${mem(key)}/preview`, { text }),
  adopt: (key, from) => json("POST", `${mem(key)}/adopt`, { from }),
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
