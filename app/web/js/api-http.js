// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared HTTP, SSE, multipart, and blob download transport helpers for tona-app API clients.
import { readSSEStream } from "./sse.js";
import { announce } from "./tab-sync.js";

export class ApiError extends Error {
  constructor(status, code, message, data = null) {
    super(message);
    this.status = status;
    this.code = code;
    this.data = data;
  }
}

let formatStatusError = (status) => `tona-app answered ${status}`;

export function setStatusErrorFormatter(fn) {
  if (typeof fn === "function") {
    formatStatusError = fn;
  }
}

let formatUnreachable = () => "tona-app is not running.";

export function setUnreachableFormatter(fn) {
  if (typeof fn === "function") {
    formatUnreachable = fn;
  }
}

// send is fetch for tona-app: a network failure means the app is not running (a restart, a crash). It becomes one plain
// error and one event, so no panel shows the browser's "Failed to fetch" and the page can offer a retry.
async function send(path, init) {
  try {
    const res = await fetch(path, init);
    if (res.ok && init?.method && init.method !== "GET") announce(path);
    return res;
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    window.dispatchEvent(new CustomEvent("tona:app-unreachable"));
    throw new ApiError(0, "app_unreachable", formatUnreachable());
  }
}

export const q = (params) => new URLSearchParams(params).toString();
export const sid = (id) => encodeURIComponent(id);

export async function errorOf(res) {
  try {
    const body = await res.json();
    if (res.status === 401 && body.error === "signed_out") window.dispatchEvent(new CustomEvent("tona:signed-out"));
    return new ApiError(res.status, body.error || "error", body.message || res.statusText, body);
  } catch {
    return new ApiError(res.status, "error", formatStatusError(res.status));
  }
}

export async function call(method, path, body, signal) {
  const init = { method, headers: { "X-Tona-App": "1" }, credentials: "same-origin", signal };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const res = await send(path, init);
  if (!res.ok) {
    throw await errorOf(res);
  }
  return res;
}

// sendKeepalive dispatches a best-effort request with keepalive so it can outlive page unload.
export function sendKeepalive(method, path) {
  const init = { method, headers: { "X-Tona-App": "1" }, credentials: "same-origin", keepalive: true };
  fetch(path, init).catch(() => {});
}

export async function json(method, path, body, signal) {
  const res = await call(method, path, body, signal);
  return res.status === 204 ? null : res.json();
}

export async function postRaw(path, body, contentType = "application/octet-stream") {
  const res = await send(path, {
    method: "POST",
    headers: { "X-Tona-App": "1", "Content-Type": contentType },
    credentials: "same-origin",
    body,
  });
  if (!res.ok) {
    throw await errorOf(res);
  }
  return res.json();
}

export async function postForm(path, form, signal) {
  const res = await send(path, {
    method: "POST",
    headers: { "X-Tona-App": "1" },
    credentials: "same-origin",
    body: form,
    signal,
  });
  if (!res.ok) {
    throw await errorOf(res);
  }
  return res.json();
}

// stream posts a JSON body and calls onEvent(name, data) for each server-sent event of the answer.
export async function stream(path, body, signal, onEvent) {
  const res = await call("POST", path, body, signal);
  await readSSEStream(res.body, onEvent);
}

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
