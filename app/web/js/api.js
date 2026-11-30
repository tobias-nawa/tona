// Calls to tona-app. Every request carries the X-Tona-App header the server demands; the session is an HttpOnly
// cookie, so no script ever holds a secret.

export class ApiError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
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

async function errorOf(res) {
  try {
    const body = await res.json();
    return new ApiError(res.status, body.error || "error", body.message || res.statusText);
  } catch {
    return new ApiError(res.status, "error", `tona-app answered ${res.status}`);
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
  chats: () => json("GET", "/api/chats"),
  createChat: () => json("POST", "/api/chats", { title: "" }),
  chat: (id) => json("GET", `/api/chats/${encodeURIComponent(id)}`),
  rename: (id, title) => json("PATCH", `/api/chats/${encodeURIComponent(id)}`, { title }),
  remove: (id) => json("DELETE", `/api/chats/${encodeURIComponent(id)}`),
};

// send posts a message and calls onEvent(name, data) for each server-sent event of the answer.
export async function send(id, content, signal, onEvent) {
  const res = await call("POST", `/api/chats/${encodeURIComponent(id)}/messages`, { content }, signal);
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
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
