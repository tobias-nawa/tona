// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Scope toggles name a message by position, which moves when a paired device appends a turn or compaction inserts a
// summary. Every toggle therefore also sends the stored role and time of the message it rendered, and the server
// answers 409 message_changed instead of changing a different message.
import { api } from "./api.js";
import { t } from "./i18n.js";

// scopeIdentity returns the expect object for a stored message, or null when the message has no stored time yet.
export function scopeIdentity(m) {
  return m && m.role && m.time ? { role: m.role, time: m.time } : null;
}

// guardedScope runs one scope request. On 409 message_changed it reloads the chat and tells the user nothing was
// changed; any other error is shown as is. It resolves true when the server applied the change.
export async function guardedScope(request, { chatId, notice, reload }) {
  try {
    await request();
    return true;
  } catch (e) {
    if (e?.status === 409 && e.code === "message_changed") {
      await reload(chatId);
      notice(t("chat.scope_changed"));
    } else {
      notice(e?.message || String(e));
    }
    return false;
  }
}

// scopeHandlers returns the message and attachment toggles for one message. `at` is called per click and returns
// { index, expect } (the position and identity known now), or null while the server has not stored the message yet.
export function scopeHandlers(chatId, at, ctx) {
  const run = (call) => {
    const pos = at();
    if (!pos || !pos.expect) return Promise.resolve(false);
    return guardedScope(() => call(pos), { chatId, ...ctx });
  };
  return {
    onToggleScope: (sc) => run((p) => api.setMessageScope(chatId, p.index, sc, p.expect)),
    onToggleAttachmentScope: (ai, sc) => run((p) => api.setAttachmentScope(chatId, p.index, ai, sc, p.expect)),
  };
}
