// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One plain line under an answer that ended early: the engine went away, or the connection to tona-app broke.
import { ApiError } from "./api-http.js";
import { dropEndMarker, el } from "./chat-render.js";
import { t } from "./i18n.js";

// cutLineKey names the plain line for a stream failure (an error event, or the error that ended the request), or "" when
// the failure is something else. Raw text of the failure is never shown: it is internal wording.
export function cutLineKey(failure) {
  if (failure instanceof ApiError || (failure && typeof failure.error === "string")) {
    return (failure.code || failure.error) === "engine_error" ? "chat.cut_engine_stopped" : "";
  }
  return failure instanceof TypeError ? "chat.cut_connection_lost" : "";
}

// markFailedEnd runs after the partial answer is reloaded: it drops the end marker, and puts the plain line at the end
// of the chat.
export function markFailedEnd(list, state) {
  if (!state.errored) return;
  dropEndMarker(list);
  if (state.cutKey) list.append(el("li", "msg-note notice", t(state.cutKey)));
}

// showFailure marks the answer as failed and shows what happened: a plain line under the answer when the engine or the
// connection went away, else the message of the failure above the chat.
export function showFailure(view, state, failure) {
  state.errored = true;
  state.cutKey = cutLineKey(failure);
  if (!state.cutKey) return view.notice(failure.message);
  if (state.cutKey === "chat.cut_engine_stopped") view.cb.engineDown();
}
