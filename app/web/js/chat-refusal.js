// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Answers to a send that the engine refused before it started to answer.
import { noteAfterMessage } from "./chat-render.js";
import { t } from "./i18n.js";

// refusedByEngine shows what the engine said about a prompt it cannot take right now; true when it handled the error.
export function refusedByEngine(view, state, err) {
  if (err.code === "no_vision") {
    if (!noteAfterMessage(state.userNode, t("chat.no_vision"))) view.notice(t("chat.no_vision"));
    return true;
  }
  if (err.code !== "engine_down" && err.code !== "engine_loading") return false;
  // The banner with Start is the one place that says it; the unsent text goes back into the input
  view.cb.engineDown();
  view.dropUnsentUserNode(state);
  view.restoreUnsent(state.promptContent, state.promptAttachments, {});
  return true;
}
