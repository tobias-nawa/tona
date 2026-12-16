// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
import { api } from "./api.js";

// autoSummarizeAndRetry summarizes earlier turns in the background once and retries the pending message.
export async function autoSummarizeAndRetry(view, pending) {
  if (view.compacting || view.activeChatId !== pending.id) return;
  const gen = view.switchGen;
  view.compacting = true;
  view.notice("");
  view.recovery.showSummarizing();
  view.cb.onStreaming?.(true);
  try {
    await api.compact(pending.id);
    if (gen !== view.switchGen || view.activeChatId !== pending.id) return;
    await view.cb.reload(pending.id);
    if (gen !== view.switchGen || view.activeChatId !== pending.id) return;
    view.recovery.hide();
    view.compacting = false;
    await view.sendContent(pending.content, pending.attachments, { autoSummarized: true });
  } catch {
    view.compacting = false;
    if (!view.controller) view.cb.onStreaming?.(false);
    if (gen === view.switchGen && view.activeChatId === pending.id) {
      view.recovery.showTooLong();
      view.restoreIfEmpty(pending.content, pending.attachments);
    }
  } finally {
    if (view.compacting) {
      view.compacting = false;
      if (!view.controller) view.cb.onStreaming?.(false);
    }
  }
}
