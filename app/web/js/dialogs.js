// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Top-level app dialogs, modal focus trapping, and global keyboard shortcuts.
import { memoryApi } from "./api.js";

const $ = (id) => document.getElementById(id);
const activeModals = new Set();
const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]):not([type="hidden"]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

export function isModalActive() {
  return Boolean(document.querySelector("dialog[open]")) || activeModals.size > 0 || Boolean($("app")?.inert);
}

export function setModalActive(key, active) {
  if (active) {
    activeModals.add(key);
  } else {
    activeModals.delete(key);
  }
  const app = $("app");
  if (app) {
    app.inert = activeModals.size > 0;
  }
}

export function focusablesIn(container) {
  if (!container) {
    return [];
  }
  return [...container.querySelectorAll(FOCUSABLE)].filter((el) => {
    if (el.closest("[hidden]")) {
      return false;
    }
    return el.offsetParent !== null || getComputedStyle(el).position === "fixed";
  });
}

export function trapFocusKeydown(ev, container) {
  if (ev.key !== "Tab") {
    return;
  }
  const items = focusablesIn(container);
  if (items.length === 0) {
    ev.preventDefault();
    return;
  }
  const first = items[0];
  const last = items[items.length - 1];
  const cur = document.activeElement;
  if (ev.shiftKey) {
    if (!container.contains(cur) || cur === first) {
      ev.preventDefault();
      last.focus();
    }
  } else if (!container.contains(cur) || cur === last) {
    ev.preventDefault();
    first.focus();
  }
}

export function wireDialogs(deps) {
  const { api, view, list, shell, openSettings, getCurrent, newChat, restoreView, onChatDeleted } = deps;
  $("settings-open").addEventListener("click", openSettings);
  $("rail-status").addEventListener("click", openSettings);
  $("settings-close").addEventListener("click", restoreView);
  $("signout").addEventListener("click", async () => {
    await api.signOut().catch(() => null);
    location.reload();
  });
  $("rename").addEventListener("click", () => {
    $("rename-input").value = $("chat-title").textContent;
    $("rename-dialog").showModal();
  });
  $("rename-cancel").addEventListener("click", () => $("rename-dialog").close());
  $("rename-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    $("rename-dialog").close();
    const id = getCurrent();
    if (!id) return;
    try {
      view.cb.updated(await api.rename(id, $("rename-input").value));
    } catch (err) {
      view.notice(err.message);
    }
  });
  $("delete").addEventListener("click", async () => {
    // Notes the user asked for stay when a chat goes; say so only when a project keeps notes at all
    $("delete-memory-note").hidden = true;
    $("delete-dialog").showModal();
    try {
      const list = await memoryApi.projects();
      $("delete-memory-note").hidden = !(list.default_enabled || (list.projects || []).some((p) => p.enabled));
    } catch {
      $("delete-memory-note").hidden = true;
    }
  });
  $("delete-cancel").addEventListener("click", () => $("delete-dialog").close());
  $("delete-confirm").addEventListener("click", async () => {
    $("delete-dialog").close();
    const id = getCurrent();
    if (!id) return;
    try {
      const done = await api.remove(id);
      list.drop(id);
      onChatDeleted?.(id);
      if (getCurrent() === id) {
        newChat();
      }
      if (done?.notice) {
        view.notice(done.notice);
      }
    } catch (err) {
      view.notice(err.message);
    }
  });
  shell.wire();
}

export function wireGlobalKeys(view, newChat) {
  document.addEventListener("keydown", (ev) => {
    if (ev.defaultPrevented || isModalActive()) {
      return;
    }
    if (ev.key === "Escape") {
      if (view.stop()) {
        ev.preventDefault();
      }
    } else if ((ev.ctrlKey || ev.metaKey) && !ev.shiftKey && !ev.altKey && ev.key.toLowerCase() === "n") {
      newChat();
    }
  });
}
