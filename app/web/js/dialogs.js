// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Top-level app dialogs and global keyboard shortcuts.
const $ = (id) => document.getElementById(id);

export function wireDialogs(deps) {
  const { api, view, list, shell, openSettings, getCurrent, newChat, restoreView } = deps;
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
    try {
      view.cb.updated(await api.rename(getCurrent(), $("rename-input").value));
    } catch (err) {
      view.notice(err.message);
    }
  });
  $("delete").addEventListener("click", () => $("delete-dialog").showModal());
  $("delete-cancel").addEventListener("click", () => $("delete-dialog").close());
  $("delete-confirm").addEventListener("click", async () => {
    $("delete-dialog").close();
    try {
      await api.remove(getCurrent());
      list.drop(getCurrent());
      newChat();
    } catch (err) {
      view.notice(err.message);
    }
  });
  shell.wire();
}

export function wireGlobalKeys(view, newChat) {
  document.addEventListener("keydown", (ev) => {
    if (ev.defaultPrevented || document.querySelector("dialog[open]")) {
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
