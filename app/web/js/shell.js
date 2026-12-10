// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unified app shell chrome: collapsible icon rail, Canvas toggle, topbar overflow menu, and Settings navigation.

const $ = (id) => document.getElementById(id);

export class ShellChrome {
  constructor({ onOpenScheduled, onOpenSettings, onPhoneMenu, onOpenCanvasSheet }) {
    this.onOpenScheduled = onOpenScheduled;
    this.onOpenSettings = onOpenSettings;
    this.onPhoneMenu = onPhoneMenu;
    this.onOpenCanvasSheet = onOpenCanvasSheet;
    this.railManual = null;
    this.prevView = { section: "chats", screen: "chat" };
  }

  syncRail() {
    const app = $("app");
    const autoCompact = (app.dataset.section === "chats" && app.dataset.canvas === "open") ||
      app.dataset.section === "knowledge";
    const mode = this.railManual || (autoCompact ? "compact" : "expanded");
    app.dataset.rail = mode;
    $("rail-toggle")?.setAttribute("aria-expanded", String(mode === "expanded"));
  }

  setCanvas(openPane) {
    if (openPane) {
      $("app").dataset.canvas = "open";
    } else {
      delete $("app").dataset.canvas;
    }
    $("canvas-toggle").setAttribute("aria-expanded", String(openPane));
    this.railManual = null;
    this.syncRail();
  }

  closeChatMenu() {
    const menu = $("chat-more-menu");
    if (menu && !menu.hidden) {
      menu.hidden = true;
      $("chat-more-btn")?.setAttribute("aria-expanded", "false");
      return true;
    }
    return false;
  }

  rememberView() {
    const sec = $("app").dataset.section || "chats";
    if (sec !== "search" && sec !== "settings") {
      this.prevView = { section: sec, screen: $("app").dataset.screen || "chat" };
    }
  }

  restoreView(selectTab, setScreen) {
    const tabSet = new Set(["chats", "todos", "notes", "documents", "sources"]);
    if (tabSet.has(this.prevView.section) && selectTab) {
      selectTab(this.prevView.section);
      setScreen(this.prevView.screen);
      return;
    }
    $("app").dataset.section = this.prevView.section;
    setScreen(this.prevView.screen);
    this.syncRail();
  }

  wire() {
    $("rail-toggle").addEventListener("click", () => {
      this.railManual = $("app").dataset.rail === "compact" ? "expanded" : "compact";
      this.syncRail();
    });
    $("canvas-toggle").addEventListener("click", () => this.setCanvas($("app").dataset.canvas !== "open"));
    $("canvas-close")?.addEventListener("click", () => this.setCanvas(false));
    $("back").addEventListener("click", () => this.onPhoneMenu());
    this.wireChatMenu();
    this.wireSettingsNav();
    this.wireMobileShortcuts();
  }

  wireChatMenu() {
    const btn = $("chat-more-btn");
    const menu = $("chat-more-menu");
    btn?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const open = menu.hidden;
      menu.hidden = !open;
      btn.setAttribute("aria-expanded", String(open));
    });
    menu?.addEventListener("click", () => this.closeChatMenu());
    document.addEventListener("click", () => this.closeChatMenu());
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && this.closeChatMenu()) {
        ev.preventDefault();
      }
    });
  }

  wireSettingsNav() {
    const cats = [...document.querySelectorAll(".settings-cat")];
    for (const btn of cats) {
      btn.addEventListener("click", () => {
        for (const b of cats) {
          b.classList.toggle("is-active", b === btn);
        }
        $(`set-sec-${btn.dataset.settingsCat}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }
  }

  wireMobileShortcuts() {
    for (const id of ["scheduled-open-phone", "scheduled-open-notes", "scheduled-open-documents", "scheduled-open-sources"]) {
      $(id)?.addEventListener("click", () => this.onOpenScheduled());
    }
    for (const id of ["settings-open-phone", "settings-open-notes", "settings-open-documents", "settings-open-sources"]) {
      $(id)?.addEventListener("click", () => this.onOpenSettings());
    }
    $("canvas-open").addEventListener("click", () => {
      $("canvas-sheet").showModal();
      this.onOpenCanvasSheet?.();
    });
    $("more").addEventListener("click", () => $("chat-sheet").showModal());
    $("sheet-rename").addEventListener("click", () => {
      $("chat-sheet").close();
      $("rename").click();
    });
    $("sheet-delete").addEventListener("click", () => {
      $("chat-sheet").close();
      $("delete").click();
    });
    for (const button of document.querySelectorAll("dialog [data-close]")) {
      button.addEventListener("click", () => button.closest("dialog").close());
    }
  }
}
