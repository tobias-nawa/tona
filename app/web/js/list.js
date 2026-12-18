// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The chat list in the left panel.
import { onLocaleChange, t } from "./i18n.js";

// The server stores "New chat" as the default title of a chat nobody named yet; the interface shows it in its language.
const STORED_DEFAULT_TITLE = "New chat";

export function displayTitle(title) {
  return title === STORED_DEFAULT_TITLE ? t("nav.new_chat") : title;
}

export class ChatList {
  constructor(onOpen) {
    this.node = document.getElementById("chat-list");
    this.onOpen = onOpen;
    this.items = [];
    this.current = null;
    onLocaleChange(() => this.render());
  }

  set(items) {
    this.items = items;
    this.render();
  }

  // upsert puts a changed chat at the top, as the server's list order (newest first) would.
  upsert(meta) {
    this.items = [meta, ...this.items.filter((m) => m.id !== meta.id)];
    this.render();
  }

  drop(id) {
    this.items = this.items.filter((m) => m.id !== id);
    this.render();
  }

  select(id) {
    this.current = id;
    this.render();
  }

  render() {
    const nodes = this.items.map((m) => {
      const li = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "item";
      const title = displayTitle(m.title);
      button.textContent = title;
      button.title = title;
      if (m.id === this.current) {
        button.setAttribute("aria-current", "true");
      }
      button.addEventListener("click", () => this.onOpen(m.id));
      li.append(button);
      return li;
    });
    this.node.replaceChildren(...nodes);
  }
}
