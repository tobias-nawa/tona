// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The chat list in the left panel.

export class ChatList {
  constructor(onOpen) {
    this.node = document.getElementById("chat-list");
    this.onOpen = onOpen;
    this.items = [];
    this.current = null;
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
      button.textContent = m.title;
      button.title = m.title;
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
