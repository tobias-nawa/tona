// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// FIFO composer message queue shown above the composer while an answer streams (strict CSP, DOM only).

const $ = (id) => document.getElementById(id);

export class MessageQueue {
  constructor({ onSendNow, onCancel }) {
    this.items = [];
    this.bar = $("queue-bar");
    this.text = $("queue-text");
    this.more = $("queue-more");
    $("queue-send-now").addEventListener("click", () => onSendNow());
    $("queue-cancel").addEventListener("click", () => onCancel());
  }

  hasItems() {
    return this.items.length > 0;
  }

  push(item) {
    this.items.push(item);
    this.render();
  }

  shift() {
    const item = this.items.shift() || null;
    this.render();
    return item;
  }

  clear() {
    if (this.items.length === 0) {
      return;
    }
    this.items = [];
    this.render();
  }

  render() {
    if (this.items.length === 0) {
      this.bar.hidden = true;
      this.text.textContent = "";
      this.more.hidden = true;
      this.more.textContent = "";
      return;
    }
    const first = this.items[0];
    const preview = (first.content || "").trim() || (first.attachments?.[0]?.name || "Attachment");
    this.text.textContent = preview;
    this.text.title = preview;
    const extra = this.items.length - 1;
    this.more.hidden = extra === 0;
    this.more.textContent = extra > 0 ? `(+${extra} more)` : "";
    this.bar.hidden = false;
  }
}
