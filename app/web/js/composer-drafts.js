// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unsent composer text per chat, kept in memory while another chat is open (a reload forgets it).

const NEW_CHAT = ""; // the key of the chat that has no id yet

export class ComposerDrafts {
  constructor(input, onChange) {
    this.input = input;
    this.onChange = onChange;
    this.parked = new Map(); // chat id -> unsent text
  }

  // switchChat parks the text under the chat it was typed in and brings back that of the chat shown next. A new chat
  // (id null) has a draft of its own: it starts empty, and a text typed there before it was sent is not lost when
  // another chat opens. Nothing is touched when the text stays the same: onChange measures the input, and a hidden
  // input measures 0.
  switchChat(fromId, toId) {
    const from = fromId ?? NEW_CHAT;
    const to = toId ?? NEW_CHAT;
    const left = this.input.value;
    const back = this.parked.get(to) || "";
    if (left === "") this.parked.delete(from);
    else this.parked.set(from, left);
    this.parked.delete(to);
    if (left === back) return;
    this.input.value = back;
    this.onChange();
  }
}
