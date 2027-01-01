// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The chat about the notes, in the right column of the notes view. The model works on the notes through functions that
// tona-app runs; this file only shows the conversation, the questions before big deletes and the undo of a task. All
// text goes in with textContent.
import { notesApi as api } from "./api.js";
import { isPaired } from "./paired.js";
import { t } from "./i18n.js";
import { ScrollPinner, createStreamCoalescer } from "./stream-buffer.js";
import { localizeToolSummary, splitRanSummary } from "./tool-summary.js";

const $ = (id) => document.getElementById(id);

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) {
    node.className = cls;
  }
  if (text !== undefined) {
    node.textContent = text;
  }
  return node;
}

// ran builds the line for a function call: the leading action in bold, localized into the active UI locale.
function ran(summary, failed) {
  const line = el("li", failed ? "ran failed" : "ran");
  const [lead, tail] = splitRanSummary(localizeToolSummary(summary));
  line.append(el("b", "", lead), tail);
  return line;
}

export class NotesChat {
  // cb: page() the open page path or "", changed() after the notes changed, screen(name) for the phone
  constructor(cb) {
    this.cb = cb;
    this.list = $("note-chat-msgs");
    this.input = $("note-chat-input");
    this.pinner = new ScrollPinner(this.list);
    this.controller = null;
    this.bubble = null;
    this.pendingText = "";
    this.resetGen = 0;
    this.coalescer = createStreamCoalescer(() => this.flushDelta());
    $("note-chat-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      this.submit(this.input.value);
    });
    this.input.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
        ev.preventDefault();
        this.submit(this.input.value);
      }
    });
    // A phone shows Send only once there is text (as in the chat)
    this.input.addEventListener("input", () => this.hasText());
    $("note-chat-stop").addEventListener("click", () => this.controller?.abort());
    $("note-chat-reset").addEventListener("click", () => this.reset());
    for (const b of document.querySelectorAll("[data-i18n-prompt], [data-prompt]")) {
      b.addEventListener("click", () => {
        const prompt = b.dataset.i18nPrompt ? t(b.dataset.i18nPrompt) : b.dataset.prompt;
        if (prompt) {
          this.submit(prompt);
        }
      });
    }
    $("note-chat-back").addEventListener("click", () => this.cb.screen(this.cb.page() ? "note" : "notes"));
  }

  async load(page = this.cb.page?.() || "") {
    const gen = ++this.resetGen;
    this.controller?.abort();
    this.controller = null;
    this.coalescer.cancel();
    this.bubble = null;
    this.pendingText = "";
    this.busy(false);
    this.list.replaceChildren();
    this.notice("");
    if (isPaired()) {
      return; // GET /api/notes/chat is desktop-only; the chat pane is hidden on a paired device
    }
    try {
      const { messages } = await api.chat(page);
      if (gen !== this.resetGen) {
        return;
      }
      this.list.replaceChildren(...messages.map((m) => this.node(m)).filter(Boolean));
      this.pinner.pin();
    } catch (err) {
      if (gen !== this.resetGen) {
        return;
      }
      this.notice(err.message);
    }
  }

  notice(text) {
    const n = $("note-chat-notice");
    n.textContent = text;
    n.hidden = !text;
  }

  scroll(force = false) {
    this.pinner.scrollToBottom(force);
  }

  // node builds one stored message.
  node(m) {
    if (m.role === "user") {
      return el("li", "you", m.content);
    }
    if (m.role === "tool") {
      return m.summary ? ran(m.summary, m.failed) : null;
    }
    const li = el("li", "bot");
    li.append(el("span", "", m.content));
    if (m.stopped) {
      li.append(el("span", "cut", t("notes.chat_stopped")));
    }
    if (m.changed && m.task) {
      li.append(this.undoButton(m.task));
    }
    return li;
  }

  undoButton(task) {
    const b = el("button", "textlink undo", t("notes.chat_undo_task"));
    b.type = "button";
    b.addEventListener("click", async () => {
      try {
        await api.undoTask(task);
        b.remove();
        await this.cb.changed();
      } catch (err) {
        this.notice(err.message);
      }
    });
    return b;
  }

  async reset() {
    const gen = ++this.resetGen;
    this.controller?.abort();
    this.controller = null;
    this.coalescer.cancel();
    this.bubble = null;
    this.pendingText = "";
    this.busy(false);
    try {
      await api.chatReset(this.cb.page?.() || "");
      if (gen !== this.resetGen) {
        return;
      }
      this.list.replaceChildren();
      this.notice("");
    } catch (err) {
      if (gen !== this.resetGen) {
        return;
      }
      this.notice(err.message);
    }
  }

  busy(on) {
    $("note-chat-stop").hidden = !on;
    $("note-chat-send").hidden = on;
    this.input.disabled = on;
  }

  hasText() {
    $("note-chat-form").classList.toggle("has-text", this.input.value !== "");
  }

  async submit(text) {
    text = text.trim();
    if (!text || this.controller) {
      return;
    }
    const gen = ++this.resetGen;
    const controller = new AbortController();
    this.input.value = "";
    this.hasText();
    this.notice("");
    this.list.append(el("li", "you", text));
    this.bubble = null;
    this.pendingText = "";
    this.controller = controller;
    this.busy(true);
    this.pinner.pin();
    try {
      await api.chatSend(this.cb.page(), text, controller.signal, (name, data) => {
        if (gen !== this.resetGen || this.controller !== controller) {
          return;
        }
        this.event(name, data);
      });
    } catch (err) {
      if (gen === this.resetGen && this.controller === controller && err.name !== "AbortError") {
        this.notice(err.message);
      }
    } finally {
      if (gen !== this.resetGen || this.controller !== controller) {
        return;
      }
      this.coalescer.flushNow();
      this.controller = null;
      this.busy(false);
      this.input.focus();
      await this.cb.changed();
    }
  }

  event(name, data) {
    if (name === "delta") {
      this.delta(data.text);
      return;
    }
    this.coalescer.flushNow();
    if (name === "tool") {
      this.bubble = null;
      this.list.append(ran(data.summary, data.failed));
    } else if (name === "confirm") {
      this.list.append(this.question(data));
    } else if (name === "done" && data.changes > 0) {
      (this.bubble || this.fresh()).append(this.undoButton(data.task));
    } else if (name === "error") {
      this.notice(data.message);
    }
    this.scroll();
  }

  fresh() {
    this.bubble = el("li", "bot");
    this.list.append(this.bubble);
    return this.bubble;
  }

  delta(text) {
    if (!text) {
      return;
    }
    this.pendingText += text;
    this.coalescer.schedule();
  }

  flushDelta() {
    if (!this.pendingText) {
      return;
    }
    const chunk = this.pendingText;
    this.pendingText = "";
    const bubble = this.bubble || this.fresh();
    if (!bubble.firstChild || bubble.firstChild.nodeName !== "SPAN") {
      bubble.prepend(el("span"));
    }
    bubble.firstChild.textContent += chunk;
    this.scroll();
  }

  // question shows what the model wants to do and asks; the page answers through the server.
  question(data) {
    const card = el("li", "approve");
    card.append(el("h4", "", t("notes.chat_allow_title")), el("p", "", data.text));
    const buttons = el("div", "btns");
    const controls = [];
    const resolve = async (allow) => {
      for (const btn of controls) btn.disabled = true;
      this.notice("");
      try {
        await api.chatAnswer(data.id, allow);
        if (!card.isConnected) return;
        buttons.remove();
        card.append(el("p", "muted small", t(allow ? "notes.chat_allowed" : "notes.chat_not_allowed")));
      } catch (err) {
        if (!card.isConnected) return;
        if (err?.status !== 404) {
          for (const btn of controls) btn.disabled = false;
        }
        this.notice(err.message);
      }
    };
    for (const [label, allow, cls] of [[t("notes.chat_deny"), false, "ghost"], [t("notes.chat_allow"), true, "send"]]) {
      const b = el("button", cls, label);
      b.type = "button";
      b.addEventListener("click", () => resolve(allow));
      controls.push(b);
      buttons.append(b);
    }
    card.append(buttons);
    return card;
  }
}
