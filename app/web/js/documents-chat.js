// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sticky bottom per-document chat dock ("Ask about ...") with streaming answers and "Continue in Chat ->".
import { api, send } from "./api.js";
import { el } from "./documents-meta.js";
import { t } from "./i18n.js";
import { createStreamCoalescer } from "./stream-buffer.js";

const $ = (id) => document.getElementById(id);

export class DocumentsChat {
  constructor(cb) {
    this.cb = cb; // { getDoc(), openChat(chatId), onNotice(msg) }
    this.threads = new Map(); // docId -> { chatId, turns: [{ q, a, error }], contextSent }
    this.controller = null;
    this.wire();
  }

  wire() {
    $("doc-chat-form")?.addEventListener("submit", (ev) => {
      ev.preventDefault();
      this.submit();
    });
  }

  render(doc) {
    const thread = $("doc-chat-thread");
    const input = $("doc-chat-input");
    if (!thread || !input) return;
    if (!doc) {
      thread.replaceChildren();
      thread.hidden = true;
      input.placeholder = t("docs.ask_placeholder");
      return;
    }
    const title = doc.title || doc.orig_name || t("docs.document");
    const clipped = title.length > 34 ? `${title.slice(0, 34)}…` : title;
    input.placeholder = t("docs.ask_named_placeholder", { title: clipped });
    const entry = this.threads.get(doc.id);
    const turns = entry?.turns || [];
    thread.replaceChildren();
    thread.hidden = turns.length === 0;
    for (const turn of turns) {
      thread.append(this.buildTurn(doc, entry.chatId, turn));
    }
    if (turns.length) {
      thread.scrollTop = thread.scrollHeight;
    }
  }

  buildTurn(doc, chatId, turn) {
    const frag = document.createDocumentFragment();
    frag.append(el("div", "doc-chat-q", turn.q));
    const ans = el("div", "doc-chat-a");
    const bodyEl = el("div", "", turn.a || (turn.streaming ? t("common.thinking") : ""));
    if (turn.streaming) {
      turn._bodyEl = bodyEl;
    }
    ans.append(bodyEl);
    if (!turn.streaming) {
      const foot = el("div", "doc-chat-a-foot");
      foot.append(el("span", "", t("docs.chat_source", { name: doc.orig_name || doc.title || t("docs.document") })));
      if (chatId && this.cb.openChat) {
        const btn = el("button", "doc-chat-continue", t("docs.chat_continue"));
        btn.type = "button";
        btn.addEventListener("click", () => this.cb.openChat(chatId));
        foot.append(btn);
      }
      ans.append(foot);
    }
    frag.append(ans);
    return frag;
  }

  setBusy(on) {
    const input = $("doc-chat-input");
    const btn = $("doc-chat-send");
    if (input) input.disabled = on;
    if (btn) btn.disabled = on;
  }

  async ensureChat(entry, doc, isLocalDoc) {
    if (entry.chatId) return;
    const chat = await api.createChat();
    entry.chatId = chat.id;
    if (!isLocalDoc) {
      await api.rename(chat.id, doc.title || doc.orig_name || t("docs.chat_default_title")).catch(() => null);
    }
  }

  async streamQuestion(entry, doc, prompt, turn, sendOpts) {
    const coalescer = createStreamCoalescer(() => {
      if (this.cb.getDoc()?.id !== doc.id || !turn._bodyEl?.isConnected) return;
      turn._bodyEl.textContent = turn.a || t("common.thinking");
      const thread = $("doc-chat-thread");
      if (thread) thread.scrollTop = thread.scrollHeight;
    });
    let receivedContent = false;
    let errored = false;
    try {
      await send(entry.chatId, prompt, this.controller.signal, (name, data) => {
        if (name === "delta" && data?.text) {
          receivedContent = true;
          turn.a += data.text;
          coalescer.schedule();
        } else if (name === "done" && data?.content && !turn.a) {
          receivedContent = true;
          turn.a = data.content;
          coalescer.schedule();
        } else if (name === "error" || name === "context_too_long" || name === "model_missing") {
          errored = true;
          if (data?.message && !turn.a) {
            turn.a = data.message;
            coalescer.schedule();
          }
        }
      }, [], sendOpts);
      coalescer.flushNow();
      return !errored && receivedContent;
    } finally {
      coalescer.cancel();
    }
  }

  async submit() {
    const doc = this.cb.getDoc();
    const input = $("doc-chat-input");
    if (!doc || !input || this.controller) return;
    const question = input.value.trim();
    if (!question) return;
    input.value = "";
    let entry = this.threads.get(doc.id);
    if (!entry) {
      entry = { chatId: "", turns: [], contextSent: false };
      this.threads.set(doc.id, entry);
    }
    const turn = { q: question, a: "", streaming: true, _bodyEl: null };
    entry.turns.push(turn);
    this.render(doc);
    this.setBusy(true);
    this.controller = new AbortController();
    try {
      const isLocalDoc = doc.scope === "local";
      await this.ensureChat(entry, doc, isLocalDoc);
      const prompt = this.buildPrompt(doc, question, !entry.contextSent);
      const sendOpts = isLocalDoc ? { scope: "local" } : undefined;
      const ok = await this.streamQuestion(entry, doc, prompt, turn, sendOpts);
      if (ok) {
        entry.contextSent = true;
      }
      if (!turn.a.trim()) {
        turn.a = this.fallbackAnswer(doc);
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        turn.a = turn.a || err.message || this.fallbackAnswer(doc);
      }
    } finally {
      turn._bodyEl = null;
      turn.streaming = false;
      this.controller = null;
      this.setBusy(false);
      this.render(this.cb.getDoc());
      input.focus();
    }
  }

  buildPrompt(doc, question, includeContext) {
    if (!includeContext) return question;
    const parts = [
      `Document: "${doc.title || doc.orig_name}" (id: ${doc.id}, file: ${doc.orig_name})`,
    ];
    if (doc.folder) parts.push(`Folder: ${doc.folder}`);
    if (doc.sender) parts.push(`Sender: ${doc.sender}`);
    if (doc.doc_date) parts.push(`Date: ${doc.doc_date}`);
    if (doc.amount) parts.push(`Amount: ${doc.amount} ${doc.currency || ""}`.trim());
    if (doc.deadline) parts.push(`Deadline: ${doc.deadline}`);
    if (doc.summary) parts.push(`Summary: ${doc.summary}`);
    const pageSnippet = (doc.pages || []).map((p) => p.text || "").join("\n").trim().slice(0, 3000);
    if (pageSnippet) parts.push(`Excerpt:\n${pageSnippet}`);
    parts.push(`Question: ${question}`);
    return parts.join("\n");
  }

  fallbackAnswer(doc) {
    if (doc.summary) return doc.summary;
    const bits = [doc.sender, doc.doc_date, doc.amount ? `${doc.amount} ${doc.currency || ""}`.trim() : ""].filter(Boolean);
    const name = doc.orig_name || doc.title || t("docs.document");
    return bits.length ? `${doc.title || doc.orig_name}: ${bits.join(" · ")}.` : t("docs.chat_opened_fallback", { name });
  }
}
