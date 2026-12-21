// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sticky bottom per-document chat dock ("Ask about ...") with streaming answers and "Continue in Chat ->".
import { api, send } from "./api.js";
import { appendAll } from "./dom-append.js";
import { el } from "./documents-meta.js";
import { t } from "./i18n.js";
import { buildScheduleApprovalCard } from "./scheduled-approval.js";
import { renderMarkdown } from "./markdown.js";
import { createStreamCoalescer } from "./stream-buffer.js";
import { buildWebApprovalCard } from "./web-approval.js";

const $ = (id) => document.getElementById(id);

export class DocumentsChat {
  constructor(cb) {
    this.cb = cb; // { getDoc(), openChat(chatId), openDocument?(id, page), onNotice(msg), onWebSettings?() }
    this.threads = new Map(); // docId -> { chatId, turns: [{ q, a, streaming, cards }] }
    this.controller = null;
    this.activeDocId = null;
    this.activeTurn = null;
    this.wire();
  }

  wire() {
    $("doc-chat-form")?.addEventListener("submit", (ev) => {
      ev.preventDefault();
      this.submit();
    });
    $("doc-chat-stop")?.addEventListener("click", () => this.abort());
    globalThis.window?.addEventListener?.("pagehide", () => this.abort(false));
  }

  scrollThread() {
    const thread = $("doc-chat-thread");
    if (thread) thread.scrollTop = thread.scrollHeight;
  }

  dropUnresolvedCards(turn) {
    if (!turn?.cards?.length) return;
    turn.cards = turn.cards.filter((card) => {
      // A card whose answer is in flight settles itself once the request returns.
      if (card.classList?.contains("resolved") || card.classList?.contains("resolving")) return true;
      card.remove?.();
      return false;
    });
  }

  abort(rerender = true) {
    const controller = this.controller;
    if (!controller) return false;
    const turn = this.activeTurn;
    this.controller = null;
    this.activeDocId = null;
    this.activeTurn = null;
    controller.abort();
    if (turn) {
      this.dropUnresolvedCards(turn);
      turn._bodyEl = null;
      turn._cardsEl = null;
      turn.streaming = false;
      if (!turn.a.trim()) {
        turn.a = t("chat.stopped_early");
      }
    }
    this.setBusy(false);
    if (rerender) {
      const curDoc = this.cb.getDoc();
      if (curDoc) this.render(curDoc);
      $("doc-chat-input")?.focus();
    }
    return true;
  }

  render(doc) {
    if (this.controller && (!doc || doc.id !== this.activeDocId)) {
      this.abort(false);
    }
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
      this.scrollThread();
    }
  }

  buildTurn(doc, chatId, turn) {
    const frag = document.createDocumentFragment();
    frag.append(el("div", "doc-chat-q", turn.q));
    const ans = el("div", "doc-chat-a");
    const cardsEl = el("div", "doc-chat-cards");
    cardsEl.hidden = !turn.cards?.length;
    if (turn.cards?.length) {
      appendAll(cardsEl, turn.cards);
    }
    const bodyEl = el("div", "", turn.a || (turn.streaming ? t("common.thinking") : ""));
    if (!turn.streaming && turn.a) {
      // Same sanitized renderer as the main chat; streaming stays plain text until the turn ends, as there.
      bodyEl.className = "md";
      bodyEl.dir = "auto";
      bodyEl.replaceChildren(renderMarkdown(turn.a, new Map(), () => {}, {
        onOpenDocument: (id, page) => this.cb.openDocument?.(id, page),
      }));
    }
    if (turn.streaming) {
      turn._cardsEl = cardsEl;
      turn._bodyEl = bodyEl;
    }
    ans.append(cardsEl, bodyEl);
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
    const sendBtn = $("doc-chat-send");
    const stopBtn = $("doc-chat-stop");
    if (input) input.disabled = on;
    if (sendBtn) {
      sendBtn.disabled = on;
      if (stopBtn) sendBtn.hidden = on;
    }
    if (stopBtn) stopBtn.hidden = !on;
  }

  dropChat(chatId) {
    if (!chatId) return;
    let changedActive = false;
    const curDoc = this.cb.getDoc();
    for (const [docId, entry] of this.threads) {
      if (entry.chatId !== chatId) continue;
      entry.chatId = "";
      if (curDoc?.id === docId) {
        changedActive = true;
      }
    }
    if (changedActive && curDoc) {
      this.render(curDoc);
    }
  }

  async ensureChat(entry, doc, isLocalDoc) {
    if (entry.chatId) return;
    const chat = await api.createChat();
    entry.chatId = chat.id;
    if (!isLocalDoc) {
      // The chat list shows the document's name behind a "Document:" label, so a chat about a file reads as one.
      const name = doc.title || doc.orig_name;
      await api.rename(chat.id, name ? t("docs.chat_title", { name }) : t("docs.chat_default_title")).catch(() => null);
    }
  }

  appendApprovalCard(doc, turn, name, data) {
    if (!data?.id) return;
    const onError = (msg) => this.cb.onNotice?.(msg);
    const card = name === "web_approval"
      ? buildWebApprovalCard(data, {
        onResolved: () => this.scrollThread(),
        onSettingsChanged: () => this.cb.onWebSettings?.(),
        onError,
      })
      : buildScheduleApprovalCard(data, { onResolved: () => this.scrollThread(), onError });
    turn.cards.push(card);
    if (this.cb.getDoc()?.id !== doc.id) return;
    if (turn._cardsEl?.isConnected) {
      turn._cardsEl.hidden = false;
      turn._cardsEl.append(card);
      this.scrollThread();
    } else {
      this.render(doc);
    }
  }

  handleStreamEvent(doc, turn, state, name, data) {
    if (name === "delta" && data?.text) {
      state.receivedContent = true;
      turn.a += data.text;
      state.coalescer.schedule();
    } else if (name === "done" && data?.content && !turn.a) {
      state.receivedContent = true;
      turn.a = data.content;
      state.coalescer.schedule();
    } else if (name === "web_approval" || name === "schedule_approval") {
      state.coalescer.flushNow();
      this.appendApprovalCard(doc, turn, name, data);
    } else if (name === "error" || name === "context_too_long" || name === "model_missing") {
      state.errored = true;
      if (data?.message && !turn.a) {
        turn.a = data.message;
        state.coalescer.schedule();
      }
    }
  }

  async streamQuestion(entry, doc, question, turn, opts) {
    const coalescer = createStreamCoalescer(() => {
      if (this.cb.getDoc()?.id !== doc.id || !turn._bodyEl?.isConnected) return;
      turn._bodyEl.textContent = turn.a || t("common.thinking");
      this.scrollThread();
    });
    const state = { coalescer, receivedContent: false, errored: false };
    try {
      await send(entry.chatId, question, opts.signal, (name, data) => {
        if (!opts.signal.aborted) {
          this.handleStreamEvent(doc, turn, state, name, data);
        }
      }, opts.attachments, opts.sendOpts);
      coalescer.flushNow();
      return !state.errored && state.receivedContent;
    } finally {
      coalescer.cancel();
    }
  }

  async sendOnce(entry, doc, question, turn, { isLocalDoc, sendOpts, signal }) {
    await this.ensureChat(entry, doc, isLocalDoc);
    if (signal.aborted) {
      this.dropUnresolvedCards(turn);
      return null;
    }
    // The chat shows the question and a chip with the document's title; the fields travel as that chip's text.
    return this.streamQuestion(entry, doc, question, turn, { sendOpts, signal, attachments: [this.contextAttachment(doc)] });
  }

  async runTurn(entry, doc, question, turn, signal) {
    const isLocalDoc = doc.scope === "local";
    const opts = { isLocalDoc, sendOpts: isLocalDoc ? { scope: "local" } : undefined, signal };
    const hadChat = Boolean(entry.chatId);
    let ok;
    try {
      ok = await this.sendOnce(entry, doc, question, turn, opts);
    } catch (err) {
      const staleChat = hadChat && (err?.status === 404 || err?.code === "not_found");
      if (!staleChat || signal.aborted) {
        throw err;
      }
      entry.chatId = "";
      turn.a = "";
      this.dropUnresolvedCards(turn);
      ok = await this.sendOnce(entry, doc, question, turn, opts);
    }
    if (ok === null || signal.aborted) {
      this.dropUnresolvedCards(turn);
      return;
    }
    if (!turn.a.trim()) {
      turn.a = this.fallbackAnswer(doc);
    }
  }

  finishSubmit(controller, doc, turn, input) {
    // The server drops pending approvals when the turn ends, so an unresolved card could only 404 later.
    this.dropUnresolvedCards(turn);
    turn._bodyEl = null;
    turn._cardsEl = null;
    turn.streaming = false;
    const wasCurrent = this.controller === controller;
    if (wasCurrent) {
      this.controller = null;
      this.activeDocId = null;
      this.activeTurn = null;
      this.setBusy(false);
    }
    if (wasCurrent && this.cb.getDoc()?.id === doc.id) {
      this.render(this.cb.getDoc());
      input.focus();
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
      entry = { chatId: "", turns: [] };
      this.threads.set(doc.id, entry);
    }
    const turn = { q: question, a: "", streaming: true, cards: [], _bodyEl: null, _cardsEl: null };
    entry.turns.push(turn);
    this.render(doc);
    const controller = new AbortController();
    this.controller = controller;
    this.activeDocId = doc.id;
    this.activeTurn = turn;
    this.setBusy(true);
    try {
      await this.runTurn(entry, doc, question, turn, controller.signal);
    } catch (err) {
      this.dropUnresolvedCards(turn);
      if (err?.name === "AbortError" || controller.signal.aborted) {
        if (!turn.a.trim()) turn.a = t("chat.stopped_early");
      } else {
        turn.a = turn.a || err.message || this.fallbackAnswer(doc);
      }
    } finally {
      this.finishSubmit(controller, doc, turn, input);
    }
  }

  contextAttachment(doc) {
    const parts = [`Document: "${doc.title || doc.orig_name}" (id: ${doc.id}, file: ${doc.orig_name})`];
    if (doc.folder) parts.push(`Folder: ${doc.folder}`);
    if (doc.sender) parts.push(`Sender: ${doc.sender}`);
    if (doc.doc_date) parts.push(`Date: ${doc.doc_date}`);
    if (doc.amount) parts.push(`Amount: ${doc.amount} ${doc.currency || ""}`.trim());
    if (doc.deadline) parts.push(`Deadline: ${doc.deadline}`);
    if (doc.summary) parts.push(`Summary: ${doc.summary}`);
    const pageSnippet = (doc.pages || []).map((p) => p.text || "").join("\n").trim().slice(0, 3000);
    if (pageSnippet) parts.push(`Excerpt:\n${pageSnippet}`);
    return { kind: "text", name: doc.title || doc.orig_name || t("docs.document"), mime: "text/plain", text: parts.join("\n") };
  }

  fallbackAnswer(doc) {
    if (doc.summary) return doc.summary;
    const bits = [doc.sender, doc.doc_date, doc.amount ? `${doc.amount} ${doc.currency || ""}`.trim() : ""].filter(Boolean);
    const name = doc.orig_name || doc.title || t("docs.document");
    return bits.length ? `${doc.title || doc.orig_name}: ${bits.join(" · ")}.` : t("docs.chat_opened_fallback", { name });
  }
}
