// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The chat in the middle: messages, live streaming, prefill indicator, compaction, and non-blocking message queue.
// Text is set with textContent only, so model output can never become markup.
import { api, notesApi, send } from "./api.js";
import { saveChatNote, welcomeScreen } from "./chat-actions.js";
import { CompactRecovery, compactDivider } from "./chat-compact.js";
import { MessageQueue } from "./chat-queue.js";
import { messageNode, noteNameFrom, ranLine, thinkingBlock } from "./chat-render.js";
import { ComposerAttachments } from "./composer-attach.js";
import { buildModelCard } from "./model-card.js";
import { buildWebApprovalCard, decorateAutoRanLine } from "./web-approval.js";
import { buildScheduleApprovalCard } from "./scheduled-approval.js";
import { mountCodingGuard } from "./scheduler-card.js";

const $ = (id) => document.getElementById(id);

export class ChatView {
  constructor(callbacks) {
    this.cb = callbacks; // ensureChat, updated, reload, engineDown, noteSaved, onStreaming
    this.list = $("messages");
    this.input = $("input");
    this.controller = null;
    this.starting = false;
    this.pinned = true;
    this.lastUserPrompt = "";
    this.chatTitle = "New chat";
    this.activeChatId = null;
    this.abortedByUser = false;
    this.sendQueuedNow = false;
    this.thinkLabels = new Map();
    this.attach = new ComposerAttachments({
      onChange: () => this.grow(),
      onError: (msg) => this.notice(msg),
      onAudioFile: (file) => this.cb.onAudioFile?.(file),
    });
    this.queue = new MessageQueue({
      onSendNow: () => this.sendNow(),
      onCancel: () => this.cancelQueued(),
    });
    this.recovery = new CompactRecovery({
      onNewChat: () => this.cb.onNewChat?.(),
    });
    this.compacting = false;
    this.wire();
  }

  wire() {
    $("compose").addEventListener("submit", (ev) => {
      ev.preventDefault();
      this.submit();
    });
    this.input.addEventListener("keydown", (ev) => this.onKey(ev));
    this.input.addEventListener("input", () => this.grow());
    this.list.addEventListener("scroll", () => {
      const gap = this.list.scrollHeight - this.list.scrollTop - this.list.clientHeight;
      this.pinned = gap < 48;
    });
    $("stop").addEventListener("click", () => this.stop());
  }

  onKey(ev) {
    if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
      ev.preventDefault();
      this.submit();
    } else if (ev.key === "ArrowUp" && this.input.value === "" && this.lastUserPrompt && !this.controller) {
      ev.preventDefault();
      this.editPrompt(this.lastUserPrompt);
    }
  }

  editPrompt(text) {
    this.input.value = text;
    this.grow();
    this.input.focus();
    this.input.setSelectionRange(text.length, text.length);
  }

  stop() {
    if (!this.controller) {
      return false;
    }
    this.abortedByUser = true;
    this.sendQueuedNow = false;
    this.controller.abort();
    return true;
  }

  // cancelForSwitch clears any queued message and stops an active stream when switching to another chat.
  cancelForSwitch() {
    this.queue.clear();
    this.recovery.hide();
    if (this.controller) {
      this.abortedByUser = true;
      this.sendQueuedNow = false;
      this.controller.abort();
    }
  }

  // autoSummarizeAndRetry summarizes earlier turns in the background once and retries the pending message.
  async autoSummarizeAndRetry(pending) {
    if (this.compacting || this.activeChatId !== pending.id) {
      return;
    }
    this.compacting = true;
    this.notice("");
    this.recovery.showSummarizing();
    this.cb.onStreaming?.(true);
    try {
      await api.compact(pending.id);
      if (this.activeChatId !== pending.id) {
        return;
      }
      await this.cb.reload(pending.id);
      this.recovery.hide();
      this.compacting = false;
      await this.sendContent(pending.content, pending.attachments, { autoSummarized: true });
    } catch {
      this.compacting = false;
      this.cb.onStreaming?.(false);
      if (this.activeChatId === pending.id) {
        this.recovery.showTooLong();
      }
    } finally {
      if (this.compacting) {
        this.compacting = false;
        this.cb.onStreaming?.(false);
      }
    }
  }

  sendNow() {
    if (!this.queue.hasItems()) {
      return;
    }
    if (this.controller) {
      this.sendQueuedNow = true;
      this.abortedByUser = false;
      this.controller.abort();
      return;
    }
    const next = this.queue.shift();
    if (next) {
      this.sendContent(next.content, next.attachments);
    }
  }

  cancelQueued() {
    const item = this.queue.shift();
    if (item && this.input.value === "" && item.content) {
      this.editPrompt(item.content);
    }
  }

  grow() {
    $("compose").classList.toggle("has-text", this.input.value !== "" || this.attach.hasItems());
    this.input.style.height = "auto";
    this.input.style.height = `${this.input.scrollHeight}px`;
  }

  saveToNotes(content) {
    return saveChatNote(notesApi, noteNameFrom(this.chatTitle, content), content, this.cb.noteSaved, (m) => this.notice(m));
  }

  renderHistory(chat, msgs) {
    let lastCompactIdx = -1;
    let lastUserIdx = -1;
    let lastAsstIdx = -1;
    msgs.forEach((m, idx) => {
      if (m.role === "compact") {
        lastCompactIdx = idx;
      } else if (m.role === "user") {
        lastUserIdx = idx;
      } else if (m.role === "assistant") {
        lastAsstIdx = idx;
      }
    });
    this.lastUserPrompt = lastUserIdx >= 0 ? msgs[lastUserIdx].content || "" : "";
    return msgs.map((m, idx) => {
      if (m.role === "compact") {
        return compactDivider(m);
      }
      const node = messageNode(m, {
        isLastUser: idx === lastUserIdx,
        canRegenerate: idx === lastAsstIdx && Boolean(this.lastUserPrompt),
        thinkLabel: chat ? this.thinkLabels.get(`${chat.id}:${idx}`) : undefined,
        marks: this.cb.canvas,
        onEdit: (text) => this.editPrompt(text),
        onRegenerate: () => this.regenerate(),
        onSaveNote: (text) => this.saveToNotes(text),
        onOpenSource: (id) => this.cb.openSource?.(id),
        onWebSettings: () => this.cb.onWebSettings?.(),
        onNotice: (m) => this.notice(m),
      }).li;
      if (lastCompactIdx >= 0 && idx < lastCompactIdx) {
        node.classList.add("archived");
      }
      return node;
    });
  }

  show(chat) {
    const nextId = chat ? chat.id : null;
    if (nextId !== this.activeChatId) {
      this.queue.clear();
      this.recovery.hide();
      this.activeChatId = nextId;
    }
    this.chatTitle = chat ? chat.title : "New chat";
    $("chat-title").textContent = this.chatTitle;
    $("rename").disabled = !chat;
    $("delete").disabled = !chat;
    $("more").disabled = !chat;
    const nodes = this.renderHistory(chat, chat?.messages || []);
    if (nodes.length === 0) {
      nodes.push(welcomeScreen());
    }
    this.list.replaceChildren(...nodes);
    this.pinned = true;
    this.scroll(true);
  }

  // notice shows one line above the messages; kind "engine" lets the engine check clear its own line later.
  notice(text, kind = "") {
    this.noticeKind = text ? kind : "";
    $("notice").textContent = text || "";
    $("notice").hidden = !text;
  }

  scroll(force = false) {
    if (force || this.pinned) {
      this.list.scrollTop = this.list.scrollHeight;
    }
  }

  busy(on) {
    $("stop").hidden = !on;
    $("send").setAttribute("aria-label", on ? "Queue message" : "Send");
    $("send").title = on ? "Queue message" : "Send";
    this.cb.onStreaming?.(on);
  }

  async regenerate() {
    if (!this.lastUserPrompt || this.controller || this.starting) {
      return;
    }
    await this.sendContent(this.lastUserPrompt);
  }

  async submit() {
    const content = this.input.value;
    const hasAttach = this.attach.hasItems();
    if (content.trim() === "" && !hasAttach) {
      return;
    }
    const attachments = this.attach.take();
    this.input.value = "";
    this.grow();
    if (this.controller || this.starting || this.compacting) {
      this.queue.push({ content, attachments });
      return;
    }
    await this.sendContent(content, attachments);
  }

  async sendContent(content, attachments = [], opts = {}) {
    this.notice("");
    this.recovery.hide();
    let id;
    // A second Enter while the chat is being created queues cleanly instead of creating a second chat
    this.starting = true;
    try {
      id = await this.cb.ensureChat();
    } catch (err) {
      this.notice(err.message);
      return;
    } finally {
      this.starting = false;
    }
    this.activeChatId = id;
    if (content.trim() !== "") {
      this.lastUserPrompt = content;
    }
    this.pinned = true;
    this.list.querySelector(".welcome")?.remove();
    const display = content.trim() !== "" ? content : (attachments[0]?.name || "");
    const userNode = messageNode({ role: "user", content: display, attachments }).li;
    this.list.append(userNode);
    await this.stream(id, content, attachments, userNode, opts);
  }

  async stream(id, content, attachments = [], userNode = null, opts = {}) {
    const answer = messageNode({ role: "assistant", content: "" }, { streaming: true });
    answer.li.setAttribute("aria-busy", "true");
    this.list.append(answer.li);
    this.scroll(true);
    this.controller = new AbortController();
    this.abortedByUser = false;
    this.sendQueuedNow = false;
    this.busy(true);
    const state = {
      id,
      idx: this.list.children.length - 1,
      answer,
      userNode,
      promptContent: content,
      promptAttachments: attachments,
      autoSummarized: Boolean(opts.autoSummarized),
      autoSummarize: null,
      text: "",
      reasoning: "",
      keepCard: false,
      thinkStart: 0,
      thinkDone: false,
    };
    try {
      await send(id, content, this.controller.signal, (name, data) => this.event(state, name, data), attachments, { force: Boolean(opts.force), reasoningEffort: this.cb.getThinkingEffort?.() || "" });
    } catch (err) {
      this.failed(state, err);
    } finally {
      await this.finishStream(state, id);
    }
  }

  async finishStream(state, id) {
    this.clearPrefill(state);
    this.finishThinking(state);
    state.answer.li.removeAttribute("aria-busy");
    if (!state.text && !state.reasoning) {
      state.answer.li.remove();
    }
    $("status").textContent = "Answer complete.";
    const sendNow = this.sendQueuedNow;
    const manualStop = this.abortedByUser && !sendNow;
    this.controller = null;
    this.abortedByUser = false;
    this.sendQueuedNow = false;
    this.busy(false);
    if (state.autoSummarize && this.activeChatId === id) {
      await this.autoSummarizeAndRetry(state.autoSummarize);
      return;
    }
    if (!state.keepCard && this.activeChatId === id) {
      await this.cb.reload(id);
    }
    await this.afterStream(id, sendNow, manualStop, state.keepCard);
  }

  async afterStream(id, sendNow, manualStop, keepCard) {
    if (keepCard || this.activeChatId !== id || !this.queue.hasItems()) {
      return;
    }
    if (manualStop) {
      if (this.input.value === "") {
        this.cancelQueued();
      }
      return;
    }
    if (sendNow || !manualStop) {
      const next = this.queue.shift();
      if (next) {
        await this.sendContent(next.content, next.attachments);
      }
    }
  }

  clearPrefill(state) {
    if (!state.answer.prefill) {
      return;
    }
    state.answer.prefill.remove();
    state.answer.prefill = null;
    state.answer.li.classList.remove("is-prefilling");
  }

  finishThinking(state) {
    if (!state.answer.thinking || state.thinkDone) {
      return;
    }
    state.thinkDone = true;
    const sec = Math.max(0.1, (performance.now() - state.thinkStart) / 1000).toFixed(1);
    const label = `Thought for ${sec}s`;
    state.answer.thinking.firstChild.textContent = label;
    state.answer.thinking.open = false;
    if (state.id) {
      this.thinkLabels.set(`${state.id}:${state.idx}`, label);
    }
  }

  event(state, name, data) {
    if (name === "start") {
      this.cb.updated(data);
    } else if (name === "delta") {
      this.delta(state, data);
    } else if (name === "tool") {
      this.handleToolEvent(state, data);
    } else if (name === "web_approval") {
      this.insertApprovalCard(state, buildWebApprovalCard(data, { onResolved: () => this.scroll(), onSettingsChanged: () => this.cb.onWebSettings?.(), onError: (m) => this.notice(m) }));
    } else if (name === "schedule_approval") {
      this.insertApprovalCard(state, buildScheduleApprovalCard(data, { onResolved: () => this.scroll(), onError: (m) => this.notice(m) }));
    } else if (name === "context_too_long") {
      this.handleContextTooLong(state, data);
    } else if (name === "model_missing" && data?.model) {
      this.showModelCard(state, data.model, data.task || "");
    } else if (name === "error") {
      this.notice(data.message);
    }
  }

  handleToolEvent(state, data) {
    this.clearPrefill(state);
    const line = ranLine(data.summary, data.failed);
    if (data.auto_approved) decorateAutoRanLine(line, () => this.cb.onWebSettings?.(), (m) => this.notice(m));
    state.answer.li.insertBefore(line, state.answer.text);
    if (data.changed) this.cb.canvas?.changed();
    if (data.sources?.length) this.cb.onWebSources?.();
    if (data.schedule_changed) this.cb.onScheduleChanged?.();
    this.scroll();
  }

  insertApprovalCard(state, card) {
    this.clearPrefill(state);
    state.answer.li.insertBefore(card, state.answer.text);
    this.scroll(true);
  }

  handleContextTooLong(state, data = null) {
    state.keepCard = true;
    state.userNode?.remove();
    if (state.autoSummarized || data?.lookback_enabled) {
      this.recovery.showTooLong();
      return;
    }
    state.autoSummarize = {
      id: state.id,
      content: state.promptContent,
      attachments: state.promptAttachments,
    };
  }

  showModelCard(state, model, task) {
    state.keepCard = true;
    const card = buildModelCard({
      model,
      task,
      onInstalled: () => this.cb.engineDown(),
    });
    this.list.append(card);
    this.scroll(true);
  }

  delta(state, data) {
    if (data.reasoning || data.text) {
      this.clearPrefill(state);
    }
    if (data.reasoning) {
      state.reasoning += data.reasoning;
      if (!state.answer.thinking) {
        state.thinkStart = performance.now();
        state.answer.thinking = thinkingBlock("", true, "Thinking...");
        state.answer.li.prepend(state.answer.thinking);
      }
      state.answer.thinking.lastChild.textContent = state.reasoning;
    }
    if (data.text) {
      this.finishThinking(state);
      state.text += data.text;
      state.answer.text.textContent = state.text;
    }
    this.scroll();
  }

  failed(state, err) {
    if (err.name === "AbortError") {
      return;
    }
    if (err.code === "coding_active") {
      mountCodingGuard(this, state, err.data || {});
      return;
    }
    if (err.code === "context_too_long") {
      this.handleContextTooLong(state);
      return;
    }
    if (err.code === "model_missing" && err.data?.model) {
      this.showModelCard(state, err.data.model, err.data.task || "");
      return;
    }
    if (err.code === "engine_down" || err.code === "engine_loading") {
      this.cb.engineDown();
      this.notice(err.message, "engine");
      return;
    }
    this.notice(err.message);
  }
}
