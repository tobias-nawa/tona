// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The chat in the middle: messages, live streaming, prefill indicator, compaction, and non-blocking message queue.
// Text is set with textContent only, so model output can never become markup.
import { api, canvasApi, notesApi, send } from "./api.js";
import { saveChatNote, sendChatToCanvas, userActions, welcomeScreen } from "./chat-actions.js";
import { CompactRecovery, compactDivider } from "./chat-compact.js";
import { markFailedEnd, showFailure } from "./chat-cut.js";
import { refusedByEngine } from "./chat-refusal.js";
import { autoSummarizeAndRetry } from "./chat-summarize.js";
import { MessageQueue } from "./chat-queue.js";
import { scopeHandlers, scopeIdentity } from "./chat-scope.js";
import { answerOutcomeKey, messageNode, noteNameFrom, ranLine } from "./chat-render.js";
import { ComposerDrafts } from "./composer-drafts.js";
import { ComposerAttachments, uploadPendingAttachments } from "./composer-attach.js";
import { onLocaleChange, t } from "./i18n.js";
import { displayTitle } from "./list.js";
import { buildModelCard } from "./model-card.js";
import { isPaired } from "./paired.js";
import { buildWebApprovalCard, decorateAutoRanLine } from "./web-approval.js";
import { buildScheduleApprovalCard } from "./scheduled-approval.js";
import { mountCodingGuard } from "./scheduler-card.js";
import { ScrollPinner, clearAnswerPrefill, clearStreamTimers, finishAnswerThinking, newStreamState, queueStreamDelta, stripPreviousTurnActions } from "./stream-buffer.js";

const $ = (id) => document.getElementById(id);
// Server stream.go persists the user turn before calling the engine; only context_too_long and coding_active call DropLast.
// Delay before the second chat fetch after Stop. The server saves the partial answer only once its run ends, which can
// land just after the first fetch. The fetch is a convenience: scope toggles carry the message identity, so
// correctness does not depend on this value.
const STOP_SETTLE_MS = 1500;
const PERSISTED_SEND_ERRORS = new Set(["model_missing", "engine_down", "engine_loading", "engine_key", "engine_error"]);

export class ChatView {
  constructor(callbacks) {
    this.cb = callbacks; // ensureChat, updated, reload, engineDown, noteSaved, onStreaming
    this.list = $("messages");
    this.input = $("input");
    this.pinner = new ScrollPinner(this.list);
    this.controller = null;
    this.starting = false;
    this.startingGen = 0;
    this.switchGen = 0;
    this.lastUserPrompt = "";
    this.lastUserAttachments = [];
    this.chatTitle = t("nav.new_chat");
    this.activeChatId = null;
    this.messageCount = 0;
    this.abortedByUser = false;
    this.sendQueuedNow = false;
    this.thinkLabels = new Map();
    this.drafts = new ComposerDrafts(this.input, () => this.grow());
    this.attach = new ComposerAttachments({
      onChange: () => this.grow(),
      onError: (msg) => this.notice(msg),
      onAudioFile: (file) => this.cb.onAudioFile?.(file),
    });
    this.queue = new MessageQueue({ onSendNow: () => this.sendNow(), onCancel: () => this.cancelQueued() });
    this.recovery = new CompactRecovery({ onNewChat: () => this.cb.onNewChat?.() });
    this.compacting = false;
    this.wire();
    onLocaleChange(() => { $("chat-title").textContent = this.activeChatId ? this.chatTitle : t("nav.new_chat"); if (!this.activeChatId) this.list.querySelector(".welcome")?.replaceWith(welcomeScreen()); });
  }

  wire() {
    $("compose").addEventListener("submit", (ev) => { ev.preventDefault(); this.submit(); });
    this.input.addEventListener("keydown", (ev) => this.onKey(ev));
    this.input.addEventListener("input", () => this.grow());
    $("stop").addEventListener("click", () => this.stop());
  }

  onKey(ev) {
    if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); this.submit(); }
    else if (ev.key === "ArrowUp" && this.input.value === "" && this.lastUserPrompt && !this.controller) { ev.preventDefault(); this.editPrompt(this.lastUserPrompt); }
  }

  editPrompt(text) {
    this.input.value = text;
    this.grow();
    this.input.focus();
    this.input.setSelectionRange(text.length, text.length);
  }

  stop() {
    if (!this.controller) return false;
    this.abortedByUser = true;
    this.sendQueuedNow = false;
    this.controller.abort();
    return true;
  }

  // cancelForSwitch clears any queued message and stops an active stream when switching to another chat.
  cancelForSwitch() { this.switchGen++; this.queue.clear(); this.recovery.hide(); this.stop(); }

  isBusy() { return Boolean(this.controller || this.starting || this.compacting); }

  sendNow() {
    if (!this.queue.hasItems() || this.starting || this.compacting) return;
    if (this.controller) {
      this.sendQueuedNow = true;
      this.abortedByUser = false;
      this.controller.abort();
      return;
    }
    const next = this.queue.shift();
    if (next) this.sendContent(next.content, next.attachments, next.opts);
  }

  cancelQueued() {
    const item = this.queue.shift();
    if (!item) return;
    if (item.attachments?.length && !this.attach.hasItems()) this.attach.restore(item.attachments);
    if (this.input.value === "" && item.content) this.editPrompt(item.content);
  }

  restoreUnsent(content, attachments, opts) {
    if (!content && attachments.length === 0) return;
    if (this.input.value === "" && !this.attach.hasItems()) {
      if (attachments.length) this.attach.restore(attachments);
      if (content) this.editPrompt(content);
      else this.grow();
    } else {
      this.queue.unshift({ content, attachments, opts });
    }
  }

  restoreIfEmpty(content, attachments = []) {
    if (this.input.value === "" && !this.attach.hasItems()) this.restoreUnsent(content, attachments || [], {});
  }

  grow() {
    $("compose").classList.toggle("has-text", this.input.value !== "" || this.attach.hasItems());
    this.input.style.height = "auto";
    // scrollHeight is 0 while another view hides the chat: keep "auto" so the input does not collapse
    if (this.input.scrollHeight > 0) this.input.style.height = `${this.input.scrollHeight}px`;
  }

  saveToNotes(content, opts = {}) {
    return saveChatNote(notesApi, noteNameFrom(this.chatTitle, content), content, this.cb.noteSaved, (m) => this.notice(m), opts);
  }

  sendToCanvas(content, opts = {}) {
    return sendChatToCanvas(canvasApi, () => this.activeChatId || this.cb.ensureChat(), content, () => this.cb.canvas?.changed(), (m) => this.notice(m), opts);
  }

  scopeCtx() {
    return { notice: (m) => this.notice(m), reload: (id) => this.cb.reload(id) };
  }

  msgOpts(chatId, idx, canRegenerate, isLastUser = false, msg = null) {
    const scoped = chatId ? scopeHandlers(chatId, () => ({ index: idx, expect: scopeIdentity(msg) }), this.scopeCtx()) : {};
    return {
      isLastUser,
      canRegenerate,
      thinkLabel: chatId ? this.thinkLabels.get(`${chatId}:${idx}`) : undefined,
      marks: this.cb.canvas,
      onEdit: (text) => this.editPrompt(text),
      onRegenerate: () => this.regenerate(),
      onSaveNote: (text, opts) => this.saveToNotes(text, opts),
      onSendCanvas: (text, opts) => this.sendToCanvas(text, opts),
      onToggleScope: scoped.onToggleScope || null,
      onToggleAttachmentScope: scoped.onToggleAttachmentScope || null,
      onOpenSource: (id) => this.cb.openSource?.(id),
      onOpenDocument: (id, page) => this.cb.openDocument?.(id, page),
      onOpenNote: (path) => this.cb.openNote?.(path),
      onWebSettings: () => this.cb.onWebSettings?.(),
      onNotice: (m) => this.notice(m),
    };
  }

  renderHistory(chat, msgs) {
    let lastCompactIdx = -1;
    let lastUserIdx = -1;
    let lastAsstIdx = -1;
    msgs.forEach((m, idx) => {
      if (m.role === "compact") lastCompactIdx = idx;
      else if (m.role === "user") lastUserIdx = idx;
      else if (m.role === "assistant") lastAsstIdx = idx;
    });
    this.lastUserPrompt = lastUserIdx >= 0 ? msgs[lastUserIdx].content || "" : "";
    return msgs.map((m, idx) => {
      if (m.role === "compact") return compactDivider(m);
      const node = messageNode(m, this.msgOpts(chat?.id, idx, idx === lastAsstIdx && Boolean(this.lastUserPrompt), idx === lastUserIdx, m)).li;
      if (lastCompactIdx >= 0 && idx < lastCompactIdx) node.classList.add("archived");
      return node;
    });
  }

  show(chat, { preserveQueue = false } = {}) {
    const nextId = chat ? chat.id : null;
    if (nextId !== this.activeChatId) {
      const creating = this.starting && this.startingGen === this.switchGen && this.activeChatId === null && nextId !== null;
      if (!preserveQueue && !creating) this.queue.clear();
      this.recovery.hide();
      this.lastUserAttachments = [];
      if (!creating) [this.attach, this.drafts].forEach((c) => c.switchChat(this.activeChatId, nextId));
      this.activeChatId = nextId;
    }
    this.chatTitle = chat ? displayTitle(chat.title) : t("nav.new_chat", null, "New chat");
    $("chat-title").textContent = this.chatTitle;
    $("rename").disabled = !chat;
    $("delete").disabled = !chat;
    $("more").disabled = !chat;
    const msgs = chat?.messages || [];
    this.messageCount = msgs.length;
    const nodes = this.renderHistory(chat, msgs);
    if (nodes.length === 0) nodes.push(welcomeScreen());
    this.list.replaceChildren(...nodes);
    this.pinner.pin();
  }

  // notice shows one line above the messages; kind "engine" lets the engine check clear its own line later.
  notice(text, kind = "") { this.noticeKind = text ? kind : ""; $("notice").textContent = text || ""; $("notice").hidden = !text; }

  scroll(force = false) { this.pinner.scrollToBottom(force); }

  busy(on) {
    $("stop").hidden = !on;
    const sendLabel = t(on ? "chat.queue_message" : "common.send");
    $("send").setAttribute("aria-label", sendLabel);
    $("send").title = sendLabel;
    this.cb.onStreaming?.(on);
  }

  async regenerate() {
    if ((!this.lastUserPrompt && this.lastUserAttachments.length === 0) || this.isBusy()) return;
    await this.sendContent(this.lastUserPrompt, this.lastUserAttachments);
  }

  async submit() {
    const content = this.input.value;
    if (content.trim() === "" && !this.attach.hasItems()) return;
    const attachments = this.attach.take();
    this.input.value = "";
    this.grow();
    if (this.isBusy()) { this.queue.push({ content, attachments }); return; }
    await this.sendContent(content, attachments);
  }

  async sendContent(content, attachments = [], opts = {}) {
    this.notice("");
    this.recovery.hide();
    const gen = this.switchGen;
    let id, wireAttachments;
    // A second Enter while the chat is being created or files upload queues cleanly instead of racing
    this.starting = true;
    this.startingGen = gen;
    try {
      id = await this.cb.ensureChat();
      if (!id || gen !== this.switchGen) {
        return;
      }
      this.activeChatId = id;
      wireAttachments = await uploadPendingAttachments(attachments, id);
    } catch (err) {
      if (gen === this.switchGen) { this.restoreUnsent(content, attachments, opts); this.notice(err.message); }
      return;
    } finally {
      this.starting = false;
    }
    if (gen !== this.switchGen) return;
    if (content.trim() !== "" || attachments.length > 0) {
      this.lastUserPrompt = content;
      this.lastUserAttachments = attachments.slice();
    }
    this.pinner.pin();
    this.list.querySelector(".welcome")?.remove();
    const display = content.trim() !== "" ? content : (attachments[0]?.name || "");
    const implicitLocal = content.trim() === "" && attachments.length > 0 && attachments.every((a) => a.scope === "local");
    const userScope = implicitLocal ? "local" : "";
    // Position and time of the stored user message arrive with the stream's start event.
    const userRef = { index: this.messageCount, expect: null };
    this.messageCount += 1;
    const userNode = messageNode({ role: "user", content: display, attachments, scope: userScope }, {
      onToggleAttachmentScope: scopeHandlers(id, () => userRef, this.scopeCtx()).onToggleAttachmentScope,
    }).li;
    this.list.append(userNode);
    await this.stream(id, content, wireAttachments, userNode, { ...opts, userDisplay: display, userScope, rawAttachments: attachments, userRef });
  }

  async stream(id, content, attachments = [], userNode = null, opts = {}) {
    const answer = messageNode({ role: "assistant", content: "" }, { streaming: true });
    answer.li.setAttribute("aria-busy", "true");
    this.list.append(answer.li);
    const asstIdx = this.messageCount;
    this.messageCount += 1;
    this.scroll(true);
    const controller = new AbortController();
    this.controller = controller;
    this.abortedByUser = false;
    this.sendQueuedNow = false;
    this.busy(true);
    const state = newStreamState({
      id, controller, idx: asstIdx, switchGen: this.switchGen, answer, userNode,
      started: false, userCountDropped: false,
      userDisplay: opts.userDisplay || content,
      userScope: opts.userScope || "",
      userRef: opts.userRef || { index: Math.max(0, asstIdx - 1), expect: null },
      promptContent: content, promptAttachments: opts.rawAttachments || attachments,
      autoSummarized: Boolean(opts.autoSummarized),
      onOpenDocument: (docId, page) => this.cb.openDocument?.(docId, page),
      onOpenNote: (path) => this.cb.openNote?.(path),
    }, this.thinkLabels, () => this.scroll());
    try {
      await send(id, content, controller.signal, (name, data) => this.event(state, name, data), attachments, { force: Boolean(opts.force), reasoningEffort: this.cb.getThinkingEffort?.() || "" });
    } catch (err) {
      this.failed(state, err);
    } finally {
      await this.finishStream(state, id);
    }
  }

  async finishStream(state, id) {
    if (this.controller !== state.controller) {
      clearStreamTimers(state);
      return;
    }
    const switched = state.switchGen !== this.switchGen;
    if (switched) clearStreamTimers(state);
    else state.coalescer.flushNow();
    clearAnswerPrefill(state);
    finishAnswerThinking(state, this.thinkLabels);
    state.answer.li.removeAttribute("aria-busy");
    if (!switched) this.dropEmptyAnswer(state, id);
    const sendNow = this.sendQueuedNow;
    const manualStop = this.abortedByUser && !sendNow;
    this.controller = null;
    this.abortedByUser = false;
    this.sendQueuedNow = false;
    this.busy(false);
    if (!switched) await this.settleFinishedStream(state, id, sendNow, manualStop);
  }

  async settleFinishedStream(state, id, sendNow, manualStop) {
    const statusEl = $("status");
    if (statusEl) {
      statusEl.textContent = "";
      const outcome = answerOutcomeKey(state, manualStop);
      if (outcome) requestAnimationFrame(() => { statusEl.textContent = t(outcome); });
    }
    if (state.autoSummarize && this.activeChatId === id) {
      await autoSummarizeAndRetry(this, state.autoSummarize);
      return;
    }
    if (!state.keepCard && this.activeChatId === id) {
      if (state.doneMessage && state.answer.li.isConnected) this.replaceFinishedAnswer(state);
      else if (state.text || state.reasoning || state.hasTool) await this.cb.reload(id);
      markFailedEnd(this.list, state);
      if (!state.doneMessage && state.controller.signal.aborted) this.reloadAfterStop(id);
    }
    await this.afterStream(id, sendNow, manualStop, state.keepCard, state.errored);
  }

  // After Stop the server still saves the partial answer once its run ends, usually just after this reload. One
  // later reload picks it up; scope toggles stay safe in between because they carry the message identity.
  reloadAfterStop(id) {
    setTimeout(() => {
      if (this.activeChatId === id && !this.controller) this.cb.reload(id);
    }, STOP_SETTLE_MS);
  }

  replaceFinishedAnswer(state) {
    stripPreviousTurnActions(this.list);
    if (state.userNode?.isConnected && state.userDisplay && !state.userNode.querySelector(".msg-acts-user")) {
      state.userNode.append(userActions(state.userDisplay, (t) => this.editPrompt(t), {
        scope: state.userScope || "",
        onToggleScope: scopeHandlers(state.id, () => state.userRef, this.scopeCtx()).onToggleScope,
      }));
    }
    const doneIdx = Number.isInteger(state.doneMessage.index) ? state.doneMessage.index : state.idx;
    const node = messageNode(state.doneMessage, this.msgOpts(state.id, doneIdx, Boolean(this.lastUserPrompt), false, state.doneMessage)).li;
    state.answer.li.replaceWith(node);
    this.scroll();
  }

  async afterStream(id, sendNow, manualStop, keepCard, errored = false) {
    if (keepCard || errored || this.activeChatId !== id || !this.queue.hasItems()) return;
    if (manualStop) {
      if (this.input.value === "") this.cancelQueued();
      return;
    }
    if (sendNow || !manualStop) {
      const next = this.queue.shift();
      if (next) await this.sendContent(next.content, next.attachments, next.opts);
    }
  }

  event(state, name, data) {
    if (this.controller !== state.controller) return;
    if (name === "start") {
      state.started = true;
      if (Number.isInteger(data?.user_index) && data.user_time) {
        state.userRef.index = data.user_index;
        state.userRef.expect = { role: "user", time: data.user_time };
      }
      this.cb.updated(data);
    } else if (name === "delta") {
      queueStreamDelta(state, data);
    } else if (name === "done") {
      state.doneMessage = data;
    } else if (name === "tool") {
      state.coalescer.flushNow();
      this.handleToolEvent(state, data);
    } else if (name === "web_approval") {
      state.coalescer.flushNow();
      this.insertApprovalCard(state, buildWebApprovalCard(data, { onResolved: () => this.scroll(), onSettingsChanged: () => this.cb.onWebSettings?.(), onError: (m) => this.notice(m) }));
    } else if (name === "schedule_approval") {
      state.coalescer.flushNow();
      this.insertApprovalCard(state, buildScheduleApprovalCard(data, { onResolved: () => this.scroll(), onError: (m) => this.notice(m) }));
    } else if (name === "context_too_long") {
      this.handleContextTooLong(state, data);
    } else if (name === "model_missing" && data?.model) {
      this.showModelCard(state, data.model, data.task || "");
    } else if (name === "error") {
      showFailure(this, state, data);
    }
  }

  handleToolEvent(state, data) {
    state.hasTool = true;
    clearAnswerPrefill(state);
    const line = ranLine(data.summary, data.failed);
    if (data.auto_approved) decorateAutoRanLine(line, () => this.cb.onWebSettings?.(), (m) => this.notice(m));
    state.answer.li.insertBefore(line, state.answer.text);
    if (data.changed) this.cb.canvas?.changed();
    if (data.note_changed) this.cb.noteSaved?.();
    if (data.sources?.length) this.cb.onWebSources?.();
    if (data.schedule_changed) this.cb.onScheduleChanged?.();
    if (data.todo_changed) this.cb.onTodoChanged?.();
    this.scroll();
  }

  insertApprovalCard(state, card) {
    clearAnswerPrefill(state);
    state.answer.li.insertBefore(card, state.answer.text);
    this.scroll(true);
  }

  dropEmptyAnswer(state, id) {
    if (state.text || state.reasoning || state.hasTool || state.doneMessage) return;
    const hadAnswer = state.answer.li.isConnected;
    state.answer.li.remove();
    if (hadAnswer && this.activeChatId === id) this.messageCount = Math.max(0, this.messageCount - 1);
  }

  dropUnsentUserNode(state, removeNode = true) {
    const hadNode = Boolean(state.userNode?.isConnected);
    if (removeNode && hadNode) state.userNode.remove();
    if (hadNode && !state.userCountDropped && this.activeChatId === state.id) {
      state.userCountDropped = true;
      this.messageCount = Math.max(0, this.messageCount - 1);
    }
  }

  handleContextTooLong(state, data = null) {
    state.keepCard = true;
    this.dropUnsentUserNode(state);
    if (state.autoSummarized || data?.lookback_enabled) {
      this.recovery.showTooLong(Boolean(data?.lookback_enabled));
      this.restoreIfEmpty(state.promptContent, state.promptAttachments);
      return;
    }
    state.autoSummarize = { id: state.id, content: state.promptContent, attachments: state.promptAttachments };
  }

  showModelCard(state, model, task) {
    if (isPaired()) { // the install routes are desktop-only: point to the host instead of a dead card
      state.errored = true;
      return this.notice(t("chat.model_missing_paired"));
    }
    state.keepCard = true;
    const card = buildModelCard({ model, task, onInstalled: () => this.cb.engineDown() });
    this.list.append(card);
    this.scroll(true);
  }

  failed(state, err) {
    if (err.name === "AbortError") return;
    state.errored = true;
    if (err.code === "coding_active") {
      this.dropUnsentUserNode(state, false);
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
    if (refusedByEngine(this, state, err)) return;
    if (!state.started && !state.text && !state.reasoning && !PERSISTED_SEND_ERRORS.has(err?.code)) {
      this.dropUnsentUserNode(state);
      this.restoreIfEmpty(state.promptContent, state.promptAttachments);
    }
    showFailure(this, state, err);
  }
}
