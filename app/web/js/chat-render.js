// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// DOM node builders for chat turns, thinking blocks, and prefill indicators (strict CSP, DOM only).
import { assistantActions, userActions } from "./chat-actions.js";
import { linkTimeMarks } from "./chat-marks.js";
import { renderCitations } from "./citations.js";
import { renderSentChips } from "./composer-attach.js";
import { t } from "./i18n.js";
import { renderMarkdown } from "./markdown.js";
import { localizeToolSummary, splitRanSummary } from "./tool-summary.js";
import { decorateAutoRanLine, renderWebSources } from "./web-approval.js";

const EMPTY_LINKS = new Map();

export function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) {
    node.className = cls;
  }
  if (text !== undefined) {
    node.textContent = text;
  }
  return node;
}

// answerOutcomeKey names the one final state of an answer for the screen-reader status: stopped, failed, or complete.
export function answerOutcomeKey(state, manualStop) {
  if (manualStop) return "chat.stopped_early";
  if (state.errored) return "chat.answer_failed";
  return state.keepCard ? "" : "chat.answer_complete";
}

// dropEndMarker removes "Stopped before the end." from the last answer. After a broken connection the server stores
// the partial answer as stopped; the error notice already says what happened, so the answer keeps no second marker.
export function dropEndMarker(list) {
  list.querySelector("li.msg.assistant:last-of-type .cut")?.remove();
}

// noteAfterMessage puts a line right after the message it is about; false when that message is not on screen.
export function noteAfterMessage(node, text) {
  if (!node?.isConnected) return false;
  const note = el("li", "msg-note notice", text);
  note.setAttribute("role", "alert");
  node.after(note);
  return true;
}

export function thinkingBlock(text, open = false, label = t("chat.thought")) {
  const box = el("details", "thinking");
  box.open = open;
  box.append(el("summary", "", label), el("div", "", text));
  return box;
}

export function prefillDots() {
  const wrap = el("div", "prefill-dots");
  wrap.setAttribute("aria-label", t("chat.preparing_answer"));
  wrap.append(el("span"), el("span"), el("span"));
  return wrap;
}

export function noteNameFrom(title, content) {
  const fallbackName = t("chat.default_note_name");
  const newChatLabel = t("nav.new_chat");
  const heading = /^#{1,6}\s+(.+?)\s*#*$/m.exec(String(content || ""));
  const paras = String(content || "").split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean);
  const fallbackLine = (paras.length > 1 ? paras[paras.length - 1] : paras[0] || "").split("\n")[0] || fallbackName;
  const isDefaultTitle = !title || title === "New chat" || title === newChatLabel;
  const raw = heading ? heading[1] : (!isDefaultTitle ? title : fallbackLine);
  const base = raw
    .replace(/[/\\:*?"<>|#`]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 60);
  return base || fallbackName;
}

// ranLine renders a quiet localized summary of a tool call above an assistant answer.
export function ranLine(summary, failed) {
  const line = el("div", failed ? "ran-line failed" : "ran-line");
  const [lead, tail] = splitRanSummary(localizeToolSummary(summary));
  line.append(el("b", "", lead), tail);
  return line;
}

function messageBody(m, streaming, opts) {
  if (m.role === "assistant" && !streaming) {
    const body = el("div", "md");
    body.dir = "auto";
    body.append(renderMarkdown(m.content || "", EMPTY_LINKS, () => {}, {
      onOpenDocument: opts.onOpenDocument,
      onOpenNote: opts.onOpenNote,
    }));
    if (opts.marks && opts.marks.can()) {
      linkTimeMarks(body, opts.marks.jump);
    }
    return body;
  }
  if (m.role === "user") {
    const bubble = el("div", "user-bubble");
    bubble.dir = "auto";
    if (m.attachments && m.attachments.length > 0) {
      bubble.append(renderSentChips(m.attachments, opts.onToggleAttachmentScope));
    }
    if (m.content) {
      const span = el("span", "", m.content);
      span.dir = "auto";
      bubble.append(span);
    }
    return bubble;
  }
  if (m.role === "assistant" && streaming) {
    const body = el("div", "md stream-text");
    body.dir = "auto";
    return body;
  }
  const fallback = el("span", "", m.content || "");
  fallback.dir = "auto";
  return fallback;
}

function messageActionRow(m, opts) {
  if (opts.streaming) {
    return null;
  }
  if (m.role === "assistant" && m.content) {
    return assistantActions(m.content, { ...opts, scope: m.scope || "" });
  }
  if (m.role === "user" && (opts.onToggleScope || (opts.isLastUser && opts.onEdit))) {
    return userActions(m.content || "", opts.isLastUser ? opts.onEdit : null, {
      scope: m.scope || "",
      onToggleScope: opts.onToggleScope,
    });
  }
  return null;
}

function appendRanLines(li, ran, opts) {
  for (const r of ran || []) {
    const line = ranLine(r.text, r.failed);
    if (r.auto_approved) {
      decorateAutoRanLine(line, opts.onWebSettings, opts.onNotice);
    }
    li.append(line);
  }
}

function appendMessageExtras(li, m, streaming, opts) {
  if (!streaming && m.citations?.length) {
    const strip = renderCitations(m.citations, opts);
    if (strip) {
      li.append(strip);
    }
  }
  if (!streaming && m.sources?.length) {
    li.append(renderWebSources(m.sources, opts.onOpenSource));
  }
  if (m.stopped) {
    li.append(el("span", "cut", t("chat.stopped_early")));
  } else if (!streaming && (m.ended === "length" || m.ended === "loop")) {
    const note = el("span", "cut", t(m.ended === "loop" ? "chat.ended_loop" : "chat.ended_length"));
    note.dataset.ended = m.ended;
    li.append(note);
  }
  const usage = !streaming ? usageLine(m.usage) : null;
  if (usage) {
    li.append(usage);
  }
  const actions = messageActionRow(m, opts);
  if (actions) {
    li.append(actions);
  }
}

// compactCount writes 13200 as "13.2K" so the line stays short.
function compactCount(n) {
  return n >= 1000 ? `${(n / 1000).toFixed(1).replace(/\.0$/, "")}K` : String(n);
}

// usageLine says under an answer how much of the context window the conversation fills and how fast the model wrote
// it. The engine sends the numbers of the last step of the answer; without them there is no line.
function usageLine(u) {
  if (!u || !(u.prompt + u.completion > 0)) {
    return null;
  }
  const used = compactCount(u.prompt + u.completion);
  const parts = [u.ctx > 0
    ? t("chat.usage_context", { used, total: compactCount(u.ctx) })
    : t("chat.usage_context_open", { used })];
  if (u.per_second > 0) {
    parts.push(t("chat.usage_speed", { rate: String(Math.round(u.per_second)) }));
  }
  return el("span", "usage", parts.join(" \u00b7 "));
}

// messageNode builds one message; the answer node keeps references to update it while it streams.
export function messageNode(m, opts = {}) {
  const li = el("li", `msg ${m.role}${m.scope === "local" ? " is-local" : ""}`);
  const streaming = Boolean(opts.streaming);
  const parts = { li, thinking: null, prefill: null, text: messageBody(m, streaming, opts) };
  if (m.reasoning) {
    const label = opts.thinkLabel || t(streaming ? "common.thinking" : "chat.thought");
    parts.thinking = thinkingBlock(m.reasoning, streaming, label);
    li.append(parts.thinking);
  }
  appendRanLines(li, m.ran, opts);
  if (streaming && m.role === "assistant" && !m.content && !m.reasoning) {
    li.classList.add("is-prefilling");
    parts.prefill = prefillDots();
    li.append(parts.prefill);
  }
  li.append(parts.text);
  appendMessageExtras(li, m, streaming, opts);
  return parts;
}
