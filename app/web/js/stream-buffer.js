// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Frame-rate coalescing, incremental streaming Markdown, stream state helpers, and scroll pinning.
import { thinkingBlock } from "./chat-render.js";
import { t } from "./i18n.js";
import { renderMarkdown } from "./markdown.js";

const EMPTY_LINKS = new Map();
const MD_RENDER_INTERVAL_MS = 100;
const FENCE_RE = new RegExp("^(`{3,}|~{3,})");
const WS_RE = new RegExp("\\s+");

// createStreamCoalescer batches high-frequency stream deltas to at most one DOM update per animation frame.
export function createStreamCoalescer(onFlush, onCancel = null) {
  let frame = 0;
  let dirty = false;

  const run = () => {
    frame = 0;
    if (!dirty) {
      return;
    }
    dirty = false;
    onFlush(false);
  };

  return {
    schedule() {
      dirty = true;
      if (!frame) {
        frame = requestAnimationFrame(run);
      }
    },
    flushNow() {
      if (frame) {
        cancelAnimationFrame(frame);
        frame = 0;
      }
      if (dirty) {
        dirty = false;
        onFlush(true);
      } else {
        onFlush(true);
      }
    },
    cancel() {
      if (frame) {
        cancelAnimationFrame(frame);
        frame = 0;
      }
      dirty = false;
      onCancel?.();
    },
  };
}

// ScrollPinner follows streaming output at the bottom and detaches immediately when the user scrolls up.
export class ScrollPinner {
  constructor(list) {
    this.list = list;
    this.pinned = true;
    this.lastTouchY = null;
    this.wire();
  }

  wire() {
    this.list.addEventListener("scroll", () => {
      const gap = this.list.scrollHeight - this.list.scrollTop - this.list.clientHeight;
      this.pinned = gap < 48;
    }, { passive: true });
    this.list.addEventListener("wheel", (ev) => {
      if (ev.deltaY < 0) {
        this.pinned = false;
      }
    }, { passive: true });
    this.list.addEventListener("touchstart", (ev) => {
      this.lastTouchY = ev.touches?.[0]?.clientY ?? null;
    }, { passive: true });
    this.list.addEventListener("touchmove", (ev) => {
      const y = ev.touches?.[0]?.clientY;
      if (y !== undefined && this.lastTouchY !== null && y > this.lastTouchY) {
        this.pinned = false;
      }
      if (y !== undefined) {
        this.lastTouchY = y;
      }
    }, { passive: true });
  }

  pin() {
    this.pinned = true;
    this.scrollToBottom(true);
  }

  scrollToBottom(force = false) {
    if (force || this.pinned) {
      this.list.scrollTop = this.list.scrollHeight;
    }
  }
}

// stripPreviousTurnActions removes single-turn Edit and Regenerate controls from earlier messages.
export function stripPreviousTurnActions(list) {
  for (const btn of list.querySelectorAll('.msg-acts-user button[data-action="reuse"], .msg-acts-user button[aria-label="Reuse prompt"]')) {
    btn.remove();
  }
  for (const btn of list.querySelectorAll('.msg.assistant .msg-acts button[data-action="regenerate"], .msg.assistant .msg-acts button[aria-label="Regenerate"]')) {
    btn.remove();
  }
}

export function clearAnswerPrefill(state) {
  if (!state.answer.prefill) {
    return;
  }
  state.answer.prefill.remove();
  state.answer.prefill = null;
  state.answer.li.classList.remove("is-prefilling");
}

export function finishAnswerThinking(state, thinkLabels) {
  if (!state.answer.thinking || state.thinkDone) {
    return;
  }
  state.thinkDone = true;
  const sec = Math.max(0.1, (performance.now() - state.thinkStart) / 1000).toFixed(1);
  const label = t("chat.thought_for", { seconds: sec });
  state.answer.thinking.firstChild.textContent = label;
  state.answer.thinking.open = false;
  if (state.id) {
    thinkLabels.set(`${state.id}:${state.idx}`, label);
  }
}

export function queueStreamDelta(state, data) {
  if (data.reasoning) {
    state.reasoning += data.reasoning;
    state.pendingReasoning += data.reasoning;
    state.dirtyReasoning = true;
  }
  if (data.text) {
    state.text += data.text;
    state.dirtyText = true;
  }
  if (state.dirtyReasoning || state.dirtyText) {
    state.coalescer.schedule();
  }
}

export function flushStreamDelta(state, thinkLabels, onScroll, force = false) {
  if (force && state.mdTimer) {
    clearTimeout(state.mdTimer);
    state.mdTimer = 0;
  }
  if (!state.dirtyReasoning && !state.dirtyText) {
    return;
  }
  clearAnswerPrefill(state);
  if (state.dirtyReasoning) {
    updateStreamingThinking(state);
  }
  if (state.dirtyText) {
    updateStreamingMarkdown(state, thinkLabels, force);
  }
  onScroll();
}

function updateStreamingThinking(state) {
  if (!state.answer.thinking) {
    state.thinkStart = performance.now();
    state.answer.thinking = thinkingBlock("", true, t("common.thinking"));
    const body = state.answer.thinking.lastChild;
    state.reasoningNode = document.createTextNode("");
    body.replaceChildren(state.reasoningNode);
    state.reasoningPinned = true;
    body.addEventListener("scroll", () => {
      state.reasoningPinned = body.scrollHeight - body.scrollTop - body.clientHeight < 36;
    }, { passive: true });
    state.answer.li.prepend(state.answer.thinking);
  }
  if (state.pendingReasoning) {
    state.reasoningNode.appendData(state.pendingReasoning);
    state.pendingReasoning = "";
    if (state.reasoningPinned) {
      const body = state.answer.thinking.lastChild;
      body.scrollTop = body.scrollHeight;
    }
  }
  state.dirtyReasoning = false;
}

// splitCompletedMarkdownPrefix returns the byte offset of the last top-level block break (\n\n)
// outside fenced code blocks and Markdown tables starting at startIdx, so completed blocks are
// rendered once while only the active trailing block re-parses during streaming.
export function splitCompletedMarkdownPrefix(text, startIdx = 0) {
  let inFence = false;
  let fenceChar = "";
  let fenceLen = 0;
  let lastSafeEnd = startIdx;
  let pos = startIdx;
  while (pos < text.length) {
    const nl = text.indexOf("\n", pos);
    const lineEnd = nl === -1 ? text.length : nl;
    const line = text.slice(pos, lineEnd);
    const trimmed = line.trimStart();
    if (!inFence) {
      const m = trimmed.match(FENCE_RE);
      if (m) {
        inFence = true;
        fenceChar = m[1][0];
        fenceLen = m[1].length;
      }
    } else if (trimmed.startsWith(fenceChar.repeat(fenceLen)) && trimmed.slice(fenceLen).trim() === "") {
      inFence = false;
    }
    if (!inFence && nl !== -1 && line === "" && pos > startIdx) {
      const nextNl = text.indexOf("\n", nl + 1);
      const nextLine = text.slice(nl + 1, nextNl === -1 ? text.length : nextNl).trimStart();
      if (!nextLine.startsWith("|")) {
        lastSafeEnd = nl + 1;
      }
    }
    if (nl === -1) break;
    pos = nl + 1;
  }
  return lastSafeEnd;
}

// parseOpenFenceTail detects an active unclosed fenced code block at the end of a streaming tail.
export function parseOpenFenceTail(tail) {
  let inFence = false;
  let fenceChar = "";
  let fenceLen = 0;
  let fenceStart = -1;
  let fenceLang = "";
  let codeStart = -1;
  let pos = 0;
  while (pos < tail.length) {
    const nl = tail.indexOf("\n", pos);
    const lineEnd = nl === -1 ? tail.length : nl;
    const line = tail.slice(pos, lineEnd);
    const trimmed = line.trimStart();
    if (!inFence) {
      const m = trimmed.match(FENCE_RE);
      if (m) {
        inFence = true;
        fenceChar = m[1][0];
        fenceLen = m[1].length;
        fenceStart = pos;
        fenceLang = trimmed.slice(m[0].length).trim().split(WS_RE)[0] || "";
        codeStart = nl === -1 ? -1 : nl + 1;
      }
    } else if (trimmed.startsWith(fenceChar.repeat(fenceLen)) && trimmed.slice(fenceLen).trim() === "") {
      inFence = false;
      fenceStart = -1;
      codeStart = -1;
    }
    if (nl === -1) break;
    pos = nl + 1;
  }
  if (!inFence || codeStart === -1) {
    return null;
  }
  return { prefix: tail.slice(0, fenceStart), lang: fenceLang, codeText: tail.slice(codeStart), start: fenceStart };
}

function createStreamingCodeBlock(lang, initialCode) {
  const wrap = document.createElement("div");
  wrap.className = "code-block";
  const head = document.createElement("div");
  head.className = "code-head";
  const langEl = document.createElement("span");
  langEl.className = "code-lang";
  langEl.textContent = lang || t("markdown.code_fallback");
  if (!lang) {
    langEl.dataset.i18n = "markdown.code_fallback";
  }
  const copy = document.createElement("button");
  copy.className = "code-copy";
  copy.type = "button";
  copy.textContent = t("common.copy");
  copy.dataset.i18n = "common.copy";
  copy.disabled = true;
  head.append(langEl, copy);
  const pre = document.createElement("pre");
  const code = document.createElement("code");
  const textNode = document.createTextNode(initialCode);
  code.append(textNode);
  pre.append(code);
  wrap.append(head, pre);
  return { wrap, textNode };
}

function ensureStreamingHosts(state) {
  if (!state.committedHost) {
    state.committedHost = document.createElement("div");
    state.committedHost.className = "md-stream-committed";
    state.tailHost = document.createElement("div");
    state.tailHost.className = "md-stream-tail";
    state.answer.text.replaceChildren(state.committedHost, state.tailHost);
  }
}

function updateStreamingTail(state, tail, opts, force) {
  if (!force) {
    const fence = parseOpenFenceTail(tail);
    if (fence) {
      const key = `${state.committedLen}:${fence.start}:${fence.lang}`;
      if (state.openFence && state.openFence.key === key) {
        const added = fence.codeText.slice(state.openFence.len);
        if (added) {
          state.openFence.textNode.appendData(added);
          state.openFence.len = fence.codeText.length;
        }
        return;
      }
      const { wrap, textNode } = createStreamingCodeBlock(fence.lang, fence.codeText);
      const nodes = fence.prefix ? [renderMarkdown(fence.prefix, EMPTY_LINKS, () => {}, opts), wrap] : [wrap];
      state.tailHost.replaceChildren(...nodes);
      state.openFence = { key, textNode, len: fence.codeText.length };
      return;
    }
  }
  state.openFence = null;
  if (tail) {
    state.tailHost.replaceChildren(renderMarkdown(tail, EMPTY_LINKS, () => {}, opts));
  } else {
    state.tailHost.replaceChildren();
  }
}

function updateStreamingMarkdown(state, thinkLabels, force) {
  finishAnswerThinking(state, thinkLabels);
  const now = performance.now();
  const wait = state.lastMdRender ? MD_RENDER_INTERVAL_MS - (now - state.lastMdRender) : 0;
  if (!force && wait > 0) {
    if (!state.mdTimer) {
      state.mdTimer = setTimeout(() => {
        state.mdTimer = 0;
        state.coalescer.schedule();
      }, wait);
    }
    return;
  }
  if (state.mdTimer) {
    clearTimeout(state.mdTimer);
    state.mdTimer = 0;
  }
  state.lastMdRender = now;
  state.dirtyText = false;
  const opts = { onOpenDocument: state.onOpenDocument, onOpenNote: state.onOpenNote };
  ensureStreamingHosts(state);
  const nextCommitted = splitCompletedMarkdownPrefix(state.text, state.committedLen);
  if (nextCommitted > state.committedLen) {
    state.openFence = null;
    const chunk = state.text.slice(state.committedLen, nextCommitted);
    state.committedLen = nextCommitted;
    state.committedHost.append(renderMarkdown(chunk, EMPTY_LINKS, () => {}, opts));
  }
  updateStreamingTail(state, state.text.slice(state.committedLen), opts, force);
}

export function clearStreamTimers(state) {
  if (state.mdTimer) {
    clearTimeout(state.mdTimer);
    state.mdTimer = 0;
  }
  state.coalescer?.cancel();
}

export function newStreamState(fields, thinkLabels, onScroll) {
  const state = {
    ...fields,
    autoSummarize: null,
    doneMessage: null,
    hasTool: false,
    text: "",
    reasoning: "",
    pendingReasoning: "",
    reasoningNode: null,
    reasoningPinned: true,
    committedHost: null,
    tailHost: null,
    committedLen: 0,
    openFence: null,
    dirtyText: false,
    dirtyReasoning: false,
    lastMdRender: 0,
    mdTimer: 0,
    keepCard: false,
    errored: false,
    thinkStart: 0,
    thinkDone: false,
    coalescer: null,
  };
  state.coalescer = createStreamCoalescer(
    (force) => flushStreamDelta(state, thinkLabels, onScroll, force),
    () => {
      if (state.mdTimer) {
        clearTimeout(state.mdTimer);
        state.mdTimer = 0;
      }
    },
  );
  return state;
}
