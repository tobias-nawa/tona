// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Frame-rate coalescing, stream state helpers, and user-friendly scroll pinning for SSE token streams.
import { thinkingBlock } from "./chat-render.js";

// createStreamCoalescer batches high-frequency stream deltas to at most one DOM update per animation frame.
export function createStreamCoalescer(onFlush) {
  let frame = 0;
  let dirty = false;

  const run = () => {
    frame = 0;
    if (!dirty) {
      return;
    }
    dirty = false;
    onFlush();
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
        onFlush();
      }
    },
    cancel() {
      if (frame) {
        cancelAnimationFrame(frame);
        frame = 0;
      }
      dirty = false;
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
  for (const row of list.querySelectorAll(".msg-acts-user")) {
    row.remove();
  }
  for (const btn of list.querySelectorAll('.msg.assistant .msg-acts button[aria-label="Regenerate"]')) {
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
  const label = `Thought for ${sec}s`;
  state.answer.thinking.firstChild.textContent = label;
  state.answer.thinking.open = false;
  if (state.id) {
    thinkLabels.set(`${state.id}:${state.idx}`, label);
  }
}

export function queueStreamDelta(state, data) {
  if (data.reasoning) {
    state.reasoning += data.reasoning;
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

export function flushStreamDelta(state, thinkLabels, onScroll) {
  if (!state.dirtyReasoning && !state.dirtyText) {
    return;
  }
  clearAnswerPrefill(state);
  if (state.dirtyReasoning) {
    if (!state.answer.thinking) {
      state.thinkStart = performance.now();
      state.answer.thinking = thinkingBlock("", true, "Thinking...");
      state.answer.li.prepend(state.answer.thinking);
    }
    state.answer.thinking.lastChild.textContent = state.reasoning;
    state.dirtyReasoning = false;
  }
  if (state.dirtyText) {
    finishAnswerThinking(state, thinkLabels);
    state.answer.text.textContent = state.text;
    state.dirtyText = false;
  }
  onScroll();
}

export function newStreamState(fields, thinkLabels, onScroll) {
  const state = {
    ...fields,
    autoSummarize: null,
    doneMessage: null,
    text: "",
    reasoning: "",
    dirtyText: false,
    dirtyReasoning: false,
    keepCard: false,
    thinkStart: 0,
    thinkDone: false,
    coalescer: null,
  };
  state.coalescer = createStreamCoalescer(() => flushStreamDelta(state, thinkLabels, onScroll));
  return state;
}
