// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Timeline summary divider and automatic context-limit status bar (strict CSP, DOM only).
import { renderMarkdown } from "./markdown.js";

const $ = (id) => document.getElementById(id);
const EMPTY_LINKS = new Map();
const SVG_NS = "http://www.w3.org/2000/svg";
const SUMMARIZING_TEXT = "Summarizing earlier messages\u2026";
const TOO_LONG_TEXT = "This message is too long for the current model. Start a new chat or shorten it.";
const TOO_LONG_LOOKBACK_TEXT = "This message exceeds the active Lookback context window. Start a new chat or shorten the prompt.";

function chevronIcon() {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "compact-chev");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("width", "12");
  svg.setAttribute("height", "12");
  svg.setAttribute("fill", "none");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", "M4 6l4 4 4-4");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "1.6");
  path.setAttribute("stroke-linecap", "round");
  path.setAttribute("stroke-linejoin", "round");
  svg.append(path);
  return svg;
}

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

// compactDivider renders a persisted summary boundary as a calm collapsible hairline divider.
export function compactDivider(m) {
  const li = el("li", "msg compact");
  const details = el("details", "compact-divider");
  const summary = el("summary", "compact-summary");
  const left = el("span", "compact-line");
  left.setAttribute("aria-hidden", "true");
  const right = el("span", "compact-line");
  right.setAttribute("aria-hidden", "true");
  const label = el("span", "compact-label");
  label.append(document.createTextNode("Earlier messages summarized"), chevronIcon());
  summary.append(left, label, right);
  const body = el("div", "compact-body md");
  body.append(renderMarkdown(m.content || "", EMPTY_LINKS, () => {}));
  details.append(summary, body);
  li.append(details);
  return li;
}

export class CompactRecovery {
  constructor({ onNewChat }) {
    this.onNewChat = onNewChat;
    this.bar = $("compact-recovery");
    this.dot = $("recovery-dot");
    this.text = $("recovery-text");
    this.acts = $("recovery-acts");
    $("compact-new").addEventListener("click", () => {
      this.hide();
      this.onNewChat?.();
    });
  }

  showSummarizing() {
    this.bar.setAttribute("role", "status");
    this.dot.hidden = false;
    this.text.textContent = SUMMARIZING_TEXT;
    this.acts.hidden = true;
    this.bar.hidden = false;
  }

  showTooLong(lookbackEnabled = false) {
    this.bar.setAttribute("role", "alert");
    this.dot.hidden = true;
    this.text.textContent = lookbackEnabled ? TOO_LONG_LOOKBACK_TEXT : TOO_LONG_TEXT;
    this.acts.hidden = false;
    this.bar.hidden = false;
  }

  hide() {
    this.dot.hidden = true;
    this.acts.hidden = true;
    this.text.textContent = "";
    this.bar.hidden = true;
  }
}
