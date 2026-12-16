// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Time marks in chat answers ("12:31") become buttons that jump to audio and transcript lines on the canvas.
import { parseTime } from "./canvas-codec.js";
import { appendAll } from "./dom-append.js";

const MARK = /\b\d{1,2}:\d{2}(?::\d{2})?\b/g;

export function answerNodes(text, jump) {
  const nodes = [];
  let last = 0;
  for (const m of text.matchAll(MARK)) {
    const seconds = parseTime(m[0]);
    nodes.push(text.slice(last, m.index));
    const b = document.createElement("button");
    b.type = "button";
    b.className = "t";
    b.textContent = m[0];
    b.addEventListener("click", () => jump(seconds));
    nodes.push(b);
    last = m.index + m[0].length;
  }
  nodes.push(text.slice(last));
  return nodes.filter((n) => n !== "");
}

// linkTimeMarks upgrades timestamp tokens inside rendered Markdown text nodes, skipping code and interactive elements.
export function linkTimeMarks(root, jump) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const targets = [];
  let node;
  while ((node = walker.nextNode())) {
    if (!node.nodeValue || !MARK.test(node.nodeValue)) {
      MARK.lastIndex = 0;
      continue;
    }
    MARK.lastIndex = 0;
    if (node.parentElement?.closest("code, pre, a, button")) {
      continue;
    }
    targets.push(node);
  }
  for (const textNode of targets) {
    const frag = document.createDocumentFragment();
    appendAll(frag, answerNodes(textNode.nodeValue, jump));
    textNode.replaceWith(frag);
  }
}
