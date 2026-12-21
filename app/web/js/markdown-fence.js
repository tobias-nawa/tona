// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Fenced code blocks of the Markdown renderer: a header with the language and a copy button, then highlighted code.

import { highlightCode } from "./code-highlight.js";
import { t } from "./i18n.js";

export const FENCE = /^ {0,3}(`{3,}|~{3,})/;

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

export function fenced(lines, i) {
  const m = FENCE.exec(lines[i]);
  const mark = m[1];
  const lang = lines[i].slice(m[0].length).trim().split(/\s+/)[0] || "";
  const body = [];
  let j = i + 1;
  while (j < lines.length) {
    const t = lines[j].trim();
    if (t.startsWith(mark[0].repeat(mark.length)) && new RegExp(`^[${mark[0]}]+$`).test(t)) {
      break;
    }
    body.push(lines[j]);
    j++;
  }
  const text = body.join("\n");
  const wrap = el("div", "code-block");
  const head = el("div", "code-head");
  const langEl = el("span", "code-lang", lang || t("markdown.code_fallback"));
  if (!lang) {
    langEl.dataset.i18n = "markdown.code_fallback";
  }
  head.append(langEl);
  const copy = el("button", "code-copy", t("common.copy"));
  copy.dataset.i18n = "common.copy";
  copy.type = "button";
  copy.addEventListener("click", () => {
    if (!navigator.clipboard || !navigator.clipboard.writeText) {
      return;
    }
    navigator.clipboard.writeText(text).then(() => {
      copy.textContent = t("common.copied");
      clearTimeout(copy._timer);
      copy._timer = setTimeout(() => {
        copy.textContent = t("common.copy");
      }, 1400);
    }).catch(() => null);
  });
  head.append(copy);
  const pre = el("pre");
  const code = el("code");
  code.append(highlightCode(text, lang));
  pre.append(code);
  wrap.append(head, pre);
  return { node: wrap, next: j + 1 };
}
