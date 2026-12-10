// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure-DOM Calculator canvas widget renderer (strict CSP: zero innerHTML, zero inline styles, zero eval).
import { MAX_CALC_EXPRESSION, MAX_CALC_HISTORY, evalCalc, parsePrevAnswer } from "./calc-eval.js";
import { t } from "./i18n.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function node(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) {
    el.className = cls;
  }
  if (text !== undefined) {
    el.textContent = text;
  }
  return el;
}

function enterIcon() {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "ic ic-sm");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const poly = document.createElementNS(SVG_NS, "polyline");
  poly.setAttribute("points", "9 10 4 15 9 20");
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", "M20 4v7a4 4 0 0 1-4 4H4");
  svg.append(poly, path);
  return svg;
}

async function copyText(text) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fallback below when clipboard permission is unavailable on plain HTTP.
    }
  }
  const area = document.createElement("textarea");
  area.value = text;
  area.className = "sr";
  area.setAttribute("readonly", "");
  document.body.append(area);
  area.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  }
  area.remove();
  return ok;
}

function shouldAppendResult(current) {
  const trimmed = current.trimEnd();
  return trimmed !== "" && /(?:[+\-*/^(,;]|(?:\bof))$/i.test(trimmed);
}

function buildHistorySection(history, onLoadExpr, onInsertResult, onClear) {
  const wrap = node("div", "calc-history-wrap");
  const head = node("div", "calc-history-head");
  head.append(node("span", "calc-history-label", t("canvas.history")));
  const clearBtn = node("button", "textlink calc-clear", t("calc.clear_history"));
  clearBtn.type = "button";
  clearBtn.addEventListener("click", onClear);
  head.append(clearBtn);

  const list = node("ul", "calc-history");
  list.setAttribute("aria-label", t("calc.history_aria"));
  for (let i = history.length - 1; i >= 0; i -= 1) {
    const entry = history[i];
    const li = node("li", "calc-row");
    const exprBtn = node("button", "calc-row-expr");
    exprBtn.type = "button";
    exprBtn.title = t("calc.reuse_formula");
    exprBtn.append(node("span", "calc-expr-text", entry.expression));
    if (entry.note) {
      exprBtn.append(node("span", "calc-note", entry.note));
    }
    exprBtn.addEventListener("click", () => onLoadExpr(entry.expression));

    const resBtn = node("button", "calc-row-res", entry.result);
    resBtn.type = "button";
    resBtn.title = t("calc.insert_result");
    resBtn.addEventListener("click", () => onInsertResult(entry.result));

    li.append(exprBtn, resBtn);
    list.append(li);
  }
  wrap.append(head, list);
  return wrap;
}

function createFormDom(initialExpr) {
  const form = node("form", "calc-form");
  form.noValidate = true;

  const inputRow = node("div", "calc-input-row");
  const input = node("input", "calc-input");
  input.type = "text";
  input.autocomplete = "off";
  input.spellcheck = false;
  input.maxLength = MAX_CALC_EXPRESSION;
  input.placeholder = t("calc.placeholder");
  input.setAttribute("aria-label", t("calc.formula_aria"));
  input.value = initialExpr || "";

  const submit = node("button", "calc-enter");
  submit.type = "submit";
  submit.title = t("calc.save_history_title");
  submit.setAttribute("aria-label", t("calc.evaluate_aria"));
  submit.append(enterIcon());
  inputRow.append(input, submit);

  const preview = node("div", "calc-preview");
  preview.setAttribute("aria-live", "polite");
  const resWrap = node("div", "calc-result-wrap");
  const eq = node("span", "calc-eq", "=");
  eq.setAttribute("aria-hidden", "true");
  const resultEl = node("output", "calc-result");
  resultEl.setAttribute("aria-label", t("calc.result_aria"));
  resWrap.append(eq, resultEl);

  const acts = node("div", "calc-preview-acts");
  const hintEl = node("span", "calc-hint");
  hintEl.hidden = true;
  const copyBtn = node("button", "calc-copy", t("common.copy"));
  copyBtn.type = "button";
  copyBtn.setAttribute("aria-label", t("calc.copy_result_aria"));
  acts.append(hintEl, copyBtn);

  preview.append(resWrap, acts);
  form.append(inputRow, preview);
  return { form, input, resultEl, hintEl, copyBtn };
}

function wirePreview(dom, prevAns) {
  const state = { validResult: "", copyTimer: null };
  const update = (showError) => {
    const raw = dom.input.value.trim();
    dom.hintEl.classList.remove("calc-hint-err");
    if (!raw) {
      state.validResult = "";
      dom.resultEl.textContent = "—";
      dom.resultEl.classList.add("is-empty");
      dom.hintEl.hidden = true;
      dom.copyBtn.disabled = true;
      return null;
    }
    const evaluated = evalCalc(raw, prevAns);
    if (evaluated.ok) {
      state.validResult = evaluated.formatted;
      dom.resultEl.textContent = evaluated.formatted;
      dom.resultEl.classList.remove("is-empty");
      dom.hintEl.hidden = true;
      dom.copyBtn.disabled = false;
      return evaluated;
    }
    state.validResult = "";
    dom.resultEl.textContent = "—";
    dom.resultEl.classList.add("is-empty");
    dom.hintEl.textContent = evaluated.error;
    dom.hintEl.hidden = false;
    if (showError) {
      dom.hintEl.classList.add("calc-hint-err");
    }
    dom.copyBtn.disabled = true;
    return null;
  };
  dom.input.addEventListener("input", () => update(false));
  dom.copyBtn.addEventListener("click", async () => {
    if (!state.validResult) {
      return;
    }
    await copyText(state.validResult);
    dom.copyBtn.textContent = t("common.copied");
    clearTimeout(state.copyTimer);
    state.copyTimer = setTimeout(() => {
      dom.copyBtn.textContent = t("common.copy");
    }, 1400);
  });
  return { state, update };
}

export function renderCalcWidget(widget, handlers = {}) {
  const content = widget.content || {};
  const history = Array.isArray(content.history) ? content.history : [];
  const wrap = node("div", "calc-widget");
  wrap.dataset.widgetId = widget.id;

  const dom = createFormDom(content.expression || "");
  const preview = wirePreview(dom, parsePrevAnswer(content));

  dom.form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const raw = dom.input.value.trim();
    if (!raw) {
      dom.input.focus();
      return;
    }
    const evaluated = preview.update(true);
    if (!evaluated) {
      dom.input.focus();
      return;
    }
    const nextHistory = [...history, { expression: raw, result: evaluated.formatted }].slice(-MAX_CALC_HISTORY);
    await handlers.onSave?.(widget, { expression: raw, result: evaluated.formatted, history: nextHistory }, { focusInput: true });
  });

  wrap.append(dom.form);
  if (history.length > 0) {
    const load = (text) => {
      dom.input.value = text;
      preview.update(false);
      dom.input.focus();
      dom.input.setSelectionRange(dom.input.value.length, dom.input.value.length);
    };
    const insert = (res) => load(shouldAppendResult(dom.input.value) ? `${dom.input.value.trimEnd()} ${res}` : res);
    const clear = () => handlers.onSave?.(widget, { expression: "", result: "", history: [] }, { focusInput: true });
    wrap.append(buildHistorySection(history, load, insert, clear));
  }

  if (content.expression && content.result && dom.input.value.trim() === content.expression) {
    preview.state.validResult = content.result;
    dom.resultEl.textContent = content.result;
    dom.resultEl.classList.remove("is-empty");
    dom.copyBtn.disabled = false;
  } else {
    preview.update(false);
  }
  return wrap;
}
