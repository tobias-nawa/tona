// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Safe recursive-descent math parser and evaluator (zero eval/Function, bounded length and depth).
// Mirrors app/internal/canvas/calc.go for identical live preview and server-persisted results.
import { t } from "./i18n.js";

export const MAX_CALC_EXPRESSION = 512;
export const MAX_CALC_DEPTH = 32;
export const MAX_CALC_HISTORY = 50;

const RE_GERMAN_THOUSANDS_DEC = /^\d{1,3}(\.\d{3})+,\d+$/;
const RE_US_THOUSANDS_DEC = /^\d{1,3}(,\d{3})+\.\d+$/;
const RE_DOT_THOUSANDS = /^\d{1,3}(\.\d{3})+$/;
const RE_COMMA_THOUSANDS = /^\d{1,3}(,\d{3})+$/;

export function formatCalcNumber(v) {
  if (!Number.isFinite(v)) {
    throw new Error(t("calc.err_not_finite"));
  }
  if (Object.is(v, -0) || v === 0) {
    return "0";
  }
  const expStr = v.toExponential(11);
  const [mantissa, expPart] = expStr.split("e");
  const exp = Number(expPart);
  const trimmed = mantissa.replace(/\.?0+$/, "");
  if (exp >= -4 && exp < 12) {
    const rounded = Number(`${trimmed}e${exp}`);
    const plain = String(rounded);
    if (!plain.includes("e") && !plain.includes("E")) {
      return plain;
    }
    const dec = Math.max(0, 11 - exp);
    return rounded.toFixed(dec).replace(/\.?0+$/, "");
  }
  const sign = exp >= 0 ? "+" : "-";
  const absExp = String(Math.abs(exp)).padStart(2, "0");
  return `${trimmed}e${sign}${absExp}`;
}

export function parsePrevAnswer(content) {
  if (!content) {
    return null;
  }
  let raw = (content.result || "").trim();
  if (!raw && Array.isArray(content.history) && content.history.length > 0) {
    raw = (content.history[content.history.length - 1].result || "").trim();
  }
  if (!raw) {
    return null;
  }
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

function normalizeCalcChars(raw) {
  return raw
    .replace(/[×·]/g, "*")
    .replace(/÷/g, "/")
    .replace(/[−–]/g, "-")
    .replace(/[\u00a0\u202f]/g, " ");
}

const isDigit = (ch) => ch >= "0" && ch <= "9";
const isIdentStart = (ch) => (ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z") || ch === "_";
const isIdentChar = (ch) => isIdentStart(ch) || isDigit(ch);

function checkNumber(pattern, m) {
  if (!pattern.test(m)) {
    throw new Error(t("calc.err_invalid_number", { value: m }));
  }
}

function normalizeNumberMantissa(m) {
  const dots = (m.match(/\./g) || []).length;
  const commas = (m.match(/,/g) || []).length;
  if (dots > 0 && commas > 0) {
    if (m.lastIndexOf(".") < m.lastIndexOf(",")) {
      checkNumber(RE_GERMAN_THOUSANDS_DEC, m);
      return m.replace(/\./g, "").replace(",", ".");
    }
    checkNumber(RE_US_THOUSANDS_DEC, m);
    return m.replace(/,/g, "");
  }
  if (dots > 1) {
    checkNumber(RE_DOT_THOUSANDS, m);
    return m.replace(/\./g, "");
  }
  if (commas === 1) {
    return m.replace(",", ".");
  }
  if (commas > 1) {
    checkNumber(RE_COMMA_THOUSANDS, m);
    return m.replace(/,/g, "");
  }
  if (m === ".") {
    throw new Error(t("calc.err_invalid_number", { value: "." }));
  }
  return m;
}

const positiveLog = (name, fn) => (x) => {
  if (x <= 0) {
    throw new Error(t("calc.err_positive_required", { name }));
  }
  return fn(x);
};

const UNARY_FUNCS = Object.assign(Object.create(null), {
  sqrt: (x) => {
    if (x < 0) {
      throw new Error(t("calc.err_sqrt_negative"));
    }
    return Math.sqrt(x);
  },
  abs: Math.abs,
  floor: Math.floor,
  ceil: Math.ceil,
  log: positiveLog("log", Math.log10),
  ln: positiveLog("ln", Math.log),
  sin: Math.sin,
  cos: Math.cos,
  tan: Math.tan,
});

function roundHalfAway(x) {
  const res = x < 0 ? -Math.round(-x) : Math.round(x);
  return res === 0 ? 0 : res;
}

function evalRound(args) {
  if (args.length === 1) {
    return roundHalfAway(args[0]);
  }
  if (args.length !== 2 || !Number.isInteger(args[1]) || args[1] < -12 || args[1] > 12) {
    throw new Error(t("calc.err_round_args"));
  }
  const scale = 10 ** args[1];
  return roundHalfAway(args[0] * scale) / scale;
}

function evalPow(args) {
  if (args.length !== 2) {
    throw new Error(t("calc.err_pow_args"));
  }
  const res = args[0] ** args[1];
  if (!Number.isFinite(res)) {
    throw new Error(t("calc.err_not_finite"));
  }
  return res;
}

function evalCalcFunc(name, args) {
  if (Object.hasOwn(UNARY_FUNCS, name)) {
    if (args.length !== 1) {
      throw new Error(t("calc.err_one_arg", { name }));
    }
    return UNARY_FUNCS[name](args[0]);
  }
  if (name === "round") {
    return evalRound(args);
  }
  if (name === "pow") {
    return evalPow(args);
  }
  if (name === "min" || name === "max") {
    if (args.length === 0) {
      throw new Error(t("calc.err_min_one_arg", { name }));
    }
    return name === "min" ? Math.min(...args) : Math.max(...args);
  }
  throw new Error(t("calc.err_unknown_func", { name }));
}

class CalcParser {
  constructor(src, prev) {
    this.src = src;
    this.pos = 0;
    this.depth = 0;
    this.prev = prev;
    this.commaIsArgSep = false;
  }

  enter() {
    this.depth += 1;
    if (this.depth > MAX_CALC_DEPTH) {
      throw new Error(t("calc.err_max_depth", { max: MAX_CALC_DEPTH }));
    }
  }

  leave() { this.depth -= 1; }

  skipSpace() {
    while (this.pos < this.src.length && (this.src[this.pos] === " " || this.src[this.pos] === "\t")) {
      this.pos += 1;
    }
  }

  peek() {
    this.skipSpace();
    return this.pos < this.src.length ? this.src[this.pos] : "";
  }

  parseAddSub() {
    let left = this.parseMulDiv().val;
    while (true) {
      const op = this.peek();
      if (op !== "+" && op !== "-") {
        return left;
      }
      this.pos += 1;
      const rhs = this.parseMulDiv();
      const term = rhs.isPct ? left * rhs.val : rhs.val;
      const scale = Math.max(Math.abs(left), Math.abs(term));
      left = op === "+" ? left + term : left - term;
      if (scale > 0 && Math.abs(left) <= scale * 1e-14) {
        left = 0;
      }
    }
  }

  parseMulDiv() {
    let { val, isPct } = this.parseUnary();
    while (true) {
      const op = this.peek();
      if (op === "*" || op === "/") {
        this.pos += 1;
        const rhs = this.parseUnary().val;
        if (op === "/") {
          if (rhs === 0) {
            throw new Error(t("calc.err_div_zero"));
          }
          val /= rhs;
        } else {
          val *= rhs;
        }
        isPct = false;
        continue;
      }
      if (isPct && this.consumeWord("of")) {
        val *= this.parseUnary().val;
        isPct = false;
        continue;
      }
      return { val, isPct };
    }
  }

  consumeWord(word) {
    this.skipSpace();
    const end = this.pos + word.length;
    if (end > this.src.length || this.src.slice(this.pos, end).toLowerCase() !== word) {
      return false;
    }
    if (end < this.src.length && isIdentChar(this.src[end])) {
      return false;
    }
    this.pos = end;
    return true;
  }

  parseUnary() {
    const op = this.peek();
    if (op === "+" || op === "-") {
      this.enter();
      try {
        this.pos += 1;
        const inner = this.parseUnary();
        return { val: op === "-" ? -inner.val : inner.val, isPct: inner.isPct };
      } finally {
        this.leave();
      }
    }
    return this.parsePower();
  }

  parsePower() {
    const base = this.parsePostfix();
    if (this.peek() !== "^") {
      return base;
    }
    this.enter();
    try {
      this.pos += 1;
      const exp = this.parseUnary().val;
      const res = base.val ** exp;
      if (!Number.isFinite(res)) {
        throw new Error(t("calc.err_not_finite"));
      }
      return { val: res, isPct: false };
    } finally {
      this.leave();
    }
  }

  parsePostfix() {
    let val = this.parsePrimary();
    let isPct = false;
    while (this.peek() === "%") {
      this.pos += 1;
      val /= 100;
      isPct = true;
    }
    return { val, isPct };
  }

  parsePrimary() {
    const ch = this.peek();
    if (!ch) {
      throw new Error(t("calc.err_incomplete"));
    }
    if (ch === "(") {
      return this.parseGroup();
    }
    if (isDigit(ch) || ch === ".") {
      return this.parseNumber();
    }
    if (isIdentStart(ch)) {
      return this.parseIdent();
    }
    throw new Error(t("calc.err_unexpected_char", { char: ch }));
  }

  parseGroup() {
    this.enter();
    this.pos += 1;
    const saved = this.commaIsArgSep;
    this.commaIsArgSep = false;
    try {
      const val = this.parseAddSub();
      if (this.peek() !== ")") {
        throw new Error(t("calc.err_missing_paren"));
      }
      this.pos += 1;
      return val;
    } finally {
      this.commaIsArgSep = saved;
      this.leave();
    }
  }

  parseIdent() {
    const start = this.pos;
    while (this.pos < this.src.length && isIdentChar(this.src[this.pos])) {
      this.pos += 1;
    }
    const name = this.src.slice(start, this.pos).toLowerCase();
    if (this.peek() === "(") return this.parseFuncCall(name);
    if (name === "pi") return Math.PI;
    if (name === "e") return Math.E;
    if (name === "ans") {
      if (this.prev === null || !Number.isFinite(this.prev)) {
        throw new Error(t("calc.err_no_ans"));
      }
      return this.prev;
    }
    throw new Error(t("calc.err_unknown_ident", { name }));
  }

  parseFuncCall(name) {
    this.enter();
    this.pos += 1;
    const saved = this.commaIsArgSep;
    this.commaIsArgSep = this.funcUsesCommaSep(name);
    try {
      const args = this.parseArgList();
      return evalCalcFunc(name, args);
    } finally {
      this.commaIsArgSep = saved;
      this.leave();
    }
  }

  funcUsesCommaSep(name) {
    const hints = this.scanArgHints();
    if (hints.hasSemi) {
      return false;
    }
    if (name === "min" || name === "max" || name === "pow") {
      return true;
    }
    if (name === "round") {
      return hints.hasCommaSpace || hints.hasDot;
    }
    return false;
  }

  scanArgHints() {
    let depth = 0;
    let hasSemi = false;
    let hasCommaSpace = false;
    let hasDot = false;
    for (let i = this.pos; i < this.src.length; i += 1) {
      const ch = this.src[i];
      if (ch === "(") {
        depth += 1;
      } else if (ch === ")") {
        if (depth === 0) {
          break;
        }
        depth -= 1;
      } else if (depth === 0 && ch === ";") {
        hasSemi = true;
      } else if (depth === 0 && ch === ".") {
        hasDot = true;
      } else if (depth === 0 && ch === "," && (this.src[i + 1] === " " || this.src[i + 1] === "\t")) {
        hasCommaSpace = true;
      }
    }
    return { hasSemi, hasCommaSpace, hasDot };
  }

  parseArgList() {
    if (this.peek() === ")") {
      this.pos += 1;
      return [];
    }
    const args = [];
    while (true) {
      args.push(this.parseAddSub());
      const ch = this.peek();
      if (ch === ";" || (this.commaIsArgSep && ch === ",")) {
        this.pos += 1;
        continue;
      }
      if (ch === ")") {
        this.pos += 1;
        return args;
      }
      throw new Error(t("calc.err_missing_paren"));
    }
  }

  parseNumber() {
    const start = this.pos;
    while (this.pos < this.src.length) {
      const ch = this.src[this.pos];
      if (isDigit(ch) || ch === ".") {
        this.pos += 1;
        continue;
      }
      if (ch === "," && !this.commaIsArgSep && this.pos + 1 < this.src.length && isDigit(this.src[this.pos + 1])) {
        this.pos += 1;
        continue;
      }
      break;
    }
    const mantissa = this.src.slice(start, this.pos);
    const expPart = this.consumeExponent();
    const norm = normalizeNumberMantissa(mantissa);
    const val = Number(norm + expPart);
    if (!Number.isFinite(val)) {
      throw new Error(t("calc.err_invalid_number", { value: mantissa + expPart }));
    }
    return val;
  }

  consumeExponent() {
    if (this.pos >= this.src.length || (this.src[this.pos] !== "e" && this.src[this.pos] !== "E")) {
      return "";
    }
    let i = this.pos + 1;
    if (i < this.src.length && (this.src[i] === "+" || this.src[i] === "-")) {
      i += 1;
    }
    const digitStart = i;
    while (i < this.src.length && isDigit(this.src[i])) {
      i += 1;
    }
    if (i === digitStart) {
      return "";
    }
    const exp = this.src.slice(this.pos, i);
    this.pos = i;
    return exp;
  }
}

export function evalCalc(raw, prev = null) {
  const expr = normalizeCalcChars((raw || "").trim());
  if (!expr) {
    return { ok: false, error: t("calc.err_empty") };
  }
  if ([...expr].length > MAX_CALC_EXPRESSION) {
    return { ok: false, error: t("calc.err_too_long", { max: MAX_CALC_EXPRESSION }) };
  }
  try {
    const parser = new CalcParser(expr, prev);
    const val = parser.parseAddSub();
    parser.skipSpace();
    if (parser.pos < parser.src.length) {
      throw new Error(t("calc.err_unexpected_char", { char: parser.src[parser.pos] }));
    }
    const formatted = formatCalcNumber(val);
    return { ok: true, value: val, formatted };
  } catch (err) {
    return { ok: false, error: err.message || t("calc.err_invalid") };
  }
}
