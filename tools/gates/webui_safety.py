# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""WebUI safety gate: forbid DOM XSS sinks and hardcoded unlocalized English UI literals in app/web/js/.

Usage: webui_safety.py [FILE...]  (no arguments: all tracked JS files under app/web/js/)

Rules:
1. XSS sinks: reject innerHTML, outerHTML, insertAdjacentHTML, document.write(, eval(, new Function(,
   DOMParser, and .srcdoc in executable code (comments, strings, and regex literals ignored).
2. Unlocalized UI prose: reject raw string or template literals assigned directly to .textContent,
   .placeholder, .title, setAttribute("aria-label", ...), or passed to new Error(...) when the static
   text looks like human-readable English prose (use t(...) from ./i18n.js instead).
"""

import re
import sys

from common import fail_if_empty, gate_files, repo_root, report

WEBUI_JS_PREFIX = "app/web/js/"

REGEX_BEFORE_CHARS = frozenset("([{,;:=!&|?+-*%^~<>\n")
REGEX_BEFORE_KEYWORDS = frozenset(
    {"return", "case", "throw", "typeof", "void", "delete", "in", "of", "new", "yield", "await", "else", "do"}
)

XSS_SINK_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\binnerHTML\b"), "innerHTML"),
    (re.compile(r"\bouterHTML\b"), "outerHTML"),
    (re.compile(r"\binsertAdjacentHTML\b"), "insertAdjacentHTML"),
    (re.compile(r"\bdocument\s*\.\s*write\s*\("), "document.write("),
    (re.compile(r"(?:(?<!\.)\b|\b(?:window|globalThis|self)\s*\.\s*)eval\s*\("), "eval("),
    (re.compile(r"\bnew\s+Function\s*\("), "new Function("),
    (re.compile(r"\bDOMParser\b"), "DOMParser"),
    (re.compile(r"\.\s*srcdoc\b"), ".srcdoc"),
)

UI_LITERAL_SINK_RE = re.compile(
    r"(?:"
    r"(?P<prop>\.\s*(?:textContent|placeholder|title))\s*=\s*"
    r"|(?P<aria>\bsetAttribute\s*\(\s*[\"']aria-label[\"']\s*,\s*)"
    r"|(?P<err>\bnew\s+Error\s*\(\s*)"
    r")(?P<quote>[\"'\`])"
)

SINGLE_SENTENCE_RE = re.compile(r"[A-Z][a-z]{2,}(?:\.\.\.|[.!?])")
ALPHA_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
JS_ESCAPE_RE = re.compile(r"\\u\{[0-9a-fA-F]+\}|\\u[0-9a-fA-F]{4}|\\x[0-9a-fA-F]{2}|\\.")
MIME_LIKE_RE = re.compile(r"^[a-z0-9.+-]+/[a-z0-9.+-]+(?:\s*;.*)?$", re.IGNORECASE)


def _blank_preserving_newlines(text: str) -> str:
    return "".join("\n" if ch == "\n" else " " for ch in text)


def _prev_token_allows_regex(code_only: list[str]) -> bool:
    joined = "".join(code_only)
    idx = len(joined) - 1
    while idx >= 0 and joined[idx] in " \t\r":
        idx -= 1
    if idx < 0:
        return True
    ch = joined[idx]
    if ch in REGEX_BEFORE_CHARS:
        return True
    if ch.isalnum() or ch in ("_", "$"):
        start = idx
        while start > 0 and (joined[start - 1].isalnum() or joined[start - 1] in ("_", "$")):
            start -= 1
        return joined[start : idx + 1] in REGEX_BEFORE_KEYWORDS
    return False


def _scan_quoted(src: str, start: int, quote: str) -> int:
    i, n = start + 1, len(src)
    while i < n:
        ch = src[i]
        if ch == "\\":
            i += 2
            continue
        if ch == quote:
            return i + 1
        if ch == "\n":
            return i
        i += 1
    return n


def _scan_regex(src: str, start: int) -> int:
    i, n = start + 1, len(src)
    in_class = False
    while i < n:
        ch = src[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "[":
            in_class = True
        elif ch == "]":
            in_class = False
        elif ch == "/" and not in_class:
            i += 1
            while i < n and src[i].isalpha():
                i += 1
            return i
        elif ch == "\n":
            return i
        i += 1
    return n


def _scan_template(src: str, start: int) -> int:
    """Scan a JS template literal starting at `` ` ``, handling nested `${...}` expressions."""
    i, n = start + 1, len(src)
    while i < n:
        ch = src[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "`":
            return i + 1
        if src[i : i + 2] == "${":
            i = _scan_template_expr(src, i + 2)
            continue
        i += 1
    return n


def _scan_template_expr(src: str, start: int) -> int:
    """Scan inside `${ ... }` until its matching `}`, skipping nested strings/comments/templates."""
    i, n, depth = start, len(src), 1
    while i < n and depth > 0:
        ch, two = src[i], src[i : i + 2]
        if two == "//":
            end = src.find("\n", i)
            i = n if end < 0 else end + 1
        elif two == "/*":
            end = src.find("*/", i + 2)
            i = n if end < 0 else end + 2
        elif ch in ('"', "'"):
            i = _scan_quoted(src, i, ch)
        elif ch == "`":
            i = _scan_template(src, i)
        elif ch == "{":
            depth += 1
            i += 1
        elif ch == "}":
            depth -= 1
            i += 1
        else:
            i += 1
    return i


def _scan_js_source(source: str) -> tuple[str, str]:
    """Return (code_only, code_with_strings), both preserving original line numbers."""
    code_only: list[str] = []
    with_strings: list[str] = []
    i, n = 0, len(source)
    while i < n:
        ch, two = source[i], source[i : i + 2]
        if two == "//":
            end = source.find("\n", i)
            stop = n if end < 0 else end
            i = stop
        elif two == "/*":
            end = source.find("*/", i + 2)
            stop = n if end < 0 else end + 2
            blank = "\n" * source.count("\n", i, stop) + " "
            code_only.append(blank)
            with_strings.append(blank)
            i = stop
        elif ch in ('"', "'", "`"):
            stop = _scan_template(source, i) if ch == "`" else _scan_quoted(source, i, ch)
            lit = source[i:stop]
            code_only.append(_blank_preserving_newlines(lit))
            with_strings.append(lit)
            i = stop
        elif ch == "/" and _prev_token_allows_regex(code_only):
            stop = _scan_regex(source, i)
            blank = _blank_preserving_newlines(source[i:stop])
            code_only.append(blank)
            with_strings.append(blank)
            i = stop
        else:
            code_only.append(ch)
            with_strings.append(ch)
            i += 1
    return "".join(code_only), "".join(with_strings)


def _strip_js_interpolations(raw: str) -> str:
    """Remove `${...}` template placeholders from a template literal body."""
    out: list[str] = []
    i, n = 0, len(raw)
    while i < n:
        if raw[i] == "\\" and i + 1 < n:
            out.append(raw[i : i + 2])
            i += 2
            continue
        if raw[i : i + 2] == "${":
            i = _scan_template_expr(raw, i + 2)
            out.append(" ")
            continue
        out.append(raw[i])
        i += 1
    return "".join(out)


def looks_like_english_prose(raw: str, *, is_template: bool = False) -> bool:
    """Return True when static literal text looks like human-readable English UI prose."""
    text = _strip_js_interpolations(raw) if is_template else raw
    text = JS_ESCAPE_RE.sub(" ", text).strip()
    if not text or "://" in text or text.startswith("/") or MIME_LIKE_RE.fullmatch(text):
        return False
    if SINGLE_SENTENCE_RE.fullmatch(text):
        return True
    tokens = text.split()
    if len(tokens) < 2:
        return False
    alpha_words = [
        cleaned for tok in tokens if (cleaned := tok.strip(".,:;!?()[]{}\"'")) and ALPHA_WORD_RE.fullmatch(cleaned)
    ]
    return len(alpha_words) >= 2 and any(len(w) >= 2 for w in alpha_words)


def _check_xss_sinks(rel: str, code_only: str) -> list[str]:
    problems: list[str] = []
    for pattern, sink_name in XSS_SINK_PATTERNS:
        for m in pattern.finditer(code_only):
            line = code_only.count("\n", 0, m.start()) + 1
            problems.append(
                f"{rel}:{line}: forbidden DOM XSS sink `{sink_name}` (use createElement/textContent instead)"
            )
    return problems


def _sink_label(match: re.Match[str]) -> str:
    if match.group("prop"):
        return re.sub(r"\s+", "", match.group("prop"))
    if match.group("aria"):
        return 'setAttribute("aria-label", ...)'
    return "new Error(...)"


def _check_unlocalized_literals(rel: str, with_strings: str) -> list[str]:
    problems: list[str] = []
    for m in UI_LITERAL_SINK_RE.finditer(with_strings):
        q_start = m.end() - 1
        quote = m.group("quote")
        q_end = _scan_template(with_strings, q_start) if quote == "`" else _scan_quoted(with_strings, q_start, quote)
        lit = with_strings[q_start:q_end]
        body = lit[1:-1] if len(lit) >= 2 and lit.endswith(quote) else lit[1:]
        if looks_like_english_prose(body, is_template=(quote == "`")):
            line = with_strings.count("\n", 0, m.start()) + 1
            sink = _sink_label(m)
            problems.append(
                f"{rel}:{line}: hardcoded English UI string {body!r} in `{sink}` (use t(...) from ./i18n.js)"
            )
    return problems


def check_file(rel: str, source: str) -> list[str]:
    """Return all WebUI XSS sink and unlocalized-literal violations for one JS file."""
    if not rel.startswith(WEBUI_JS_PREFIX) or not rel.endswith(".js"):
        return []
    code_only, with_strings = _scan_js_source(source)
    return _check_xss_sinks(rel, code_only) + _check_unlocalized_literals(rel, with_strings)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = repo_root()
    files, explicit = gate_files(args, (".js",))
    files = [f for f in files if f.startswith(WEBUI_JS_PREFIX)]
    if not explicit:
        fail_if_empty(files, "webui-safety")
    problems: list[str] = []
    for rel in files:
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        problems.extend(check_file(rel, text))
    return report(
        "webui-safety",
        problems,
        len(files),
        "Avoid DOM XSS sinks and localize user-facing strings via t(...) from ./i18n.js.",
    )


if __name__ == "__main__":
    sys.exit(main())
