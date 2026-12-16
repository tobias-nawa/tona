# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""WebUI safety gate: forbid DOM XSS sinks, unlocalized English UI literals, and silent clipboard calls in app/web/js/.

Usage: webui_safety.py [FILE...]  (no arguments: all tracked JS files under app/web/js/)

Rules:
1. XSS sinks: reject innerHTML, outerHTML, insertAdjacentHTML, document.write(, document.writeln(, eval(,
   Function(, new Function(, DOMParser, and .srcdoc in executable code (including template `${...}` expressions;
   comments, strings, and regex literals ignored).
2. Unlocalized UI prose: reject raw string or template literals assigned directly to .textContent,
   .placeholder, .title, setAttribute("aria-label", ...), or passed to new Error(...) when the static
   text looks like human-readable English prose (use t(...) from ./i18n.js instead).
3. Explicit clipboard availability checks: reject silent optional-chaining clipboard calls such as
   `navigator.clipboard?.writeText(...)` because optional chaining resolves to `undefined` on plain HTTP LAN
   contexts instead of throwing or falling back.
4. Spread arguments to append/prepend/push/unshift: `node.append(...nodes)` puts every item on the call stack and
   throws RangeError for a long list (a 2 MiB note or source). Add the items one at a time (appendAll/pushAll from
   ./dom-append.js).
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
    (re.compile(r"\bdocument\s*\.\s*writeln\s*\("), "document.writeln("),
    (re.compile(r"(?:(?<!\.)\b|\b(?:window|globalThis|self)\s*\.\s*)eval\s*\("), "eval("),
    (re.compile(r"(?P<new>\bnew\s+)?(?:(?<!\.)\b|\b(?:window|globalThis|self)\s*\.\s*)Function\s*\("), "Function("),
    (re.compile(r"\bDOMParser\b"), "DOMParser"),
    (re.compile(r"\.\s*srcdoc\b"), ".srcdoc"),
)
SILENT_CLIPBOARD_CALL_RE = re.compile(
    r"\bnavigator\s*(?:\?\.|\.)\s*clipboard\s*(?:\?\.|\.)\s*writeText\s*(?:\?\.\s*)?\("
)

UI_LITERAL_SINK_RE = re.compile(
    r"(?P<prop>\.\s*(?:textContent|placeholder|title))\s*=(?!=)"
    r"|(?P<aria>\bsetAttribute\s*\()"
    r"|(?P<err>\bnew\s+Error\s*\()"
)
ARIA_LABEL_ARG_RE = re.compile(r'["\']aria-label["\']\s*,\s*(?P<quote>["\'`])')

SINGLE_SENTENCE_RE = re.compile(r"[A-Z][a-z]{2,}(?:\.\.\.|[.!?])")
ALPHA_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
JS_ESCAPE_RE = re.compile(r"\\u\{[0-9a-fA-F]+\}|\\u[0-9a-fA-F]{4}|\\x[0-9a-fA-F]{2}|\\.")
MIME_LIKE_RE = re.compile(r"^[a-z0-9.+-]+/[a-z0-9.+-]+(?:\s*;.*)?$", re.IGNORECASE)


def _blank_preserving_newlines(text: str) -> str:
    return "".join("\n" if ch == "\n" else " " for ch in text)


def _trailing_ident(chunks: list[str], min_idx: int, pos: int, j: int) -> str:
    chars: list[str] = []
    while pos >= min_idx:
        chunk = chunks[pos]
        while j >= 0 and (chunk[j].isalnum() or chunk[j] in ("_", "$")):
            chars.append(chunk[j])
            j -= 1
        if j >= 0:
            break
        pos -= 1
        j = len(chunks[pos]) - 1 if pos >= min_idx else -1
    chars.reverse()
    return "".join(chars)


def _prev_token_allows_regex(code_only: list[str], min_idx: int = 0) -> bool:
    pos = len(code_only) - 1
    while pos >= min_idx:
        chunk = code_only[pos]
        j = len(chunk) - 1
        while j >= 0 and chunk[j] in " \t\r":
            j -= 1
        if j >= 0:
            ch = chunk[j]
            if ch in REGEX_BEFORE_CHARS:
                return True
            if ch.isalnum() or ch in ("_", "$"):
                return _trailing_ident(code_only, min_idx, pos, j) in REGEX_BEFORE_KEYWORDS
            return False
        pos -= 1
    return True


def _scan_comment(src: str, start: int) -> int:
    if src[start : start + 2] == "//":
        end = src.find("\n", start)
        return len(src) if end < 0 else end
    end = src.find("*/", start + 2)
    return len(src) if end < 0 else end + 2


def _skip_ws_and_comments(src: str, pos: int) -> int:
    n = len(src)
    while pos < n:
        if src[pos] in " \t\r\n":
            pos += 1
        elif src[pos : pos + 2] in ("//", "/*"):
            pos = _scan_comment(src, pos)
        else:
            break
    return pos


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


def _scan_template_into(src: str, start: int, code_only: list[str], with_strings: list[str]) -> int:
    """Scan a JS template literal starting at `` ` ``, emitting `${...}` bodies into code_only."""
    code_only.append(" ")
    with_strings.append("`")
    i, n = start + 1, len(src)
    while i < n:
        ch = src[i]
        if ch == "\\":
            end = min(i + 2, n)
            seg = src[i:end]
            code_only.append(_blank_preserving_newlines(seg))
            with_strings.append(seg)
            i = end
            continue
        if ch == "`":
            code_only.append(" ")
            with_strings.append("`")
            return i + 1
        if src[i : i + 2] == "${":
            code_only.append("  ")
            with_strings.append("${")
            i = _scan_js_segment(src, i + 2, True, code_only, with_strings)
            continue
        code_only.append("\n" if ch == "\n" else " ")
        with_strings.append(ch)
        i += 1
    return n


def _scan_js_segment(src: str, start: int, stop_on_rbrace: bool, code_only: list[str], with_strings: list[str]) -> int:
    """Scan JS code (or a `${...}` expression when stop_on_rbrace=True) preserving 1:1 offsets."""
    i, n = start, len(src)
    depth = 1 if stop_on_rbrace else 0
    expr_start = len(code_only)
    while i < n:
        ch, two = src[i], src[i : i + 2]
        if two in ("//", "/*"):
            stop = _scan_comment(src, i)
            blank = _blank_preserving_newlines(src[i:stop])
            code_only.append(blank)
            with_strings.append(blank)
            i = stop
        elif ch in ('"', "'"):
            stop = _scan_quoted(src, i, ch)
            lit = src[i:stop]
            code_only.append(_blank_preserving_newlines(lit))
            with_strings.append(lit)
            i = stop
        elif ch == "`":
            i = _scan_template_into(src, i, code_only, with_strings)
        elif ch == "/" and _prev_token_allows_regex(code_only, expr_start):
            stop = _scan_regex(src, i)
            blank = _blank_preserving_newlines(src[i:stop])
            code_only.append(blank)
            with_strings.append(blank)
            i = stop
        elif stop_on_rbrace and ch == "{":
            depth += 1
            code_only.append(ch)
            with_strings.append(ch)
            i += 1
        elif stop_on_rbrace and ch == "}":
            depth -= 1
            if depth == 0:
                code_only.append(" ")
                with_strings.append("}")
                return i + 1
            code_only.append(ch)
            with_strings.append(ch)
            i += 1
        else:
            code_only.append(ch)
            with_strings.append(ch)
            i += 1
    return i


def _scan_template(src: str, start: int) -> int:
    """Scan a JS template literal starting at `` ` ``, handling nested `${...}` expressions."""
    return _scan_template_into(src, start, [], [])


def _scan_template_expr(src: str, start: int) -> int:
    """Scan inside `${ ... }` until its matching `}`, skipping nested strings/comments/regexes/templates."""
    return _scan_js_segment(src, start, True, [], [])


def _scan_js_source(source: str) -> tuple[str, str]:
    """Return (code_only, code_with_strings), both preserving exact offsets and line numbers."""
    code_only: list[str] = []
    with_strings: list[str] = []
    _scan_js_segment(source, 0, False, code_only, with_strings)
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
            label = "new Function(" if (sink_name == "Function(" and m.group("new")) else sink_name
            problems.append(f"{rel}:{line}: forbidden DOM XSS sink `{label}` (use createElement/textContent instead)")
    return problems


def _sink_label(match: re.Match[str]) -> str:
    if match.group("prop"):
        return re.sub(r"\s+", "", match.group("prop"))
    if match.group("aria"):
        return 'setAttribute("aria-label", ...)'
    return "new Error(...)"


def _extract_literal_start(match: re.Match[str], source: str) -> tuple[int, str] | None:
    pos = _skip_ws_and_comments(source, match.end())
    if match.group("aria"):
        sub = ARIA_LABEL_ARG_RE.match(source, pos)
        if sub is None:
            return None
        return sub.end() - 1, sub.group("quote")
    if pos < len(source) and source[pos] in ('"', "'", "`"):
        return pos, source[pos]
    return None


def _check_unlocalized_literals(rel: str, code_only: str, source: str) -> list[str]:
    problems: list[str] = []
    for m in UI_LITERAL_SINK_RE.finditer(code_only):
        found = _extract_literal_start(m, source)
        if found is None:
            continue
        q_start, quote = found
        q_end = _scan_template(source, q_start) if quote == "`" else _scan_quoted(source, q_start, quote)
        lit = source[q_start:q_end]
        body = lit[1:-1] if len(lit) >= 2 and lit.endswith(quote) else lit[1:]
        if looks_like_english_prose(body, is_template=(quote == "`")):
            line = code_only.count("\n", 0, m.start()) + 1
            sink = _sink_label(m)
            problems.append(
                f"{rel}:{line}: hardcoded English UI string {body!r} in `{sink}` (use t(...) from ./i18n.js)"
            )
    return problems


def _check_silent_clipboard(rel: str, code_only: str) -> list[str]:
    if "clipboard" not in code_only:
        return []
    problems: list[str] = []
    for m in SILENT_CLIPBOARD_CALL_RE.finditer(code_only):
        if "?." not in m.group(0):
            continue
        line = code_only.count("\n", 0, m.start()) + 1
        call = re.sub(r"\s+", "", m.group(0))
        problems.append(
            f"{rel}:{line}: silent optional-chaining clipboard call `{call}...)` "
            "(check navigator.clipboard?.writeText explicitly and handle unavailable/fallback instead)"
        )
    return problems


SPREAD_CALL_RE = re.compile(r"\.\s*(?P<fn>append|prepend|push|unshift)\s*\(")


def _spread_in_args(code: str, open_paren: int) -> bool:
    """True when the call whose "(" is at open_paren has a `...` argument at its own nesting level."""
    depth = 0
    for pos in range(open_paren, len(code)):
        ch = code[pos]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                return False
        elif depth == 1 and code.startswith("...", pos):
            return True
    return False


def _check_spread_args(rel: str, code_only: str) -> list[str]:
    if "..." not in code_only:
        return []
    problems: list[str] = []
    for m in SPREAD_CALL_RE.finditer(code_only):
        if _spread_in_args(code_only, m.end() - 1):
            line = code_only.count("\n", 0, m.start()) + 1
            problems.append(
                f"{rel}:{line}: spread argument in .{m.group('fn')}(...): a long list throws RangeError "
                "(use appendAll/pushAll from ./dom-append.js)"
            )
    return problems


def check_file(rel: str, source: str) -> list[str]:
    """Return all WebUI XSS sink, unlocalized-literal, clipboard, and spread-argument violations for one JS file."""
    if not rel.startswith(WEBUI_JS_PREFIX) or not rel.endswith(".js"):
        return []
    code_only, _with_strings = _scan_js_source(source)
    return (
        _check_xss_sinks(rel, code_only)
        + _check_unlocalized_literals(rel, code_only, source)
        + _check_silent_clipboard(rel, code_only)
        + _check_spread_args(rel, code_only)
    )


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
        "Avoid DOM XSS sinks, silent navigator.clipboard?.writeText(...) calls, and unlocalized UI strings.",
    )


if __name__ == "__main__":
    sys.exit(main())
