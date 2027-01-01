#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Error-handling gate: forbid silent empty catch blocks, silent Python except:pass, and unclosed Go HTTP bodies.

Usage: error_handling.py [FILE...]  (no arguments: all tracked C++, WebUI JS, Python tool/script, and Go app files)

Rules:
1. Empty `catch` blocks in C++ (engine/, installer/) and WebUI JS (app/web/js/): require handling or an explanatory
   comment inside the braces.
2. Silent `except ...: pass` and bare `except:` in Python (tools/, scripts/): forbid bare `except:` and require either
   an explanatory inline comment or `contextlib.suppress(...)` instead of silent `pass`.
3. Unclosed Go HTTP response bodies in app/: any `http.Get`/`http.Post`/`http.PostForm`/`http.Head`/`.Do(` call must
   close `resp.Body.Close()` or return `resp` within the same function.
"""

import ast
import io
import re
import sys
import tokenize

from common import EXCLUDED_PREFIXES, fail_if_empty, gate_files, repo_root, report

CPP_SUFFIXES = (".cpp", ".h", ".hpp", ".hip", ".cu", ".mm")
ALL_SUFFIXES = (*CPP_SUFFIXES, ".js", ".py", ".go")

CATCH_RE = re.compile(r"\bcatch\b")
GO_HTTP_CALL_RE = re.compile(
    r"(?P<var>[A-Za-z_]\w*)\s*,\s*[A-Za-z_]\w*\s*:?=\s*"
    r"(?:http\.(?:Get|Post|PostForm|Head)|[A-Za-z_][\w.\[\]()]*\.Do)\s*\("
)
GO_FUNC_START_RE = re.compile(r"^func\b", re.M)


_NON_NEWLINE_RE = re.compile(r"[^\n]")
_CPP_MASK_RE = re.compile(
    r'R"(?P<raw>[^()\\\s]{0,16})\([\s\S]*?\)(?P=raw)"'
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r"|'(?:\\[\s\S]|[^'\\])*'"
    r"|//[^\n]*|/\*[\s\S]*?\*/"
)
_BACKTICK_MASK_RE = re.compile(
    r"`[^`]*`"
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r"|'(?:\\[\s\S]|[^'\\])*'"
    r"|//[^\n]*|/\*[\s\S]*?\*/"
)


def _mask_non_code(text: str, *, backticks: bool = False) -> str:
    """Replace comments and string literals with spaces while preserving exact character offsets and newlines."""
    pattern = _BACKTICK_MASK_RE if backticks else _CPP_MASK_RE
    return pattern.sub(lambda m: _NON_NEWLINE_RE.sub(" ", m.group(0)), text)


def _skip_paren_group(masked: str, pos: int) -> int:
    depth = 0
    for i in range(pos, len(masked)):
        if masked[i] == "(":
            depth += 1
        elif masked[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(masked)


def _find_matching_brace(masked: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(masked)):
        if masked[i] == "{":
            depth += 1
        elif masked[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def check_empty_catch(rel: str, src: str, *, is_js: bool) -> list[str]:
    """Flag empty `catch (...) {}` blocks that contain neither handling code nor an explanatory comment."""
    if "catch" not in src:
        return []
    masked = _mask_non_code(src, backticks=is_js)
    problems: list[str] = []
    for m in CATCH_RE.finditer(masked):
        pos = m.end()
        while pos < len(masked) and masked[pos].isspace():
            pos += 1
        if pos < len(masked) and masked[pos] == "(":
            pos = _skip_paren_group(masked, pos)
            while pos < len(masked) and masked[pos].isspace():
                pos += 1
        if pos >= len(masked) or masked[pos] != "{":
            continue
        close_idx = _find_matching_brace(masked, pos)
        if close_idx == -1:
            continue
        # Check the raw source so an explicit comment like `catch (...) { /* ignored */ }` is accepted.
        if not src[pos + 1 : close_idx].strip():
            line = src.count("\n", 0, m.start()) + 1
            problems.append(
                f"{rel}:{line}: empty catch block (handle the error or add a comment explaining why it is ignored)"
            )
    return problems


def _comment_lines(src: str) -> set[int]:
    lines: set[int] = set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                lines.add(tok.start[0])
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return lines  # syntax errors are reported by ruff
    return lines


def check_python_except(rel: str, src: str) -> list[str]:
    """Flag bare `except:` and silent `except ...: pass` without an inline comment in Python scripts."""
    try:
        tree = ast.parse(src, filename=rel)
    except SyntaxError:
        return []
    comments = _comment_lines(src)
    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        if node.type is None:
            problems.append(f"{rel}:{node.lineno}: bare `except:` swallows BaseException; catch a specific exception")
            continue
        if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
            end_line = node.body[0].end_lineno or node.lineno
            if not any(ln in comments for ln in range(node.lineno, end_line + 1)):
                problems.append(
                    f"{rel}:{node.lineno}: silent `except ...: pass` "
                    "(handle the error, use contextlib.suppress(...), or add an explanatory comment)"
                )
    return sorted(problems)


def _go_func_spans(masked: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for m in GO_FUNC_START_RE.finditer(masked):
        open_idx = masked.find("{", m.end())
        if open_idx == -1:
            continue
        close_idx = _find_matching_brace(masked, open_idx)
        if close_idx != -1:
            spans.append((open_idx, close_idx + 1))
    return spans


def check_go_http_bodies(rel: str, src: str) -> list[str]:
    """Flag Go HTTP client calls whose response body is neither closed nor returned from the function."""
    if "http." not in src and ".Do(" not in src:
        return []
    masked = _mask_non_code(src, backticks=True)
    problems: list[str] = []
    for start, end in _go_func_spans(masked):
        body = masked[start:end]
        for m in GO_HTTP_CALL_RE.finditer(body):
            var = m.group("var")
            line = src.count("\n", 0, start + m.start()) + 1
            if var == "_":
                problems.append(f"{rel}:{line}: discarded HTTP response leaks response body")
                continue
            close_pat = rf"\b{re.escape(var)}\s*\.\s*Body\s*\.\s*Close\s*\("
            return_pat = rf"\breturn\b[^\n]*\b{re.escape(var)}\b"
            if not re.search(close_pat, body) and not re.search(return_pat, body):
                problems.append(f"{rel}:{line}: HTTP response `{var}` has no `{var}.Body.Close()` in this function")
    return problems


def _is_target(rel: str) -> str | None:
    if rel.startswith(EXCLUDED_PREFIXES):
        return None
    if rel.startswith(("engine/", "installer/")) and rel.endswith(CPP_SUFFIXES):
        return "cpp"
    if rel.startswith("app/web/js/") and rel.endswith(".js"):
        return "js"
    if rel.startswith(("tools/", "scripts/")) and rel.endswith(".py"):
        return "py"
    if rel.startswith("app/") and rel.endswith(".go"):
        return "go"
    return None


def check_file(rel: str, src: str) -> list[str]:
    kind = _is_target(rel)
    if kind == "cpp":
        return check_empty_catch(rel, src, is_js=False)
    if kind == "js":
        return check_empty_catch(rel, src, is_js=True)
    if kind == "py":
        return check_python_except(rel, src)
    if kind == "go":
        return check_go_http_bodies(rel, src)
    return []


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = repo_root()
    files, explicit = gate_files(args, ALL_SUFFIXES)
    targets = [f for f in files if _is_target(f) is not None]
    if not explicit:
        fail_if_empty(targets, "error-handling")
    problems: list[str] = []
    for rel in targets:
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        problems.extend(check_file(rel, text))
    return report(
        "error-handling",
        problems,
        len(targets),
        "Fix silent catch/except blocks and close every Go HTTP response body.",
    )


if __name__ == "__main__":
    sys.exit(main())
