#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Dead and unreachable code gate across C++/HIP/CUDA/Metal, Go, and WebUI JS/CSS.

Usage: dead_code.py [FILE...]  (no arguments: all tracked source files)

Rules:
1. Orphaned C++/HIP/CUDA/Metal headers under engine/ and installer/ whose filename is never referenced.
2. Unreferenced C++/HIP/CUDA/Metal free/static functions whose identifier appears <= 1 time across the repo.
3. Unreferenced Go functions/methods under app/ whose identifier appears <= 1 time across all app/ Go files.
4. Unreferenced WebUI JS/CSS files under app/web/ and dead JS exports under app/web/js/.
5. Intra-procedural unreachable statements immediately after unconditional return/throw/break/continue.
"""

import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from common import EXCLUDED_PREFIXES, fail_if_empty, repo_root, report

_CPP_LEX_RE = re.compile(
    r'R"(?P<raw>[^()\\\s]{0,16})\([\s\S]*?\)(?P=raw)"'
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r"|'(?:\\[\s\S]|[^'\\])*'"
    r"|(?P<cmt>//(?:\\(?:\r?\n)|[^\n])*|/\*[\s\S]*?\*/)"
)
_BACKTICK_LEX_RE = re.compile(
    r"`[^`]*`"
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r"|'(?:\\[\s\S]|[^'\\])*'"
    r"|(?P<cmt>//[^\n]*|/\*[\s\S]*?\*/)"
)
_NON_NEWLINE_RE = re.compile(r"[^\n]")
_TERM_HINT_RE = re.compile(r"\b(?:return|throw|break|continue)\b")

CPP_SUFFIXES = (".cpp", ".h", ".hpp", ".hip", ".cu", ".mm", ".metal")
HEADER_SUFFIXES = (".h", ".hpp", ".inc")
CODE_REF_SUFFIXES = (
    *CPP_SUFFIXES,
    ".inc",
    ".c",
    ".cc",
    ".m",
    ".cmake",
    ".py",
    ".sh",
    ".ps1",
    ".toml",
    ".json",
    ".yml",
    ".yaml",
)
APP_TOKEN_SUFFIXES = (".js", ".html", ".css", ".go", ".py", ".ts")
WEBUI_REF_PREFIXES = ("app/web/", "app/uitest/", "app/internal/", "app/cmd/")

IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
JS_IDENT_RE = re.compile(r"\b[A-Za-z_$][A-Za-z0-9_$]*\b")
HEADER_NAME_RE = re.compile(r"[A-Za-z0-9_.-]+\.(?:h|hpp|inc)\b")
WEBUI_ASSET_RE = re.compile(r"[A-Za-z0-9_.-]+\.(?:js|css)\b")
GO_FUNC_RE = re.compile(r"^func\s+(?:\([^)]*\)\s+)?([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*\(", re.M)
JS_EXPORT_RE = re.compile(
    r"^\s*export\s+(?:async\s+)?(?:function|const|let|var|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)\b",
    re.M,
)

# fmt: off
CPP_SKIP_NAMES = frozenset({
    "main", "if", "for", "while", "switch", "catch", "return", "sizeof", "alignof", "decltype",
    "static_assert", "else", "do", "try", "requires", "co_return", "co_await", "co_yield",
    "noexcept", "override", "final", "namespace", "class", "struct", "union", "enum", "typedef",
    "using", "template", "typename", "friend", "virtual", "explicit", "operator", "new", "delete",
    "alignas", "__attribute__", "__declspec",
})
GO_HOOKS = frozenset({
    "main", "init", "String", "Error", "Close", "Read", "Write", "Flush", "ServeHTTP",
    "MarshalJSON", "UnmarshalJSON", "Len", "Less", "Swap", "Open", "Stat", "Seek",
})
# fmt: on
CPP_SKIP_PREFIXES = ("operator", "test_", "register_", "LLVMFuzzer")
CPP_TYPE_DECL_RE = re.compile(r"^(?:template\s*<[^>]*>\s*)?(?:class|struct|union|enum)\b")
CPP_NS_RE = re.compile(r"\bnamespace\b|\bextern\s+\"C\"")
CPP_CTOR_ATTR_RE = re.compile(r"__attribute__\s*\(\s*\(\s*(?:constructor|destructor)\b")
GO_HOOK_PREFIXES = ("Test", "Benchmark", "Fuzz", "Example")

TERM_RE = re.compile(r"^(?P<indent>[ \t]*)(?:return\b|throw\b|break\b|continue\b)")
CONTROL_PREFIX_RE = re.compile(r"^(?:if|else|for|while|switch|catch|do)\b")
CASE_LABEL_RE = re.compile(r"^(?:case\b|default\s*:|[A-Za-z_]\w*\s*:(?!:))")


def _all_tracked(root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=True,
        cwd=root,
    )
    return sorted(f for f in out.stdout.split("\0") if f and not f.startswith(EXCLUDED_PREFIXES))


def strip_c_like_code(text: str, *, backticks: bool = False, keep_strings: bool = False) -> str:
    """Strip // and /* */ comments (and optionally string literals) while preserving line numbers."""
    pattern = _BACKTICK_LEX_RE if backticks else _CPP_LEX_RE

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if m.group("cmt") is None and keep_strings:
            return tok
        nl = tok.count("\n")
        return "\n" * nl if nl else " "

    return pattern.sub(_repl, text)


def _scan_quoted(text: str, start: int, quote: str) -> int:
    i, n = start + 1, len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == quote:
            return i + 1
        if ch == "\n":
            return i
        i += 1
    return n


def _strip_preprocessor(code: str) -> str:
    """Blank preprocessor directive lines (including backslash continuations) preserving line count."""
    out: list[str] = []
    in_pp = False
    for line in code.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        if in_pp or stripped.lstrip().startswith("#"):
            out.append("\n" if line.endswith("\n") else "")
            in_pp = stripped.endswith("\\")
        else:
            out.append(line)
    return "".join(out)


def _strip_leading_template(header: str) -> str:
    if not header.startswith("template"):
        return header
    idx = header.find("<")
    if idx == -1:
        return header
    depth = 0
    for j in range(idx, len(header)):
        if header[j] == "<":
            depth += 1
        elif header[j] == ">":
            depth -= 1
            if depth == 0:
                return header[j + 1 :].strip()
    return header


def _extract_cpp_func_name(header: str) -> str | None:
    if "(" not in header or ")" not in header or re.search(r"=\s*$", header):
        return None
    if CPP_CTOR_ATTR_RE.search(header):
        return None
    h = _strip_leading_template(header)
    pdepth, adepth = 0, 0
    for j, ch in enumerate(h):
        if ch == "<":
            adepth += 1
        elif ch == ">" and adepth > 0:
            adepth -= 1
        elif ch == "(":
            if pdepth == 0 and adepth == 0:
                return _ident_before_paren(h, j)
            pdepth += 1
        elif ch == ")" and pdepth > 0:
            pdepth -= 1
    return None


def _ident_before_paren(text: str, paren_idx: int) -> str | None:
    k = paren_idx - 1
    while k >= 0 and text[k].isspace():
        k -= 1
    end_id = k + 1
    while k >= 0 and (text[k].isalnum() or text[k] == "_"):
        k -= 1
    ident = text[k + 1 : end_id]
    if not ident or ident in CPP_SKIP_NAMES or ident.startswith(CPP_SKIP_PREFIXES):
        return None
    pre = text[: k + 1].rstrip()
    # Require a return type / specifier before the function name and reject qualified member definitions.
    if not pre or pre.endswith(("::", "~")) or re.search(r"\boperator\s*$", pre):
        return None
    return ident


def find_cpp_free_funcs(src: str) -> list[tuple[int, str]]:
    """Return (line_number, name) for top-level and namespace free function definitions in C++ source."""
    cleaned = _strip_preprocessor(strip_c_like_code(src, backticks=False, keep_strings=False))
    scopes: list[str] = []
    out: list[tuple[int, str]] = []
    stmt_start = 0
    i, n = 0, len(cleaned)
    while i < n:
        ch = cleaned[i]
        if ch in ('"', "'"):
            i = _scan_quoted(cleaned, i, ch)
            continue
        if ch == "{":
            scopes.append(_classify_cpp_block(cleaned, stmt_start, i, scopes, out))
            stmt_start = i + 1
        elif ch == "}":
            if scopes:
                scopes.pop()
            stmt_start = i + 1
        elif ch == ";" and all(s == "ns" for s in scopes):
            stmt_start = i + 1
        i += 1
    return out


def _classify_cpp_block(
    cleaned: str, stmt_start: int, brace_idx: int, scopes: list[str], out: list[tuple[int, str]]
) -> str:
    if not all(s == "ns" for s in scopes):
        return "body"
    header = cleaned[stmt_start:brace_idx].strip()
    if CPP_NS_RE.search(header):
        return "ns"
    if CPP_TYPE_DECL_RE.match(header) and "(" not in header:
        return "type"
    name = _extract_cpp_func_name(header)
    if name:
        pos = cleaned.find(name, stmt_start, brace_idx)
        line = cleaned.count("\n", 0, pos if pos != -1 else stmt_start) + 1
        out.append((line, name))
    return "body"


def _is_cpp_dead_target(rel: str) -> bool:
    if not rel.startswith(("engine/", "installer/")) or not rel.endswith(CPP_SUFFIXES):
        return False
    return "/tests/" not in rel and not rel.endswith("_test.cpp") and "/probe/" not in rel and "/tools/" not in rel


def check_unreachable_statements(rel: str, src: str, lang: str) -> list[str]:
    """Flag executable statements after an unconditional return/throw/break/continue at the same block level."""
    if not _TERM_HINT_RE.search(src):
        return []
    code = strip_c_like_code(src, backticks=(lang in ("go", "js")), keep_strings=False)
    lines = code.splitlines()
    raw_lines = src.splitlines()
    problems: list[str] = []
    for idx in range(len(lines)):
        if not _is_unconditional_terminator(lines, idx, lang):
            continue
        nxt_idx = _next_non_empty(lines, idx + 1)
        if nxt_idx is None:
            continue
        if _same_block_executable(lines[idx], lines[nxt_idx]):
            problems.append(
                f"{rel}:{nxt_idx + 1}: unreachable statement after `{raw_lines[idx].strip()}`: "
                f"`{raw_lines[nxt_idx].strip()}`"
            )
    return problems


def _is_unconditional_terminator(lines: list[str], idx: int, lang: str) -> bool:
    line = lines[idx]
    stripped = line.strip()
    if not stripped or not TERM_RE.match(line) or "{" in stripped or "}" in stripped:
        return False
    if lang in ("cpp", "js") and not stripped.endswith(";"):
        return False
    if lang == "go" and stripped.endswith((",", "(", "+", "-", "*", "/", "&&", "||", "=", ":")):
        return False
    if stripped.count("(") != stripped.count(")") or stripped.count("[") != stripped.count("]"):
        return False
    return not _preceded_by_unbraced_control(lines, idx, _indent_of(line))


def _preceded_by_unbraced_control(lines: list[str], idx: int, indent: str) -> bool:
    prev_idx = idx - 1
    while prev_idx >= 0 and not lines[prev_idx].strip():
        prev_idx -= 1
    if prev_idx < 0:
        return False
    prev = lines[prev_idx].strip()
    if prev.startswith("#") or prev.endswith("else"):
        return True
    prev_indent = _indent_of(lines[prev_idx])
    if len(prev_indent) < len(indent) and not prev.endswith(("{", ":")):
        return True
    return bool(prev.endswith((")", "else", "do")) and CONTROL_PREFIX_RE.match(prev))


def _indent_of(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _next_non_empty(lines: list[str], start: int) -> int | None:
    for idx in range(start, len(lines)):
        if lines[idx].strip():
            return idx
    return None


def _same_block_executable(term_line: str, nxt_line: str) -> bool:
    if _indent_of(nxt_line) != _indent_of(term_line):
        return False
    nxt = nxt_line.strip()
    if nxt.startswith(("}", "#", ")", ";", "else")):
        return False
    return CASE_LABEL_RE.match(nxt) is None


def _collect_cpp_index(root: Path, all_files: list[str]) -> tuple[dict[str, set[str]], Counter[str], dict[str, str]]:
    header_refs: dict[str, set[str]] = defaultdict(set)
    global_tokens: Counter[str] = Counter()
    cpp_sources: dict[str, str] = {}
    for rel in all_files:
        if rel.startswith(("docs/", "research/")):
            continue
        if not (rel.endswith(CODE_REF_SUFFIXES) or Path(rel).name in ("CMakeLists.txt", "justfile")):
            continue
        path = root / rel
        if not path.is_file():
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        for hname in HEADER_NAME_RE.findall(raw):
            header_refs[hname].add(rel)
        is_cpp_like = rel.endswith((*CPP_SUFFIXES, ".inc"))
        tok_src = strip_c_like_code(raw, backticks=False, keep_strings=True) if is_cpp_like else raw
        global_tokens.update(IDENT_RE.findall(tok_src))
        if rel.startswith(("engine/", "installer/")) and rel.endswith(CPP_SUFFIXES):
            cpp_sources[rel] = raw
    return header_refs, global_tokens, cpp_sources


def _check_cpp_file(rel: str, src: str, global_tokens: Counter[str]) -> list[str]:
    problems = check_unreachable_statements(rel, src, "cpp")
    if _is_cpp_dead_target(rel):
        for line, name in find_cpp_free_funcs(src):
            if global_tokens[name] <= 1:
                problems.append(f"{rel}:{line}: unreferenced C++ function `{name}`")
    return problems


def _check_cpp_and_headers(root: Path, all_files: list[str], selected: set[str] | None) -> tuple[list[str], int]:
    header_refs, global_tokens, cpp_sources = _collect_cpp_index(root, all_files)
    problems: list[str] = []
    checked = 0
    for rel in all_files:
        if selected is not None and rel not in selected:
            continue
        if rel.startswith(("engine/", "installer/")) and rel.endswith(HEADER_SUFFIXES):
            checked += 1
            if not any(other != rel for other in header_refs.get(Path(rel).name, ())):
                problems.append(f"{rel}:1: orphaned header (filename `{Path(rel).name}` is never referenced)")
        if rel in cpp_sources:
            checked += 1
            problems.extend(_check_cpp_file(rel, cpp_sources[rel], global_tokens))
    return problems, checked


def _check_go(root: Path, all_files: list[str], selected: set[str] | None) -> tuple[list[str], int]:
    go_files = [f for f in all_files if f.startswith("app/") and f.endswith(".go") and (root / f).is_file()]
    go_tokens: Counter[str] = Counter()
    stripped_map: dict[str, tuple[str, str]] = {}
    for rel in go_files:
        raw = (root / rel).read_text(encoding="utf-8", errors="replace")
        stripped = strip_c_like_code(raw, backticks=True, keep_strings=True)
        go_tokens.update(IDENT_RE.findall(stripped))
        stripped_map[rel] = (raw, stripped)

    problems: list[str] = []
    checked = 0
    for rel in go_files:
        if selected is not None and rel not in selected:
            continue
        checked += 1
        raw, stripped = stripped_map[rel]
        if not rel.endswith("_test.go"):
            for m in GO_FUNC_RE.finditer(stripped):
                name = m.group(1)
                if name in GO_HOOKS or name.startswith(GO_HOOK_PREFIXES):
                    continue
                if go_tokens[name] <= 1:
                    line = stripped.count("\n", 0, m.start()) + 1
                    problems.append(f"{rel}:{line}: unreferenced Go function `{name}`")
        problems.extend(check_unreachable_statements(rel, raw, "go"))
    return problems, checked


def _collect_webui_index(root: Path, all_files: list[str]) -> tuple[dict[str, set[str]], Counter[str]]:
    asset_refs: dict[str, set[str]] = defaultdict(set)
    app_tokens: Counter[str] = Counter()
    for rel in all_files:
        if not rel.startswith("app/"):
            continue
        path = root / rel
        if not path.is_file():
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        if rel.startswith(WEBUI_REF_PREFIXES):
            for name in WEBUI_ASSET_RE.findall(raw):
                asset_refs[name].add(rel)
        if rel.endswith(APP_TOKEN_SUFFIXES):
            tok_src = strip_c_like_code(raw, backticks=True, keep_strings=True) if rel.endswith(".js") else raw
            app_tokens.update(JS_IDENT_RE.findall(tok_src))
    return asset_refs, app_tokens


def _check_webui_js(rel: str, raw: str, app_tokens: Counter[str]) -> list[str]:
    problems = check_unreachable_statements(rel, raw, "js")
    stripped = strip_c_like_code(raw, backticks=True, keep_strings=True)
    for m in JS_EXPORT_RE.finditer(stripped):
        name = m.group(1)
        if app_tokens[name] <= 1:
            line = stripped.count("\n", 0, m.start()) + 1
            problems.append(f"{rel}:{line}: dead JS export `{name}`")
    return problems


def _check_webui(root: Path, all_files: list[str], selected: set[str] | None) -> tuple[list[str], int]:
    asset_refs, app_tokens = _collect_webui_index(root, all_files)
    problems: list[str] = []
    checked = 0
    for rel in all_files:
        if selected is not None and rel not in selected:
            continue
        is_js = rel.startswith("app/web/js/") and rel.endswith(".js")
        is_css = rel.startswith("app/web/") and rel.endswith(".css")
        if not (is_js or is_css) or not (root / rel).is_file():
            continue
        checked += 1
        if not any(other != rel for other in asset_refs.get(Path(rel).name, ())):
            problems.append(f"{rel}:1: unreferenced WebUI file (`{Path(rel).name}` is never referenced)")
        if is_js:
            raw = (root / rel).read_text(encoding="utf-8", errors="replace")
            problems.extend(_check_webui_js(rel, raw, app_tokens))
    return problems, checked


def check_repo(root: Path, argv: list[str] | None = None) -> tuple[list[str], int]:
    all_files = _all_tracked(root)
    selected: set[str] | None = None
    if argv:
        resolved = root.resolve()
        selected = set()
        for arg in argv:
            p = Path(arg).resolve()
            rel = p.relative_to(resolved).as_posix() if p.is_relative_to(resolved) else arg
            if not rel.startswith(EXCLUDED_PREFIXES):
                selected.add(rel)
    p_cpp, c_cpp = _check_cpp_and_headers(root, all_files, selected)
    p_go, c_go = _check_go(root, all_files, selected)
    p_web, c_web = _check_webui(root, all_files, selected)
    return sorted(p_cpp + p_go + p_web), c_cpp + c_go + c_web


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = repo_root()
    problems, checked = check_repo(root, args)
    if not args:
        fail_if_empty(["x"] if checked else [], "dead-code")
    return report(
        "dead-code",
        problems,
        checked,
        "Remove dead functions, orphaned headers/assets, and unreachable statements.",
    )


if __name__ == "__main__":
    sys.exit(main())
