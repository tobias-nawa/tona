# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Agent tool-handler context propagation rule (Rule 9) for tools/gates/go_safety.py."""

import re
from collections.abc import Callable

AGENT_PREFIX = "app/internal/agent/"
TOOL_REG_CALL_RE = re.compile(r"(?:\.\s*(?:Must)?RegisterFunc|(?<!\.)\bNewToolHandler)\s*\(")
FUNC_LIT_START_RE = re.compile(r"\bfunc\s*\(")
RUN_METHOD_RE = re.compile(r"\bfunc\s*\([^)]+\)\s*Run\s*\(")
UNNAMED_CTX_RE = re.compile(r"^context\.Context$")
DISCARDED_CTX_RE = re.compile(r"^_\s+context\.Context$")
NAMED_CTX_RE = re.compile(r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s+context\.Context$")


def _second_arg_start(code: str, open_idx: int, close_idx: int) -> int:
    """Return index of the second top-level argument inside `code[open_idx:close_idx]`, or -1."""
    depth = 0
    for i in range(open_idx + 1, close_idx):
        ch = code[i]
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            j = i + 1
            while j < close_idx and code[j].isspace():
                j += 1
            return j
    return -1


def _ctx_used_in_body(body: str, ctx_name: str) -> bool:
    """Return True when `ctx_name` is referenced in `body` beyond blank `_ = <ctx_name>` discards."""
    name = re.escape(ctx_name)
    cleaned = re.sub(rf"(?:^|[;{{\n])[ \t]*_\s*=\s*{name}\b", "", body)
    return bool(re.search(rf"(?<!\.)\b{name}\b", cleaned))


def _check_handler_func(
    rel: str,
    code: str,
    fn_start: int,
    param_open: int,
    find_matching_delim: Callable[[str, int, str, str], int],
    find_func_body_brace: Callable[[str, int], int],
) -> str | None:
    body_open = find_func_body_brace(code, param_open)
    if body_open < 0:
        return None
    param_close = find_matching_delim(code, param_open, "(", ")")
    first = code[param_open + 1 : param_close].split(",", 1)[0].strip()
    line = code.count("\n", 0, fn_start) + 1
    if DISCARDED_CTX_RE.match(first) or UNNAMED_CTX_RE.match(first):
        return (
            f"{rel}:{line}: agent tool handler discards context.Context "
            "(accept `ctx context.Context` and propagate local-scope/cancellation context)"
        )
    named = NAMED_CTX_RE.match(first)
    if not named:
        return None
    body_close = find_matching_delim(code, body_open, "{", "}")
    ctx_name = named.group("name")
    if not _ctx_used_in_body(code[body_open + 1 : body_close], ctx_name):
        return (
            f"{rel}:{line}: agent tool handler does not use `{ctx_name}` "
            "(propagate `ctx` to the tool implementation or check `ctx.Err()`)"
        )
    return None


def check_agent_tool_context(
    rel: str,
    code: str,
    find_matching_delim: Callable[[str, int, str, str], int],
    find_func_body_brace: Callable[[str, int], int],
) -> list[str]:
    """Forbid agent tool registrations and Run methods under app/internal/agent/ from discarding context.Context."""
    if not rel.startswith(AGENT_PREFIX):
        return []
    problems: list[str] = []
    for m in TOOL_REG_CALL_RE.finditer(code):
        open_idx = m.end() - 1
        close_idx = find_matching_delim(code, open_idx, "(", ")")
        arg2 = _second_arg_start(code, open_idx, close_idx)
        if arg2 < 0:
            continue
        fn_m = FUNC_LIT_START_RE.match(code, arg2)
        if not fn_m:
            continue
        if err := _check_handler_func(
            rel, code, fn_m.start(), fn_m.end() - 1, find_matching_delim, find_func_body_brace
        ):
            problems.append(err)
    for m in RUN_METHOD_RE.finditer(code):
        if err := _check_handler_func(rel, code, m.start(), m.end() - 1, find_matching_delim, find_func_body_brace):
            problems.append(err)
    return problems
