# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""GPU lane-divergent SIMD/warp collective rule (Rule 10) for tools/gates/cpp_safety.py."""

import re

COLLECTIVE_BACKEND_PREFIXES = ("engine/backends/hip/", "engine/backends/cuda/", "engine/backends/metal/")
COLLECTIVE_SUFFIXES = (".metal", ".hip", ".cu", ".h", ".hpp")
# Minimum full-warp / full-simdgroup width across supported GPU backends (CUDA/Metal = 32, AMD = 32 or 64).
SUBWARP_LIMIT = 32

COLLECTIVE_RE = re.compile(
    r"(?<![.>])\b(?P<name>"
    r"simd_(?:broadcast(?:_first)?|shuffle(?:_(?:down|up|xor))?"
    r"|prefix_(?:in|ex)clusive_sum|sum|max|min|any|all)"
    r"|__shfl(?:_(?:down|up|xor))?(?:_sync)?"
    r")\s*\("
)

_LANE_VAR = r"(?:[A-Za-z_]\w*\s*(?:\.|->)\s*)?(?:lane|lane_id|tid|threadIdx\s*\.\s*x)"
_INT_LIT = r"(?P<num>0[xX][0-9a-fA-F]+|\d+)[uUlL]*"
LANE_GUARD_RE = re.compile(rf"^{_LANE_VAR}\s*(?:<=|<|==)\s*{_INT_LIT}$")
REV_LANE_GUARD_RE = re.compile(rf"^{_INT_LIT}\s*(?:>=|>|==)\s*{_LANE_VAR}$")

IF_RE = re.compile(r"\bif\s*\(")
ELSE_RE = re.compile(r"\belse\b")
CTRL_HDR_RE = re.compile(r"(?:for|while|if|switch)\s*\(")
RETURN_PREFIX_RE = re.compile(r"^return\b\s*")


def is_gpu_collective_file(rel: str) -> bool:
    """Return True for HIP, CUDA, or Metal kernel/header files covered by Rule 10."""
    return rel.startswith(COLLECTIVE_BACKEND_PREFIXES) and rel.endswith(COLLECTIVE_SUFFIXES)


def needs_gpu_collective_check(rel: str, code: str) -> bool:
    """Return True when a file may contain GPU SIMD/warp collectives covered by Rule 10."""
    return is_gpu_collective_file(rel) and ("simd_" in code or "__shfl" in code)


def _match_delim(text: str, start: int, opener: str, closer: str) -> int:
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while s.startswith("(") and _match_delim(s, 0, "(", ")") == len(s) - 1:
        s = s[1:-1].strip()
    return s


def _split_top_op(expr: str, op: str) -> list[str]:
    parts: list[str] = []
    depth, start, i, n = 0, 0, 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif depth == 0 and expr[i : i + 2] == op:
            parts.append(expr[start:i])
            i += 2
            start = i
            continue
        i += 1
    parts.append(expr[start:])
    return parts


def _match_lane_atom(atom: str) -> str | None:
    s = _strip_outer_parens(atom)
    m = LANE_GUARD_RE.match(s) or REV_LANE_GUARD_RE.match(s)
    if m is not None and int(m.group("num"), 0) < SUBWARP_LIMIT:
        return " ".join(s.split())
    return None


def _subwarp_lane_guard(cond: str) -> str | None:
    s = _strip_outer_parens(cond)
    if not s or len(_split_top_op(s, "||")) > 1:
        return None
    for part in _split_top_op(s, "&&"):
        guard = _match_lane_atom(part)
        if guard is not None:
            return guard
    return None


def _is_preproc_if(code: str, pos: int) -> bool:
    line_start = code.rfind("\n", 0, pos) + 1
    return code[line_start:pos].lstrip().startswith("#")


def _scan_simple_stmt_end(code: str, pos: int) -> int:
    depth = 0
    for i in range(pos, len(code)):
        ch = code[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                return i
            depth -= 1
        elif ch == ";" and depth == 0:
            return i + 1
    return len(code)


def _scan_stmt_end(code: str, pos: int) -> int:
    n = len(code)
    while pos < n and code[pos].isspace():
        pos += 1
    if pos >= n:
        return n
    if code[pos] == "{":
        close = _match_delim(code, pos, "{", "}")
        return close + 1 if close >= 0 else n
    m = CTRL_HDR_RE.match(code, pos)
    if m is not None:
        close = _match_delim(code, m.end() - 1, "(", ")")
        return _scan_stmt_end(code, close + 1) if close >= 0 else n
    return _scan_simple_stmt_end(code, pos)


def _if_guard_spans(code: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for m in IF_RE.finditer(code):
        if _is_preproc_if(code, m.start()):
            continue
        close = _match_delim(code, m.end() - 1, "(", ")")
        if close < 0:
            continue
        guard = _subwarp_lane_guard(code[m.end() : close])
        if guard is None:
            continue
        body_start = close + 1
        body_end = _scan_stmt_end(code, body_start)
        spans.append((body_start, body_end, f"if ({guard})"))
        tail = body_end
        while tail < len(code) and code[tail].isspace():
            tail += 1
        em = ELSE_RE.match(code, tail)
        if em is not None:
            else_end = _scan_stmt_end(code, em.end())
            spans.append((em.end(), else_end, f"else of if ({guard})"))
    return spans


def _is_scope_colon(code: str, i: int) -> bool:
    return (i > 0 and code[i - 1] == ":") or (i + 1 < len(code) and code[i + 1] == ":")


def _is_assign_eq(code: str, i: int) -> bool:
    prev = code[i - 1] if i > 0 else ""
    nxt = code[i + 1] if i + 1 < len(code) else ""
    return prev not in ("=", "!", "<", ">") and nxt != "="


def _is_cond_stop(code: str, i: int) -> bool:
    ch = code[i]
    if ch in ";{},?":
        return True
    if ch == ":":
        return not _is_scope_colon(code, i)
    return ch == "=" and _is_assign_eq(code, i)


def _ternary_cond(code: str, q_pos: int) -> str:
    depth, start = 0, 0
    for i in range(q_pos - 1, -1, -1):
        ch = code[i]
        if ch in ")]":
            depth += 1
        elif ch in "([":
            if depth == 0:
                start = i + 1
                break
            depth -= 1
        elif depth == 0 and _is_cond_stop(code, i):
            start = i + 1
            break
    return RETURN_PREFIX_RE.sub("", code[start:q_pos].strip())


def _ternary_colon(code: str, q_pos: int) -> int:
    depth = tern = 0
    for i in range(q_pos + 1, len(code)):
        ch = code[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                return -1
            depth -= 1
        elif depth > 0:
            continue
        elif ch == ";":
            return -1
        elif ch == "?":
            tern += 1
        elif ch == ":" and not _is_scope_colon(code, i):
            if tern == 0:
                return i
            tern -= 1
    return -1


def _ternary_false_end(code: str, colon_pos: int) -> int:
    depth = tern = 0
    for i in range(colon_pos + 1, len(code)):
        ch = code[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                return i
            depth -= 1
        elif depth > 0:
            continue
        elif ch in ";,":
            return i
        elif ch == "?":
            tern += 1
        elif ch == ":" and not _is_scope_colon(code, i):
            if tern == 0:
                return i
            tern -= 1
    return len(code)


def _ternary_guard_spans(code: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    idx = code.find("?")
    while idx >= 0:
        guard = _subwarp_lane_guard(_ternary_cond(code, idx))
        if guard is not None:
            colon = _ternary_colon(code, idx)
            if colon >= 0:
                end = _ternary_false_end(code, colon)
                spans.append((idx + 1, end, f"{guard} ? ..."))
        idx = code.find("?", idx + 1)
    return spans


def check_gpu_divergent_collective(rel: str, code: str) -> list[str]:
    """Reject GPU SIMD/warp collectives nested inside sub-warp lane guards (Rule 10)."""
    if not needs_gpu_collective_check(rel, code):
        return []
    collectives = list(COLLECTIVE_RE.finditer(code))
    if not collectives:
        return []
    spans = _if_guard_spans(code) + _ternary_guard_spans(code)
    if not spans:
        return []
    problems: list[str] = []
    for m in collectives:
        hit = next((guard for lo, hi, guard in spans if lo <= m.start() < hi), None)
        if hit is not None:
            line = code.count("\n", 0, m.start()) + 1
            name = m.group("name")
            problems.append(
                f"{rel}:{line}: GPU collective '{name}' inside sub-warp lane guard '{hit}' "
                "(hoist the collective above the guard or move the lane guard into its argument)"
            )
    return problems
