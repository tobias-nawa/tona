# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Self-referential struct value return rule (Rule 11) for tools/gates/go_safety.py."""

import re
from collections.abc import Callable

FUNC_DECL_RE = re.compile(r"\bfunc\b")
RECEIVER_FOLLOW_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*[\[\(]")
IDENT_PREFIX_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
NAMED_RET_RE = re.compile(r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s+(?P<typ>.+)$")
BARE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
TYPE_KEYWORDS = frozenset({"func", "struct", "interface", "map", "chan"})

SELF_REF_ASSIGN_RE = re.compile(
    r"(?<!\.)\b(?P<var>[A-Za-z_][A-Za-z0-9_]*)"
    r"(?:\.[A-Za-z_][A-Za-z0-9_]*|\[\s*[^\]\n]+\s*\])+\s*=(?!=)\s*"
    r"(?:(?:uintptr|unsafe\.Pointer)\s*\(\s*)*&\s*(?P=var)\b"
    r"(?:\.[A-Za-z_][A-Za-z0-9_]*|\[\s*[^\]\n]+\s*\])*"
)
RETURN_STMT_RE = re.compile(r"(?:^|[;{\n])[ \t]*return\b(?P<expr>[^\n;{}]*)")


def _split_top_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth, start = 0, 0
    for i, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    parts.append(text[start:].strip())
    return parts


def _collect_all_funcs(
    code: str,
    find_func_body_brace: Callable[[str, int], int],
    find_matching_delim: Callable[[str, int, str, str], int],
) -> list[tuple[int, int, int]]:
    spans: list[tuple[int, int, int]] = []
    pos = 0
    while m := FUNC_DECL_RE.search(code, pos):
        brace = find_func_body_brace(code, m.end())
        if brace < 0:
            pos = m.end()
            continue
        end = find_matching_delim(code, brace, "{", "}")
        spans.append((m.end(), brace, end))
        pos = brace + 1
    return spans


def _extract_return_spec(sig: str, find_matching_delim: Callable[[str, int, str, str], int]) -> str:
    s = sig.strip()
    if s.startswith("("):
        close = find_matching_delim(s, 0, "(", ")")
        rest = s[close + 1 :].lstrip()
        m = RECEIVER_FOLLOW_RE.match(rest)
        if m and m.group(1) != "func":
            s = rest
    if name_m := IDENT_PREFIX_RE.match(s):
        s = s[name_m.end() :].lstrip()
    if s.startswith("["):
        s = s[find_matching_delim(s, 0, "[", "]") + 1 :].lstrip()
    if s.startswith("("):
        return s[find_matching_delim(s, 0, "(", ")") + 1 :].strip()
    return ""


def _parse_returns(ret_spec: str) -> tuple[list[str], dict[str, str]]:
    if not ret_spec:
        return [], {}
    if not (ret_spec.startswith("(") and ret_spec.endswith(")")):
        return [ret_spec], {}
    items = _split_top_commas(ret_spec[1:-1])
    types_rev: list[str] = []
    named: dict[str, str] = {}
    last_named_type = ""
    for item in reversed(items):
        m = NAMED_RET_RE.match(item)
        if m and m.group("name") not in TYPE_KEYWORDS:
            last_named_type = m.group("typ").strip()
            named[m.group("name")] = last_named_type
            types_rev.append(last_named_type)
        elif last_named_type and BARE_IDENT_RE.match(item):
            named[item] = last_named_type
            types_rev.append(last_named_type)
        else:
            last_named_type = ""
            types_rev.append(item)
    types_rev.reverse()
    return types_rev, named


def _is_pointer_var(sig: str, body: str, var: str) -> bool:
    v = re.escape(var)
    if re.search(rf"(?<!\.)\b{v}\s*(?:,\s*[A-Za-z_][A-Za-z0-9_]*\s*)*\*", sig):
        return True
    if re.search(rf"(?<!\.)\b{v}\s*:=\s*(?:&|new\s*\()", body):
        return True
    return bool(re.search(rf"\bvar\s+{v}\s*(?:\*|=(?!=)\s*(?:&|new\s*\())", body))


def _match_value_return(
    item: str,
    idx: int,
    var: str,
    ret_types: list[str],
    sig_body: tuple[str, str],
) -> bool:
    if re.fullmatch(rf"\*\s*{re.escape(var)}", item):
        return True
    if item != var:
        return False
    if idx < len(ret_types) and ret_types[idx].startswith("*"):
        return False
    return not _is_pointer_var(sig_body[0], sig_body[1], var)


def _check_func_returns(
    sig: str,
    body: str,
    self_ref_vars: list[str],
    find_matching_delim: Callable[[str, int, str, str], int],
) -> list[tuple[int, str]]:
    ret_types, named_returns = _parse_returns(_extract_return_spec(sig, find_matching_delim))
    hits: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()
    for ret_m in RETURN_STMT_RE.finditer(body):
        expr = ret_m.group("expr").strip()
        ret_pos = body.find("return", ret_m.start())
        if not expr:
            matched = [v for v in self_ref_vars if v in named_returns and not named_returns[v].startswith("*")]
        else:
            items = _split_top_commas(expr)
            matched = [
                v
                for idx, item in enumerate(items)
                for v in self_ref_vars
                if _match_value_return(item, idx, v, ret_types, (sig, body))
            ]
        for var in matched:
            if (ret_pos, var) not in seen:
                seen.add((ret_pos, var))
                hits.append((ret_pos, var))
    return hits


def check_self_ref_value_return(
    rel: str,
    code: str,
    find_matching_delim: Callable[[str, int, str, str], int],
    find_func_body_brace: Callable[[str, int], int],
    blank_inner_spans: Callable[[str, int, list[tuple[int, int]]], str],
) -> list[str]:
    """Reject Go functions that store &v.field inside v and return v by value."""
    if "&" not in code or "return" not in code:
        return []
    problems: list[str] = []
    spans = _collect_all_funcs(code, find_func_body_brace, find_matching_delim)
    for sig_start, start, end in spans:
        inner = [(st2, en2) for _, st2, en2 in spans if start < st2 and en2 < end]
        body = blank_inner_spans(code[start : end + 1], start, inner)
        self_ref_vars = list(dict.fromkeys(m.group("var") for m in SELF_REF_ASSIGN_RE.finditer(body)))
        if not self_ref_vars:
            continue
        sig = code[sig_start:start]
        for rel_pos, var in _check_func_returns(sig, body, self_ref_vars, find_matching_delim):
            line = code.count("\n", 0, start + rel_pos) + 1
            problems.append(
                f"{rel}:{line}: returning self-referential struct '{var}' by value leaves internal pointers "
                f"dangling in the caller copy (allocate '&T{{...}}' and return a pointer instead)"
            )
    return problems
