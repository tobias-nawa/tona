# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""JSON safety rules (Rule 5) for tools/gates/cpp_safety.py."""

import re
from collections.abc import Callable

JSON_SAFETY_PREFIXES = ("engine/client/", "installer/")
JSON_VALUE_HEAD_RE = re.compile(r"(?:\.|->)\s*(?:template\s+)?value\s*")
JSON_PARSE_CALL_RE = re.compile(r"\b(?:nlohmann\s*::\s*)?(?:ordered_)?json\s*::\s*parse\s*\(")


def check_json_safety(
    rel: str,
    code: str,
    match_delim: Callable[[str, int, str, str], int],
    split_top_args: Callable[[str], list[str]],
) -> list[str]:
    """Reject throwing json::value(key, default) and direct json::parse(...) in client and installer code."""
    if not rel.startswith(JSON_SAFETY_PREFIXES):
        return []
    problems: list[str] = []
    if "value" in code:
        for m in JSON_VALUE_HEAD_RE.finditer(code):
            pos = m.end()
            if pos < len(code) and code[pos] == "<":
                end = match_delim(code, pos, "<", ">")
                if end < 0:
                    continue
                pos = end + 1
                while pos < len(code) and code[pos].isspace():
                    pos += 1
            if pos >= len(code) or code[pos] != "(":
                continue
            close = match_delim(code, pos, "(", ")")
            if close < 0 or len(split_top_args(code[pos + 1 : close])) != 2:
                continue
            line = code.count("\n", 0, m.start()) + 1
            problems.append(
                f"{rel}:{line}: throwing nlohmann::json::value(key, default) call "
                "(check contains/find and type before extracting instead)"
            )
    if "parse" in code:
        for m in JSON_PARSE_CALL_RE.finditer(code):
            line = code.count("\n", 0, m.start()) + 1
            call = re.sub(r"\s+", "", m.group(0)).rstrip("(")
            problems.append(
                f"{rel}:{line}: direct {call}(...) call "
                "(use depth-limited tona::safe_json_parse or tona::safe_json_parse_or_throw instead)"
            )
    return problems
