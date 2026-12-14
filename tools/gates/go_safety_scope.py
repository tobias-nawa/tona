# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Atomic local-scope source registration rule (Rule 10) for tools/gates/go_safety.py."""

import re
from collections.abc import Callable

SERVER_PREFIX = "app/internal/server/"
SOURCES_ADD_RE = re.compile(r"(?:\.\s*Sources|(?<!\.)\bSources)\s*\.\s*(Add(?:Context)?)\s*\(")
SET_SCOPE_RE = re.compile(r"\.\s*SetScope\s*\(")


def check_atomic_source_scope(
    rel: str,
    code: str,
    collect_funcs: Callable[[str], list[tuple[int, int, int]]],
    blank_inner_spans: Callable[[str, int, list[tuple[int, int]]], str],
) -> list[str]:
    """Reject functions in app/internal/server/*.go that pair Sources.Add(...) with .SetScope(...)."""
    if not rel.startswith(SERVER_PREFIX) or "/" in rel[len(SERVER_PREFIX) :]:
        return []
    if "Sources" not in code or "SetScope" not in code:
        return []
    problems: list[str] = []
    spans = collect_funcs(code)
    for _, start, end in spans:
        inner = [(st2, en2) for _, st2, en2 in spans if start < st2 and en2 < end]
        body = blank_inner_spans(code[start : end + 1], start, inner)
        add_m = SOURCES_ADD_RE.search(body)
        if not add_m or not SET_SCOPE_RE.search(body):
            continue
        line = code.count("\n", 0, start + add_m.start()) + 1
        method = add_m.group(1)
        problems.append(
            f"{rel}:{line}: non-atomic Sources.{method}(...) paired with .SetScope(...) in the same function "
            "(use atomic Sources.AddScoped(...) so local-scope files never appear shared)"
        )
    return problems
