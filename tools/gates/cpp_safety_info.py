# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Rule 19 of tools/gates/cpp_safety.py: `backend::Info` is never filled by a positional list (tests included).

A new field in the middle of `Info` shifts every positional initializer after it: `{"name", 0, 0, 0, false, 0}` then
puts `false` into the wrong member, or stops compiling on one backend only (the HIP build was red from dea38d57 to
00844e30). A list of more than one element must name its members (`{.name = "x", .kv_host = true}`); `{}` and the
name alone (`{"name"}`, the first member) stay positional.
"""

import re

_STRING = re.compile(r'"(?:\\.|[^"\\\n])*"')
_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
# `Info{`, `Info x{`, `Info x = {` and `Info info(...) const override { return {`; not the definition `struct Info {`
_INFO_LIST = re.compile(
    r"(?<!struct )(?<!class )\bInfo\b\s*(?:\w+\s*)?=?\s*\{"
    r"|\bInfo\s+\w+\s*\([^()]*\)\s*(?:const\s*)?(?:override\s*)?\{\s*return\s*\{"
)


def _clean(source: str) -> str:
    source = _COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), source)
    return _STRING.sub('""', source)


def _top_level_commas(code: str, open_brace: int) -> tuple[int, str]:
    """Number of commas at depth 1 of the braces opened at `open_brace`, and the text after the brace."""
    depth, commas = 0, 0
    for i in range(open_brace, len(code)):
        ch = code[i]
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
            if depth == 0:
                return commas, code[open_brace + 1 : i]
        elif ch == "," and depth == 1:
            commas += 1
    return commas, code[open_brace + 1 :]


def check_positional_info(rel: str, source: str) -> list[str]:
    if not rel.startswith(("engine/", "installer/")) or "third_party" in rel or "Info" not in source:
        return []
    code = _clean(source)
    problems = []
    for m in _INFO_LIST.finditer(code):
        commas, inner = _top_level_commas(code, m.end() - 1)
        if commas and not inner.lstrip().startswith("."):
            line = code.count("\n", 0, m.start()) + 1
            problems.append(
                f"{rel}:{line}: backend::Info filled by a positional list (a new field would shift it); "
                "name the members: {.name = ..., .kv_host = ...}"
            )
    return problems
