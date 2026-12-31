# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Range-for over a part of a temporary, for tools/gates/cpp_safety.py (reads tests too).

`for (auto& x : parse(text)["items"])` walks memory that is already freed: operator[] returns a reference into the
temporary, and the temporary dies before the first step. C++23 (P2718) keeps it alive, but GCC before 15 does not
implement that, and the release and the CI build with GCC 14. A temporary that is itself the range, or a data member
of one, lives long enough in every version.
"""

import re

from list_iter_move_only import strip_comments_and_strings

FOR_RE = re.compile(r"\bfor\s*\(")
RANGE_COLON_RE = re.compile(r"(?<!:):(?!:)")
CALL_HEAD_RE = re.compile(r"(?:[A-Za-z_]\w*\s*::\s*)*(?P<name>[A-Za-z_]\w*)\s*\(")
# What returns a reference into its object: a subscript, or one of these members of json and the containers
INTO_OBJECT_RE = re.compile(r"\s*(?:\[|(?:\.\s*[A-Za-z_]\w*\s*)*\.\s*(?:items|at|front|back|get_ref|c_str)\b\s*[(<])")
# They hand their argument through, so there is no temporary
PASS_THROUGH = {"move", "forward", "as_const"}


def _close_paren(code: str, start: int) -> int:
    """Position after the parenthesis that closes the one before `start`, or -1."""
    depth = 1
    for i in range(start, len(code)):
        depth += (code[i] == "(") - (code[i] == ")")
        if depth == 0:
            return i + 1
    return -1


def _walks_dead_part(range_expr: str) -> bool:
    head = CALL_HEAD_RE.match(range_expr)
    if not head or head.group("name") in PASS_THROUGH:
        return False
    end = _close_paren(range_expr, head.end())
    return end > 0 and INTO_OBJECT_RE.match(range_expr, end) is not None


def check_range_for(rel: str, source: str) -> list[str]:
    code = strip_comments_and_strings(source)
    problems = []
    for m in FOR_RE.finditer(code):
        end = _close_paren(code, m.end())
        if end < 0:
            continue
        colon = RANGE_COLON_RE.search(code, m.end(), end)
        if colon and _walks_dead_part(code[colon.end() : end - 1].strip()):
            line = code.count("\n", 0, m.start()) + 1
            problems.append(
                f"{rel}:{line}: range-for over a part of a temporary, which GCC 14 frees before the first step "
                "(keep the temporary in a variable first)"
            )
    return problems
