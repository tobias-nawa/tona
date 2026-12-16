# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Rule 13 for tools/gates/cpp_safety.py: backend recover()/reset() act on the active slot only.

The server recovers the slot whose pass failed and keeps the other slots' sequences (engine.cpp,
prefill_interleave.cpp).
A recover() or reset() body that loops over all slots wipes another user's sequence. A loop that really spans one
sequence (for example per-layer state) carries `// all slots: <reason>` on the loop line or the line above.
"""

import re

BACKENDS_PREFIX = "engine/backends/"
REASON_MARK = "// all slots:"
METHOD_RE = re.compile(
    r"\bvoid\s+(?:\w+\s*::\s*)*(?:recover|reset)\s*\([^)]*\)\s*(?:const\s*)?(?:override\s*)?(?:noexcept\s*)?\{"
)
LOOP_RE = re.compile(
    r"\bfor\s*\([^;{}]*:\s*[\w.>\-]*\bslots\w*\s*\)"  # range-for over slots, slots_, slots_pre
    r"|\bfor\s*\([^{}]*<\s*[\w.>\-]*\bslots\w*\.size\s*\(\)"
    r"|\bfor\s*\([^{}]*<\s*(?:n_?seqs|seqs\s*\(\))"
)


def _body_end(code: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(code)):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return len(code)


def check_recover_all_slots(rel: str, code: str, source: str) -> list[str]:
    """Flag a backend recover()/reset() body that loops over all slots without an `// all slots:` reason."""
    if not rel.startswith(BACKENDS_PREFIX) or ("slot" not in code and "seqs" not in code):
        return []
    raw_lines = source.split("\n")
    problems: list[str] = []
    for method in METHOD_RE.finditer(code):
        body_start = method.end() - 1
        body = code[body_start : _body_end(code, body_start)]
        for loop in LOOP_RE.finditer(body):
            line = code.count("\n", 0, body_start + loop.start()) + 1
            nearby = raw_lines[max(0, line - 2) : line]
            if any(REASON_MARK in text for text in nearby):
                continue
            problems.append(
                f"{rel}:{line}: recover()/reset() loops over all slots (the server recovers only the failed slot; "
                f"reset the active slot only or add `{REASON_MARK} <reason>`)"
            )
    return problems
