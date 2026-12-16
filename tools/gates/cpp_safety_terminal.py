# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Terminal output rule (Rule 13) for tools/gates/cpp_safety.py."""

import re

CLIENT_PREFIX = "engine/client/"
JSON_TEXT_RE = re.compile(r"\b(?:json_str|jstr)\s*\(")
STATEMENT_END_RE = re.compile(r"[;{}]")


def check_unsanitized_terminal_json(rel: str, code: str) -> list[str]:
    """Reject streaming a json_str()/jstr() result in client code unless sanitize_terminal_text wraps the statement.

    Server replies and GGUF metadata are untrusted; raw ESC bytes in them reach the terminal as OSC 52 or cursor
    escapes. Text that is first stored in a variable is out of reach of this check: sanitize where the value is read.
    """
    if not rel.startswith(CLIENT_PREFIX) or "<<" not in code or not JSON_TEXT_RE.search(code):
        return []
    problems = []
    pos = 0
    for end in [m.end() for m in STATEMENT_END_RE.finditer(code)] + [len(code)]:
        stmt = code[pos:end]
        if "<<" in stmt and JSON_TEXT_RE.search(stmt) and "sanitize_terminal_text" not in stmt:
            first = pos + JSON_TEXT_RE.search(stmt).start()
            problems.append(
                f"{rel}:{code.count(chr(10), 0, first) + 1}: json_str() text streamed to the terminal without "
                "top::sanitize_terminal_text (untrusted server or model text can carry escape sequences)"
            )
        pos = end
    return problems
