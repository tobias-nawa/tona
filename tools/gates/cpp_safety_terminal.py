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


SERVER_TEXT_RE = re.compile(
    r"(?:\b(?:read_json_string|json_str|jstr)\s*\([^;]*?,\s*\"(?:message|error)\")"
    r"|(?:\[\"(?:message|error)\"\]\s*\.get<std::string>\(\))"
    r"|\b\w+\.stderr_data\b(?!\s*,)"  # a read of a child's stderr; passing it on as an argument is not
)
COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)


def check_unsanitized_server_text(rel: str, source: str) -> list[str]:
    """Reject reading a server's error text or a child's stderr in client code without sanitizing it in that statement.

    Rule 13 only sees text that is streamed in the statement that reads it. Error extractors store the text and
    return it later, so the escape sequences would reach the terminal from another statement: sanitize where the value
    is read.
    """
    if not rel.startswith(CLIENT_PREFIX) or "/tests/" in rel:
        return []
    # The key names ("message", "error") are string literals, which the main gate blanks: read the raw text
    code = COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), source)
    if not SERVER_TEXT_RE.search(code):
        return []
    problems = []
    pos = 0
    for end in [m.end() for m in STATEMENT_END_RE.finditer(code)] + [len(code)]:
        stmt = code[pos:end]
        hit = SERVER_TEXT_RE.search(stmt)
        covered_by_rule13 = "<<" in stmt and JSON_TEXT_RE.search(stmt)
        if hit and not covered_by_rule13 and "sanitize_terminal_text" not in stmt:
            line = code.count(chr(10), 0, pos + hit.start()) + 1
            problems.append(
                f"{rel}:{line}: server error text or child stderr read without top::sanitize_terminal_text in the "
                "same statement (it is printed later, and escape sequences in it would reach the terminal)"
            )
        pos = end
    return problems
