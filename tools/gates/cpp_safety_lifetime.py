# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Server response and chat parser lifetime rules (Rules 11 and 12) for tools/gates/cpp_safety.py."""

import re

SERVER_PREFIX = "engine/server/"
CHAT_PATH_RE = re.compile(r"^engine/(?:models/(?:[^/]+/)*chat[^/]*|models/[^/]+/chat/.*)\.(?:h|hpp|cpp)$")
BARE_DUMP_RE = re.compile(r"(?:\.|->)\s*dump\s*\(\s*\)")
REF_MEMBER_RE = re.compile(
    r"^\s*(?:const\s+)?(?:(?:nlohmann\s*::\s*)?json|std\s*::\s*string(?:_view)?|string)\s*&\s*\w+_\s*;", re.MULTILINE
)


def check_bare_dump(rel: str, code: str) -> list[str]:
    """Reject strict .dump() in server code: invalid UTF-8 from headers or GGUF metadata throws and returns a 500."""
    if not rel.startswith(SERVER_PREFIX) or "dump" not in code:
        return []
    return [
        f"{rel}:{code.count(chr(10), 0, m.start()) + 1}: strict json .dump() throws type_error.316 on invalid UTF-8 "
        "(pass -1, ' ', false, json::error_handler_t::replace)"
        for m in BARE_DUMP_RE.finditer(code)
    ]


def check_chat_reference_members(rel: str, code: str) -> list[str]:
    """Reject json or string reference members in chat classes: parsers outlive the tools they were built from."""
    if not CHAT_PATH_RE.match(rel):
        return []
    return [
        f"{rel}:{code.count(chr(10), 0, m.start()) + 1}: reference member {m.group(0).strip()} in a chat class "
        "(a parser outlives the request arguments it was built from; store the value)"
        for m in REF_MEMBER_RE.finditer(code)
    ]
