# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Discarded sync-sink errors (Rule 13) for tools/gates/go_safety.py."""

import re

SINK_PREFIXES = ("app/internal/documents/", "app/internal/todos/", "app/internal/schedule/")

DISCARDED_SYNC_RE = re.compile(r"(?m)^[ \t]*_\s*=\s*[A-Za-z_][A-Za-z0-9_.]*\.((?:Sync|Upsert)[A-Za-z0-9_]*)\s*\(")


def check_discarded_sync_error(rel: str, code: str) -> list[str]:
    """Reject `_ = x.SyncFoo(...)` where a failed sync leaves a stale or missing reminder or todo."""
    if not rel.startswith(SINK_PREFIXES):
        return []
    problems: list[str] = []
    for m in DISCARDED_SYNC_RE.finditer(code):
        line = code.count("\n", 0, m.start()) + 1
        problems.append(
            f"{rel}:{line}: discarded error from {m.group(1)}(...); a failed sync leaves a stale or missing "
            "entry, so handle or log the error"
        )
    return problems
