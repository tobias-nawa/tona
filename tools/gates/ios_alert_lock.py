# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""iOS root view gate: every presentation binding in RootShellView checks the biometric lock.

`RootShellView` draws the lock overlay, but `.alert`, `.confirmationDialog`, `.sheet`, and `.fullScreenCover`
modifiers attached to the root stay presentable underneath it. A binding that does not read `isLocked` lets a
destructive action (for example "discard unsynced work and pair") run while the app is locked. An intended exception
carries `// ios-alert-lock: allow` on the modifier line or the line above.
"""

import re
import sys
from pathlib import Path

from common import fail_if_empty, report
from ios_privacy import _strip_swift_comments_and_strings

ROOT_VIEWS = ("mobile/ios/Sources/TonaApp/Views/RootShellView.swift",)
MODIFIER_RE = re.compile(r"\.(?:alert|confirmationDialog|sheet|fullScreenCover)\(")
ALLOW = "ios-alert-lock: allow"


def _call_end(text: str, open_idx: int) -> int:
    """Index of the parenthesis that closes the call opened at open_idx."""
    depth = 0
    for i in range(open_idx, len(text)):
        depth += text[i] == "("
        depth -= text[i] == ")"
        if depth == 0:
            return i
    return len(text) - 1


def check_text(rel: str, raw: str) -> list[str]:
    """Violations in one Swift source."""
    stripped = _strip_swift_comments_and_strings(raw)
    raw_lines = raw.split("\n")
    problems: list[str] = []
    for m in MODIFIER_RE.finditer(stripped):
        line = stripped.count("\n", 0, m.start())
        allowed = any(ALLOW in raw_lines[k] for k in (line - 1, line) if k >= 0)
        end = _call_end(stripped, m.end() - 1)
        if not allowed and "isLocked" not in stripped[m.start() : end + 1]:
            problems.append(f"{rel}:{line + 1}: `{m.group(0)[1:-1]}` binding does not check `isLocked`")
    return problems


def main() -> int:
    files = [f for f in ROOT_VIEWS if Path(f).is_file()]
    fail_if_empty(files, "ios-alert-lock")
    problems = [p for f in files for p in check_text(f, Path(f).read_text(encoding="utf-8"))]
    return report(
        "ios-alert-lock",
        problems,
        len(files),
        f"gate the binding with `!appState.lockManager.isLocked`, or mark an intended exception with `// {ALLOW}`",
    )


if __name__ == "__main__":
    sys.exit(main())
