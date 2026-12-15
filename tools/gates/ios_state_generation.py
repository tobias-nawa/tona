# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""iOS view-model gate: no state write after a network await without a generation check.

An async function in mobile/ios/Sources/TonaApp/State/ that awaits `client.<call>` and then assigns
a `@Published` property must check a session or selection generation (or a helper such as
`isSearchCurrent`) between the await and the first write. Without it, a response that arrives
after sign-out, a client swap, a chat switch, or an eviction is written back into state that no
longer matches the request (audit findings A31/A32: stale search hits and chat content).

The rule is line-oriented on purpose: it flags only the first write after each network await, so
a function with several awaits needs a check after every one of them.
"""

import re
import sys
from pathlib import Path

from common import fail_if_empty, report, tracked_files
from ios_privacy import _strip_swift_comments_and_strings

STATE_DIR = "mobile/ios/Sources/TonaApp/State/"

PUBLISHED_RE = re.compile(
    r"@Published\s+(?:public\s+|internal\s+|private\(set\)\s+|public\s+private\(set\)\s+)*var\s+(\w+)"
)
FUNC_RE = re.compile(r"^\s*(?:@\w+\s+)*(?:(?:public|internal|private|fileprivate|static|final)\s+)*func\s+(\w+)")
NETWORK_AWAIT_RE = re.compile(r"\bawait\s+(?:self\.)?client\.\w+")
CHECK_RE = re.compile(
    r"(?:sessionGeneration|selectionGeneration|[Gg]eneration|\bgen)\s*[=!]=|"
    r"\bisSearchCurrent\(|\bisCurrentSelection\(|\bisCurrent\("
)


def _functions(lines: list[str]) -> list[tuple[str, int, int]]:
    """(name, first line index, last line index) of each func, by brace matching."""
    funcs: list[tuple[str, int, int]] = []
    for i, line in enumerate(lines):
        m = FUNC_RE.match(line)
        if not m:
            continue
        depth, seen, j = 0, False, i
        while j < len(lines):
            depth += lines[j].count("{") - lines[j].count("}")
            seen = seen or "{" in lines[j]
            if seen and depth <= 0:
                break
            j += 1
        funcs.append((m.group(1), i, min(j, len(lines) - 1)))
    return funcs


def _write_re(names: set[str]) -> re.Pattern[str] | None:
    if not names:
        return None
    alt = "|".join(sorted(map(re.escape, names)))
    return re.compile(
        rf"^\s*(?:self\.)?(?:{alt})(?:\[[^\]]*\])?\s*(?:=|\+=|\.(?:append|insert|removeAll|remove)\b)[^=]"
    )


def check_source(rel: str, text: str, published: set[str]) -> list[str]:
    """Violations in one file; `published` holds the @Published names of the whole State directory."""
    write = _write_re(published)
    if write is None:
        return []
    lines = _strip_swift_comments_and_strings(text).split("\n")
    problems: list[str] = []
    for name, start, end in _functions(lines):
        pending: int | None = None
        for k in range(start, end + 1):
            line = lines[k]
            if NETWORK_AWAIT_RE.search(line):
                pending = k
            if pending is not None and k > pending:
                if CHECK_RE.search(line):
                    pending = None
                elif write.match(line):
                    problems.append(
                        f"{rel}:{k + 1}: `{name}` writes state after the network await at line {pending + 1}"
                        " without a generation check"
                    )
                    pending = None
            elif pending == k and CHECK_RE.search(line):
                pending = None
    return problems


def main() -> int:
    files = [f for f in tracked_files((".swift",)) if f.startswith(STATE_DIR)]
    texts = {f: Path(f).read_text(encoding="utf-8") for f in files}
    published = {m for t in texts.values() for m in PUBLISHED_RE.findall(t)}
    fail_if_empty(files, "ios-state-generation")
    problems = [p for f, t in texts.items() for p in check_source(f, t, published)]
    return report(
        "ios-state-generation",
        problems,
        len(files),
        "after every network await, compare a captured generation (`gen == ...Generation`) or call "
        "`isCurrent(...)`, `isCurrentSelection(...)`, or `isSearchCurrent(...)` before writing @Published state",
    )


if __name__ == "__main__":
    sys.exit(main())
