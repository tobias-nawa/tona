# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Android generation gate: coroutines that write UI state after a server call must check a generation.

Usage: android_generation.py [FILE...]  (no arguments: all tracked Kotlin files under mobile/android/.../data/)

A function in `data/` that awaits a server call (`activeClient.<call>(` or `suspendRunCatching`) and afterwards writes
`state.update` / `state.value =` must also consult at least one guard: the session (`isCurrent(`, `isCurrentSession(`,
`sessionGeneration`, `sessionTransitionGen`), the transport (`currentTransportGeneration(`) or the sync mutation
generation (`currentSyncMutationGeneration(`, `expectedGeneration`). Without one, a response that arrives after
sign-out, re-pairing, or a sync eviction is written back over newer state. Comments and string literals are ignored.
"""

import re
import sys

from common import fail_if_empty, gate_files, repo_root, report

DATA_PREFIX = "mobile/android/app/src/main/java/dev/tona/mobile/data/"

CALL_RE = re.compile(r"\bactiveClient\s*\.\s*\w+\s*\(|\bsuspendRunCatching\b")
WRITE_RE = re.compile(r"\bstate\s*\.\s*update\b|\bstate\s*\.\s*value\s*=(?!=)")
GUARD_RE = re.compile(
    r"\bisCurrent\s*\(|\bisCurrentSession\b|\bsessionGeneration\b|\bsessionTransitionGen\b"
    r"|\bcurrentTransportGeneration\s*\(|\bcurrentSyncMutationGeneration\s*\(|\bexpectedGeneration\b"
)
FUN_RE = re.compile(r"\bfun\s+(?:<[^>]*>\s*)?(?:[\w.<>?, ]+\.)?(?P<name>\w+)\s*\(")


def strip_noncode(text: str) -> str:
    """Blank out comments and string literals, keeping offsets and newlines."""
    out = list(text)
    i, n = 0, len(text)
    while i < n:
        two = text[i : i + 2]
        if two == "//":
            j = text.find("\n", i)
            j = n if j == -1 else j
        elif two == "/*":
            j = text.find("*/", i + 2)
            j = n if j == -1 else j + 2
        elif text.startswith('"""', i):
            j = text.find('"""', i + 3)
            j = n if j == -1 else j + 3
        elif text[i] in "\"'":
            quote = text[i]
            j = i + 1
            while j < n and text[j] != quote and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            j = min(j + 1, n)
        else:
            i += 1
            continue
        for k in range(i, j):
            if out[k] != "\n":
                out[k] = " "
        i = j
    return "".join(out)


def function_bodies(code: str) -> list[tuple[str, int, int]]:
    """(name, start, end) of each `fun` that has a braced body."""
    found = []
    for m in FUN_RE.finditer(code):
        open_paren = m.end() - 1
        depth, i = 0, open_paren
        while i < len(code):
            depth += (code[i] == "(") - (code[i] == ")")
            i += 1
            if depth == 0:
                break
        brace = re.match(r"[^{=\n]*(?::[^{=\n]*)?\s*\{", code[i:])
        if not brace:
            continue
        start = i + brace.end() - 1
        depth, j = 0, start
        while j < len(code):
            depth += (code[j] == "{") - (code[j] == "}")
            j += 1
            if depth == 0:
                break
        found.append((m.group("name"), start, j))
    return found


def check_file(rel: str, text: str) -> list[str]:
    code = strip_noncode(text)
    problems = []
    for name, start, end in function_bodies(code):
        body = code[start:end]
        call = CALL_RE.search(body)
        if not call or not WRITE_RE.search(body, call.end()) or GUARD_RE.search(body):
            continue
        line = code.count("\n", 0, start) + 1
        problems.append(
            f"{rel}:{line}: {name}() writes UI state after a server call without checking the session, "
            "transport, or sync generation (capture `host.sessionGeneration` and check `host.isCurrentSession(...)`, "
            "`currentTransportGeneration()`, or `currentSyncMutationGeneration()` after the call)"
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = repo_root()
    files, explicit = gate_files(args, (".kt",))
    files = [f for f in files if f.startswith(DATA_PREFIX)]
    if not explicit:
        fail_if_empty(files, "android-generation")
    problems: list[str] = []
    for rel in files:
        problems.extend(check_file(rel, (root / rel).read_text(encoding="utf-8", errors="replace")))
    return report(
        "android-generation",
        problems,
        len(files),
        "Capture and re-check the session, transport, or sync generation after each suspend call before writing state.",
    )


if __name__ == "__main__":
    sys.exit(main())
