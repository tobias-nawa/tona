# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Android generation gate: coroutines that write UI state after a server call must check a generation.

Usage: android_generation.py [FILE...]  (no arguments: all tracked Kotlin files under mobile/android/.../data/)

A function in `data/` that makes a server call (`<client>.<call>(` on any `TonaClient` variable or `host.client`, or
`suspendRunCatching`) and afterwards writes `state.update` / `state.value =` must consult a guard between the call and
the write: the session (`isCurrent(`, `isCurrentSession(`, `sessionGeneration`, `sessionTransitionGen`), the transport
(`currentTransportGeneration(`) or the sync mutation generation (`currentSyncMutationGeneration(`,
`expectedGeneration`), or call a function that does (a `Boolean` function or expression-bodied predicate in `data/`
whose body holds a guard, directly or through other such functions). Capturing a generation
(`val g = x.sessionGeneration`) is not a check. Without a guard, a response that arrives after sign-out, re-pairing,
or a sync eviction is written back over newer state. Comments and string literals are ignored.
"""

import re
import sys
from typing import NamedTuple

from common import fail_if_empty, gate_files, repo_root, report, tracked_files
from generation_common import call_pattern, close_over_calls

DATA_PREFIX = "mobile/android/app/src/main/java/dev/tona/mobile/data/"

SUSPEND_RE = re.compile(r"\bsuspendRunCatching\b|\bhost\s*\.\s*client\s*(?:\?|!!)?\s*\.\s*\w+\s*\(")
CLIENT_DECL_RE = re.compile(
    r"\b(\w+)\s*:\s*TonaClient\b|\b(?:val|var)\s+(\w+)\s*=\s*(?:host\s*\.\s*)?client\b(?!\s*[.(])"
)
BASE_CLIENT = "activeClient"
WRITE_RE = re.compile(r"\bstate\s*\.\s*update\b|\bstate\s*\.\s*value\s*=(?!=)")
GUARD_RE = re.compile(
    r"\bisCurrent\s*\(|\bisCurrentSession\b|\bsessionGeneration\b|\bsessionTransitionGen\b"
    r"|\bcurrentTransportGeneration\s*\(|\bcurrentSyncMutationGeneration\s*\(|\bexpectedGeneration\b"
)
# `val gen = host.sessionGeneration` reads a generation without comparing it.
CAPTURE_RE = re.compile(r"^\s*(?:val|var)\s+\w+\s*(?::\s*[\w<>?]+)?\s*=\s*[\w.?]+(?:\(\))?\s*$")
FUN_RE = re.compile(r"\bfun\s+(?:<[^>]*>\s*)?(?:[\w.<>?, ]+\.)?(?P<name>\w+)\s*\(")
TRAILING_RE = re.compile(r"(?:\|\||&&|\?:|[-+*/=,.])$")
CONTINUATION_RE = re.compile(r"\s*(?:\|\||&&|\?:|\?\.|\.|[-+*/]\s)")


class Fun(NamedTuple):
    name: str
    start: int
    end: int
    predicate: bool  # declared Boolean, or expression-bodied without a declared type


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


def _paren_end(code: str, open_paren: int) -> int:
    depth, i = 0, open_paren
    while i < len(code):
        depth += (code[i] == "(") - (code[i] == ")")
        i += 1
        if depth == 0:
            break
    return i


def _brace_end(code: str, start: int) -> int:
    depth, j = 0, start
    while j < len(code):
        depth += (code[j] == "{") - (code[j] == "}")
        j += 1
        if depth == 0:
            break
    return j


def _expression_end(code: str, i: int) -> int:
    """End of an expression body: the first newline outside brackets that no operator continues."""
    depth, n = 0, len(code)
    while i < n:
        ch = code[i]
        depth += (ch in "([{") - (ch in ")]}")
        if ch == "\n" and depth <= 0:
            nxt_end = code.find("\n", i + 1)
            nxt = code[i + 1 : n if nxt_end < 0 else nxt_end]
            current = code[code.rfind("\n", 0, i) + 1 : i].rstrip()
            if not (CONTINUATION_RE.match(nxt) or TRAILING_RE.search(current)):
                return i
        i += 1
    return n


def function_bodies(code: str) -> list[Fun]:
    """Each `fun` with a braced or expression body, as character offsets of that body."""
    found = []
    for m in FUN_RE.finditer(code):
        i = _paren_end(code, m.end() - 1)
        block = re.match(r"\s*(?::\s*(?P<ret>[^{=\n]*?))?\s*\{", code[i:])
        if block:
            start = i + block.end() - 1
            found.append(Fun(m.group("name"), start, _brace_end(code, start), (block.group("ret") or "") == "Boolean"))
            continue
        expr = re.match(r"\s*(?::\s*(?P<ret>[^{=\n]+?))?\s*=(?!=)", code[i:])
        if expr:
            start = i + expr.end()
            ret = expr.group("ret")
            found.append(Fun(m.group("name"), start, _expression_end(code, start), ret is None or ret == "Boolean"))
    return found


EXIT_RE = re.compile(r"\s*(?:return|throw|continue|break)\b")


def is_guard_at(code: str, pos: int) -> bool:
    """A guard token counts unless its statement only reads a generation into a variable."""
    begin = max(code.rfind("\n", 0, pos), code.rfind(";", 0, pos)) + 1
    stops = [i for i in (code.find("\n", pos), code.find(";", pos)) if i >= 0]
    end = min(stops) if stops else len(code)
    return not CAPTURE_RE.match(code[begin:end])


def discover_helpers(sources: dict[str, str]) -> set[str]:
    """Names of predicates that hold a guard, directly or through other predicates (any file of `sources`)."""
    bodies: dict[str, str] = {}
    for text in sources.values():
        code = strip_noncode(text)
        for f in function_bodies(code):
            body = code[f.start : f.end]
            if f.predicate and not WRITE_RE.search(body):
                bodies[f.name] = bodies.get(f.name, "") + "\n" + body
    direct = {n for n, b in bodies.items() if any(is_guard_at(b, m.start()) for m in GUARD_RE.finditer(b))}
    return close_over_calls(bodies, direct)


def client_re(code: str) -> re.Pattern[str]:
    """Calls on `activeClient` and on every variable of this file declared as, or taken from, the client."""
    names = {BASE_CLIENT} | {n for g in CLIENT_DECL_RE.findall(code) for n in g if n}
    alt = "|".join(sorted(map(re.escape, names)))
    return re.compile(rf"\b(?:{alt})\s*(?:\?|!!)?\s*\.\s*\w+\s*\(")


def _guard_scope(body: str, pos: int, depth: int) -> int:
    """Block depth up to which a guard at `pos` protects writes (`depth` for exits, `depth + 1` for `if { ... }`)."""
    head = body.rfind("if", 0, pos)
    if head < 0 or body.rfind("\n", 0, pos) > head or body.rfind(";", 0, pos) > head:
        return depth
    op = body.find("(", head, pos + 1)
    if op < 0 or not re.fullmatch(r"\s*", body[head + 2 : op]):
        return depth
    cp = _paren_end(body, op)
    if cp <= pos:
        return depth
    rest = body[cp:].lstrip()
    if rest.startswith("{"):
        open_idx = body.find("{", cp)
        close_idx = _brace_end(body, open_idx)
        return depth if EXIT_RE.match(body[open_idx + 1 : max(open_idx + 1, close_idx - 1)]) else depth + 1
    return depth


def _events(code: str, body: str, start: int, helpers: set[str]) -> list[tuple[int, str]]:
    events = [(m.start(), "call") for m in client_re(code).finditer(body)]
    events += [(m.start(), "call") for m in SUSPEND_RE.finditer(body)]
    guards = [m.start() for m in GUARD_RE.finditer(body)]
    pattern = call_pattern(helpers)
    guards += [m.start() for m in pattern.finditer(body)] if pattern else []
    events += [(g, "guard") for g in guards if is_guard_at(code, start + g)]
    events += [(m.start(), "write") for m in WRITE_RE.finditer(body)]
    events += [(i, ch) for i, ch in enumerate(body) if ch in "{}"]
    return sorted(events, key=lambda e: (e[0], 0 if e[1] == "}" else 1))


def _close_scope(pending: list[tuple[int, int]], depth: int) -> list[tuple[int, int]]:
    return [(cd, -1 if cov >= 0 and depth < cov else cov) for cd, cov in pending if not (cov >= 0 and depth < cd)]


def _has_unguarded_write(code: str, body: str, start: int, helpers: set[str]) -> bool:
    pending: list[tuple[int, int]] = []  # (call_depth, covered_depth or -1)
    depth = 0
    for pos, kind in _events(code, body, start, helpers):
        if kind == "{":
            depth += 1
        elif kind == "}":
            depth = max(0, depth - 1)
            pending = _close_scope(pending, depth)
        elif kind == "call":
            pending.append((depth, -1))
        elif kind == "guard" and pending:
            level = _guard_scope(body, pos, depth)
            pending = [(cd, level if cov < 0 else min(cov, level)) for cd, cov in pending]
        elif kind == "write" and any(cov < 0 for _, cov in pending):
            return True
    return False


def check_file(rel: str, text: str, helpers: set[str] | None = None) -> list[str]:
    code = strip_noncode(text)
    helpers = discover_helpers({rel: text}) if helpers is None else helpers
    problems = []
    for f in function_bodies(code):
        if _has_unguarded_write(code, code[f.start : f.end], f.start, helpers):
            line = code.count("\n", 0, f.start) + 1
            problems.append(
                f"{rel}:{line}: {f.name}() writes UI state after a server call without checking the session, "
                "transport, or sync generation between the call and the write (compare `host.sessionGeneration` "
                "with `host.isCurrentSession(...)`, `currentTransportGeneration()`, or "
                "`currentSyncMutationGeneration()`, or call a Boolean helper that does)"
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = repo_root()
    files, explicit = gate_files(args, (".kt",))
    files = [f for f in files if f.startswith(DATA_PREFIX)]
    if not explicit:
        fail_if_empty(files, "android-generation")
    # Helpers come from every data file, also when pre-commit hands over only the changed ones.
    sources = {
        f: (root / f).read_text(encoding="utf-8", errors="replace")
        for f in tracked_files((".kt",))
        if f.startswith(DATA_PREFIX)
    }
    helpers = discover_helpers(sources)
    problems: list[str] = []
    for rel in files:
        problems.extend(check_file(rel, (root / rel).read_text(encoding="utf-8", errors="replace"), helpers))
    return report(
        "android-generation",
        problems,
        len(files),
        "Capture and re-check the session, transport, or sync generation after each suspend call before writing state.",
    )


if __name__ == "__main__":
    sys.exit(main())
