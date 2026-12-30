# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""iOS view-model gate: no state write after a network await without a generation check.

An async function in mobile/ios/Sources/TonaApp/State/ that awaits a network call (`client.<call>`, any variable typed
`TonaClientProtocol` or `TonaHTTPClient`, or the offline store) and then assigns a `@Published` property must check a
generation between the await and the first write. A check is a comparison with a `...Generation` or `...Gen` value, or
a call to a `-> Bool` function of the same type (extensions in the directory included) whose body holds such a
comparison, directly or through other such functions. Without it, a response that arrives after sign-out, a client
swap, a chat switch, or an eviction is written back into state that no longer matches the request.

The rule is line-oriented on purpose: it flags only the first write after each await, so a function with several
awaits needs a check after every one of them. A check before the await does not count.
"""

import re
import sys
from pathlib import Path
from typing import NamedTuple

import ios_alert_lock
from common import fail_if_empty, report, tracked_files
from generation_common import call_pattern, close_over_calls
from ios_privacy import _strip_swift_comments_and_strings

STATE_DIR = "mobile/ios/Sources/TonaApp/State/"

PUBLISHED_RE = re.compile(r"@Published\s+(?:public\s+|internal\s+|private\(set\)\s+)*var\s+(\w+)")
FUNC_RE = re.compile(r"^\s*(?:@\w+\s+)*(?:(?:public|internal|private|fileprivate|static|final)\s+)*func\s+(\w+)")
TYPE_RE = re.compile(
    r"^\s*(?:(?:public|internal|private|fileprivate|final|open)\s+)*(?:class|struct|actor|enum|extension)\s+(\w+)"
)
CLIENT_TYPE = r"(?:any\s+)?(?:TonaClientProtocol|TonaHTTPClient)"
CLIENT_NAME_RE = re.compile(
    rf"(\w+)\s*\??\s*:\s*{CLIENT_TYPE}\b|(?:let|var)\s+(\w+)\s*=\s*(?:TonaHTTPClient\(|[^\n]*\bas\??\s+TonaHTTPClient\b)"
)
# The offline store is an actor with a sync mutation generation, so awaiting it is a suspension point too.
STORE_NAME = "offlineStore"
GEN = r"\w*(?:[Gg]eneration|Gen)"
CHECK_RE = re.compile(rf"\b{GEN}\b\s*[=!]=|[=!]=\s*(?:self\.)?{GEN}\b|\bgen\b\s*[=!]=|[=!]=\s*gen\b")


class Func(NamedTuple):
    name: str
    start: int
    end: int
    boolean: bool
    owner: str


def _block_end(lines: list[str], i: int) -> tuple[int, int]:
    """(line of the opening brace, line of the matching closing brace) of the declaration starting at line i."""
    depth, opened, j = 0, -1, i
    while j < len(lines):
        depth += lines[j].count("{") - lines[j].count("}")
        if opened < 0 and "{" in lines[j]:
            opened = j
        if opened >= 0 and depth <= 0:
            break
        j += 1
    return max(opened, i), min(j, len(lines) - 1)


def _functions(lines: list[str]) -> list[Func]:
    """Each func with its line range, whether it returns Bool, and the innermost type declaration around it."""
    spans = [(m.group(1), i, _block_end(lines, i)[1]) for i, ln in enumerate(lines) if (m := TYPE_RE.match(ln))]
    funcs: list[Func] = []
    for i, line in enumerate(lines):
        m = FUNC_RE.match(line)
        if not m:
            continue
        opened, end = _block_end(lines, i)
        header = "\n".join(lines[i : opened + 1])
        around = [s for s in spans if s[1] < i <= s[2]]
        owner = min(around, key=lambda s: s[2] - s[1])[0] if around else ""
        funcs.append(Func(m.group(1), i, end, "-> Bool" in header, owner))
    return funcs


def _write_re(names: set[str]) -> re.Pattern[str]:
    alt = "|".join(sorted(map(re.escape, names)))
    return re.compile(
        rf"(?:^|\{{)\s*(?:self[?!]?\.)?(?:{alt})(?:\[[^\]]*\])?\s*(?:=|\+=|\.(?:append|insert|removeAll|remove)\b)[^=]"
    )


def _network_re(clients: set[str]) -> re.Pattern[str]:
    alt = "|".join(sorted(map(re.escape, clients | {"client"})))
    # A store call whose result is bound feeds the write that follows; one that discards it (an evict or reset that
    # carries its own expected generation) leaves nothing stale to write back.
    return re.compile(
        rf"\bawait\s+(?:\w+[?!]?\.)*(?:{alt})\b[?!]?\.\w+|(?:=|^\s*(?:\}}\s*else\s+)?(?:if|guard|while)\b[^\n]*)\s*(?:try[?!]?\s+)?await\s+(?:\w+[?!]?\.)*{STORE_NAME}\b"
    )


def _helpers(parsed: dict[str, tuple[list[str], list[Func]]]) -> dict[str, set[str]]:
    """Per owning type: the Bool functions that check a generation, directly or through each other."""
    bodies: dict[str, dict[str, str]] = {}
    for lines, funcs in parsed.values():
        for f in funcs:
            if f.boolean:
                bodies.setdefault(f.owner, {})[f.name] = bodies.get(f.owner, {}).get(f.name, "") + "\n".join(
                    lines[f.start : f.end + 1]
                )
    return {
        owner: close_over_calls(fns, {n for n, body in fns.items() if CHECK_RE.search(body)})
        for owner, fns in bodies.items()
    }


EXIT_RE = re.compile(r"^\s*(?:return|throw|continue|break)\b")


def _protected_depth(lines: list[str], k: int, depth: int) -> int:
    """Block depth up to which the check on line k protects later writes.

    `guard ... else { return }` and `if stale { return }` leave the rest of the enclosing block protected; a check
    that only opens a block (`if gen == x { ... }`) protects that block alone, so a write after its closing brace
    still needs a check of its own.
    """
    net = lines[k].count("{") - lines[k].count("}")
    if net <= 0 or re.match(r"\s*guard\b", lines[k]):
        return depth
    follow = next((ln for ln in lines[k + 1 :] if ln.strip()), "")
    return depth if EXIT_RE.match(follow) else depth + net


class Await:
    """A suspension point that no check covers yet; `covered` is the block depth a check on it protects."""

    def __init__(self, line: int, depth: int) -> None:
        self.line, self.depth, self.covered = line, depth, -1


def _expire(pending: list[Await], depth: int) -> list[Await]:
    """Drop awaits whose own block closed after a check, and uncover awaits whose check sat in a closed block."""
    kept = []
    for a in pending:
        if a.covered >= 0 and depth < a.covered:
            if depth < a.depth:
                continue
            a.covered = -1
        kept.append(a)
    return kept


def _message(rel: str, write_line: int, func: str, await_line: int) -> str:
    return (
        f"{rel}:{write_line + 1}: `{func}` writes state after the network await at line {await_line + 1}"
        " without a generation check"
    )


def _cover(pending: list[Await], level: int) -> None:
    for a in pending:
        a.covered = level if a.covered < 0 else min(a.covered, level)


def _scan(rel: str, lines: list[str], f: Func, ctx: tuple[re.Pattern[str], re.Pattern[str], set[str]]) -> list[str]:
    write, network, helpers = ctx
    helper_call = call_pattern(helpers)
    problems: list[str] = []
    pending: list[Await] = []
    depth = 0
    for k in range(f.start, f.end + 1):
        line = lines[k]
        lead = len(re.match(r"^\s*(\}*)", line).group(1))
        depth -= lead
        pending = _expire(pending, depth)
        if network.search(line):
            pending.append(Await(k, depth))
        is_check = bool(CHECK_RE.search(line) or (helper_call and helper_call.search(line)))
        open_awaits = [a for a in pending if a.covered < 0 and a.line < k]
        if pending and is_check:
            _cover(pending, _protected_depth(lines, k, depth))
        elif open_awaits and write.search(line):
            problems.append(_message(rel, k, f.name, open_awaits[0].line))
            pending = [a for a in pending if a not in open_awaits]
        depth += line.count("{") - line.count("}") + lead
    return problems


def check_texts(texts: dict[str, str]) -> list[str]:
    """Violations in the given Swift sources, which stand for one State directory."""
    published = {m for t in texts.values() for m in PUBLISHED_RE.findall(t)}
    if not published:
        return []
    stripped = {rel: _strip_swift_comments_and_strings(t) for rel, t in texts.items()}
    clients = {n for t in stripped.values() for g in CLIENT_NAME_RE.findall(t) for n in g if n}
    parsed = {}
    for rel, t in stripped.items():
        lines = t.split("\n")
        parsed[rel] = (lines, _functions(lines))
    by_owner = _helpers(parsed)
    write, network = _write_re(published), _network_re(clients)
    problems: list[str] = []
    for rel, (lines, funcs) in parsed.items():
        for f in funcs:
            problems.extend(_scan(rel, lines, f, (write, network, by_owner.get(f.owner, set()))))
    return problems


def main() -> int:
    # The root-view lock check runs with this gate so one hook covers both iOS state rules.
    alert_lock = ios_alert_lock.main()
    return max(alert_lock, state_generation())


def state_generation() -> int:
    files = [f for f in tracked_files((".swift",)) if f.startswith(STATE_DIR)]
    fail_if_empty(files, "ios-state-generation")
    texts = {f: Path(f).read_text(encoding="utf-8") for f in files}
    return report(
        "ios-state-generation",
        check_texts(texts),
        len(files),
        "after every network await, compare a captured generation (`sessionGeneration == gen`, "
        "`selectionGeneration == gen`) or call a `-> Bool` helper that does (such as `isSearchCurrent(...)` or "
        "`isCurrentSelection(...)`) before writing @Published state",
    )


if __name__ == "__main__":
    sys.exit(main())
