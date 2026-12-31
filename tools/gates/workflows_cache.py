# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Cache rules for tools/gates/workflows.py.

Pull request runs share the repository's 10 GB GitHub Actions cache budget with `main`.
Plain `actions/cache` (and ungated `actions/cache/save`) on large dependency directories writes
entries from every pull request ref and evicts `main` caches (such as compiler ccache).
Use `actions/cache/restore` on every run and gate `actions/cache/save` on pushes to `main`.
"""

import re
from collections.abc import Callable

LARGE_CACHE_PATH = re.compile(
    r"(?:^|[\s/\\~'\"])(?:"
    r"\.cache/(?:pip|pre-commit|go-build|ccache)(?:[/\\'\"]|$|\s)"
    r"|\.gradle(?:[/\\'\"]|$|\s)"
    r"|\.m2(?:[/\\'\"]|$|\s)"
    r"|Library/Caches/org\.swift\.swiftpm(?:[/\\'\"]|$|\s)"
    r"|go/pkg/mod(?:[/\\'\"]|$|\s)"
    r"|work/(?:go|pdfium)(?:[/\\'\"]|$|\s)"
    r"|ccache(?:[/\\'\"]|$|\s)"
    r")",
    re.IGNORECASE,
)

CACHE_PLAIN_USE = re.compile(r"(?:^|[\s{,-])['\"]?uses['\"]?\s*:\s*['\"]?actions/cache@", re.IGNORECASE)
CACHE_ANY_USE = re.compile(
    r"(?:^|[\s{,-])['\"]?uses['\"]?\s*:\s*['\"]?actions/cache(?:/(?:restore|save))?@", re.IGNORECASE
)
CACHE_SAVE_USE = re.compile(r"(?:^|[\s{,-])['\"]?uses['\"]?\s*:\s*['\"]?actions/cache/save@", re.IGNORECASE)
CACHE_PLAIN_REF = re.compile(r"^actions/cache@", re.IGNORECASE)
CACHE_ANY_REF = re.compile(r"^actions/cache(?:/(?:restore|save))?@", re.IGNORECASE)
CACHE_SAVE_REF = re.compile(r"^actions/cache/save@", re.IGNORECASE)
RELEASE_COMPILER_CACHE = re.compile(
    r"CMAKE_[A-Z0-9_]*COMPILER_LAUNCHER\s*[:=]\s*['\"]?[^\n#]*(?:ccache|sccache)\b",
    re.IGNORECASE,
)

LIST_ITEM = re.compile(r"^(\s*)-(?:\s|$)")
PATH_KEY = re.compile(r"^(\s*(?:-\s+)?)['\"]?path['\"]?\s*:\s*(.*)$")
IF_KEY = re.compile(r"^(\s*(?:-\s+)?)['\"]?if['\"]?\s*:\s*(.*)$")
FLOW_PATH = re.compile(r"[{,]\s*['\"]?path['\"]?\s*:\s*([^,}]+)")
FLOW_IF = re.compile(r"[{,]\s*['\"]?if['\"]?\s*:\s*(.+?)(?:,\s*['\"]?[a-zA-Z_-]+['\"]?\s*:|\}\s*$|$)")

MAIN_PUSH_EVENT = re.compile(r"\bgithub\.event_name\s*==\s*['\"]push['\"]")
MAIN_REF = re.compile(r"\bgithub\.ref\s*==\s*['\"]refs/heads/main['\"]")

MSG_PLAIN_CACHE = (
    "plain `actions/cache` on a large dependency cache path; use `actions/cache/restore` "
    "and a main-only `actions/cache/save` so pull requests do not evict main caches"
)
MSG_UNSAFE_CACHE_SAVE = (
    "`actions/cache/save` on a large dependency cache path must be gated on "
    "`github.event_name == 'push'` and `github.ref == 'refs/heads/main'`"
)
MSG_RELEASE_CACHE = (
    "release workflows must not restore or save GitHub Actions caches or enable ccache/sccache "
    "(prevents test-CI cache poisoning of signed release binaries)"
)


def is_release_workflow(name: str) -> bool:
    """Whether `name` is a release workflow where all build/action caching is forbidden."""
    base = name.rsplit("/", 1)[-1].lower()
    return base.startswith("release") and base.endswith((".yml", ".yaml"))


def is_large_cache_path(path_text: str) -> bool:
    """Whether `path_text` names a large dependency or compiler cache directory."""
    return bool(LARGE_CACHE_PATH.search(path_text))


def is_main_push_guard(expr: str) -> bool:
    """Whether a step `if:` expression restricts saving to pushes on `refs/heads/main`."""
    return bool(MAIN_PUSH_EVENT.search(expr)) and bool(MAIN_REF.search(expr)) and "||" not in expr


def _extract_field(block: list[tuple[int, str]], key_re: re.Pattern[str], flow_re: re.Pattern[str]) -> str:
    for pos, (_, line) in enumerate(block):
        if match := key_re.match(line):
            key_indent = len(match.group(1))
            parts = [match.group(2)]
            for _, sub in block[pos + 1 :]:
                if not sub.strip():
                    continue
                if len(sub) - len(sub.lstrip()) > key_indent:
                    parts.append(sub)
                    continue
                break
            return "\n".join(parts)
        if match := flow_re.search(line):
            return match.group(1)
    return ""


def _iter_list_blocks(
    lines: list[str], in_run: set[int], strip_comment: Callable[[str], str]
) -> list[list[tuple[int, str]]]:
    blocks: list[list[tuple[int, str]]] = []
    i = 0
    n = len(lines)
    while i < n:
        if i in in_run:
            i += 1
            continue
        clean = strip_comment(lines[i])
        match = LIST_ITEM.match(clean)
        if not match:
            i += 1
            continue
        dash_indent = len(match.group(1))
        block: list[tuple[int, str]] = [(i, clean)]
        i += 1
        while i < n:
            if i in in_run:
                i += 1
                continue
            sub = strip_comment(lines[i])
            if not sub.strip():
                i += 1
                continue
            if len(sub) - len(sub.lstrip()) > dash_indent:
                block.append((i, sub))
                i += 1
                continue
            break
        blocks.append(block)
    return blocks


def _find_cache_use(block: list[tuple[int, str]]) -> tuple[str, int] | None:
    for idx, line in block:
        if CACHE_PLAIN_USE.search(line):
            return "plain", idx + 1
        if CACHE_SAVE_USE.search(line):
            return "save", idx + 1
    return None


def check_text(
    name: str, lines: list[str], in_run: set[int], strip_comment: Callable[[str], str]
) -> list[tuple[str, str]]:
    """Check raw workflow lines for cache rules (release cache ban, plain cache, ungated save)."""
    problems: list[tuple[str, str]] = []
    if is_release_workflow(name):
        for idx, raw in enumerate(lines):
            clean = strip_comment(raw) if idx not in in_run else raw
            if (idx not in in_run and CACHE_ANY_USE.search(clean)) or RELEASE_COMPILER_CACHE.search(clean):
                problems.append(("release-cache", f"{name}:{idx + 1}: {MSG_RELEASE_CACHE}"))
    for block in _iter_list_blocks(lines, in_run, strip_comment):
        found = _find_cache_use(block)
        if found is None:
            continue
        kind, line_no = found
        path_text = _extract_field(block, PATH_KEY, FLOW_PATH)
        if not is_large_cache_path(path_text):
            continue
        if kind == "plain":
            problems.append(("large-cache", f"{name}:{line_no}: {MSG_PLAIN_CACHE}"))
        else:
            if_text = _extract_field(block, IF_KEY, FLOW_IF)
            if not is_main_push_guard(if_text):
                problems.append(("large-cache-save", f"{name}:{line_no}: {MSG_UNSAFE_CACHE_SAVE}"))
    return problems


def check_yaml_step(name: str, step: dict[object, object], problems: list[tuple[str, str]]) -> None:
    """Check a parsed YAML step dict for cache rules (release cache ban, plain cache, ungated save)."""
    uses_val = step.get("uses")
    if not isinstance(uses_val, str):
        return
    ref = uses_val.strip()
    if is_release_workflow(name) and CACHE_ANY_REF.match(ref):
        problems.append(("release-cache", f"{name}: {MSG_RELEASE_CACHE}"))
        return
    is_plain = bool(CACHE_PLAIN_REF.match(ref))
    is_save = bool(CACHE_SAVE_REF.match(ref))
    if not is_plain and not is_save:
        return
    with_val = step.get("with")
    raw_path = with_val.get("path") if isinstance(with_val, dict) else ""
    if isinstance(raw_path, list):
        path_text = "\n".join(str(x) for x in raw_path)
    elif isinstance(raw_path, str):
        path_text = raw_path
    else:
        path_text = ""
    if not is_large_cache_path(path_text):
        return
    if is_plain:
        problems.append(("large-cache", f"{name}: {MSG_PLAIN_CACHE}"))
        return
    if_val = step.get("if")
    if not isinstance(if_val, str) or not is_main_push_guard(if_val):
        problems.append(("large-cache-save", f"{name}: {MSG_UNSAFE_CACHE_SAVE}"))
