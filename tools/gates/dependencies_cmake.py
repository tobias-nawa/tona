# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""CMake parser for tools/gates/dependencies.py: FetchContent_Declare and ExternalProject_Add pinning, and test
targets that exist only when a local file does (#1585)."""

import re
from dataclasses import dataclass, field

SHA40 = re.compile(r"^[0-9a-f]{40}$")
CMAKE_CALL = re.compile(r"\b(?:FetchContent_Declare|ExternalProject_Add)\s*\(", re.IGNORECASE)
ANY_CALL = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
EXISTS_PATH = re.compile(r"(NOT\s+)?\bEXISTS\s+(\S+)")
TEST_TARGET_COMMANDS = ("tona_unit_test", "add_executable")


def _cmake_bracket_close(text: str, pos: int) -> tuple[int, str] | None:
    """If `text[pos:]` opens a CMake bracket `[=*[`, return `(body_start, closing_delimiter)`."""
    n = len(text)
    if pos >= n or text[pos] != "[":
        return None
    k = pos + 1
    while k < n and text[k] == "=":
        k += 1
    if k < n and text[k] == "[":
        return k + 1, "]" + ("=" * (k - pos - 1)) + "]"
    return None


def _scan_cmake_quoted(text: str, start: int) -> int:
    """Return index just after closing `"` of a CMake quoted string starting at `start`."""
    i = start + 1
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == '"':
            return i + 1
        i += 1
    return n


def _skip_cmake_comment(text: str, pos: int) -> tuple[int, str]:
    """Skip a CMake bracket comment (`#[=*[...]=*]`) or line comment (`#...`) starting at `pos`."""
    n = len(text)
    if bracket := _cmake_bracket_close(text, pos + 1):
        body_start, closing = bracket
        end = text.find(closing, body_start)
        return (n, "") if end == -1 else (end + len(closing), " ")
    nl = text.find("\n", pos)
    return (n, "") if nl == -1 else (nl, "")


def _strip_cmake_comments(text: str) -> str:
    """Strip CMake bracket and line comments outside double-quoted strings and bracket arguments."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            end = _scan_cmake_quoted(text, i)
            out.append(text[i:end])
            i = end
        elif ch == "[" and (bracket := _cmake_bracket_close(text, i)):
            body_start, closing = bracket
            end = text.find(closing, body_start)
            stop = n if end == -1 else end + len(closing)
            out.append(text[i:stop])
            i = stop
        elif ch == "#":
            i, replacement = _skip_cmake_comment(text, i)
            if replacement:
                out.append(replacement)
        elif ch == "\\" and i + 1 < n:
            out.append(text[i : i + 2])
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _scan_cmake_paren(text: str, open_idx: int) -> int:
    """Return index of matching ')' for '(' at open_idx, skipping quoted strings, bracket args, and nested parens."""
    depth = 1
    i = open_idx + 1
    n = len(text)
    while i < n and depth > 0:
        ch = text[i]
        if ch == '"':
            i = _scan_cmake_quoted(text, i)
            continue
        if ch == "[" and (bracket := _cmake_bracket_close(text, i)):
            body_start, closing = bracket
            end = text.find(closing, body_start)
            i = n if end == -1 else end + len(closing)
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return n


@dataclass
class _IfFrame:
    """One open `if()`: the files its condition needs (not negated) and where its block lies in the text."""

    paths: list[str]
    start: int
    end: int = 0


@dataclass
class _Target:
    line: int
    command: str
    target: str
    frames: list[tuple[_IfFrame, list[str]]] = field(default_factory=list)  # the frame and its paths at the target


def _exists_paths(condition: str) -> list[str]:
    return [m.group(2) for m in EXISTS_PATH.finditer(condition) if not m.group(1)]


def _scan_if_blocks(cleaned: str) -> tuple[list[_Target], list[_IfFrame]]:
    """Every test target command inside an `if()` that tests EXISTS, and all frames with their block span."""
    stack: list[_IfFrame] = []
    frames: list[_IfFrame] = []
    targets: list[_Target] = []
    pos = 0
    while match := ANY_CALL.search(cleaned, pos):
        close = _scan_cmake_paren(cleaned, match.end() - 1)
        command, args, pos = match.group(1).lower(), cleaned[match.end() : close], close + 1
        if command == "if":
            stack.append(_IfFrame(_exists_paths(args), match.start()))
            frames.append(stack[-1])
        elif command in ("elseif", "else") and stack:
            stack[-1].paths = _exists_paths(args) if command == "elseif" else []
        elif command == "endif" and stack:
            stack.pop().end = pos
        elif command in TEST_TARGET_COMMANDS and any(f.paths for f in stack):
            line = cleaned.count("\n", 0, match.start()) + 1
            targets.append(
                _Target(line, command, (args.split() or ["?"])[0], [(f, list(f.paths)) for f in stack if f.paths])
            )
    for frame in stack:
        frame.end = len(cleaned)
    return targets, frames


def _links_path(cleaned: str, frame: _IfFrame, path: str) -> bool:
    """The block links the file itself (a prebuilt library): the target cannot be built without it."""
    for call in re.finditer(r"target_link_libraries\s*\(", cleaned[frame.start : frame.end]):
        begin = frame.start + call.end() - 1
        if path in cleaned[begin : _scan_cmake_paren(cleaned, begin)]:
            return True
    return False


def conditional_test_problems(name: str, cleaned: str) -> list[str]:
    """A test target defined only when a local file exists is never compiled or linted in CI (no model files there).
    Build it always and let the test skip (`SKIP_RETURN_CODE 77`)."""
    problems = []
    targets, _ = _scan_if_blocks(cleaned)
    for target in targets:
        missing = [p for f, paths in target.frames for p in paths if not _links_path(cleaned, f, p)]
        if missing:
            problems.append(
                f"{name}:{target.line}: `{target.command}({target.target})` is built only when `{missing[0]}` exists, "
                "so CI never compiles or lints it; build it always and skip the test with SKIP_RETURN_CODE 77"
            )
    return problems


def cmake_file(name: str, text: str) -> tuple[list[str], list[str]]:
    names, problems = [], []
    cleaned = _strip_cmake_comments(text)
    problems += conditional_test_problems(name, cleaned)
    for match in CMAKE_CALL.finditer(cleaned):
        open_idx = match.end() - 1
        close_idx = _scan_cmake_paren(cleaned, open_idx)
        inner = cleaned[open_idx + 1 : close_idx].strip()
        if not inner:
            continue
        parts = inner.split(None, 1)
        project = parts[0].strip('"')
        body = parts[1] if len(parts) > 1 else ""
        names.append(project)
        has_git_repo = re.search(r"\bGIT_REPOSITORY\b", body) is not None
        has_url = re.search(r"\bURL\b", body) is not None
        tags = [t.strip('"') for t in re.findall(r"\bGIT_TAG\s+(\S+)", body)]
        has_valid_git_tag = bool(tags) and all(SHA40.match(t) for t in tags)
        has_pinned_git = has_git_repo and has_valid_git_tag
        has_hash = re.search(r"\bURL_HASH\s+SHA256=[0-9a-fA-F]{64}\b", body) is not None
        bad_git = (bool(tags) or has_git_repo) and not has_valid_git_tag
        bad_url = has_url and not has_hash
        if bad_git or bad_url or (not has_pinned_git and not has_hash):
            problems.append(f"{name}: `{project}` needs `GIT_TAG <full commit SHA>` or `URL_HASH SHA256=...`")
    return names, problems
