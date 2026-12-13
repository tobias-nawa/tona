# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""CMake dependency parser for tools/gates/dependencies.py (FetchContent_Declare and ExternalProject_Add)."""

import re

SHA40 = re.compile(r"^[0-9a-f]{40}$")
CMAKE_CALL = re.compile(r"\b(?:FetchContent_Declare|ExternalProject_Add)\s*\(", re.IGNORECASE)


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


def cmake_file(name: str, text: str) -> tuple[list[str], list[str]]:
    names, problems = [], []
    cleaned = _strip_cmake_comments(text)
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
