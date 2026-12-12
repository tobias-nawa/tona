# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Pip requirement file parser for tools/gates/dependencies.py."""

import re
import shlex

REQUIREMENT = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*([=<>!~]=?[^\s\\;]*)?")
PIP_COMMENT = re.compile(r"(?:^|\s)#.*$")
PIP_HASH_VALUE = re.compile(r"^sha256:[0-9a-f]{64}$")
PIP_BOOL_FLAGS = frozenset({"--require-hashes", "--prefer-binary", "--no-index"})
PIP_VALUE_FLAGS = frozenset({"--only-binary", "--no-binary"})
# AMD ROCm wheels are not on PyPI; every package in this lockfile is still SHA-256 pinned.
ALLOWED_PIP_INDEX_URLS = {"toolchain/rocm-10.1.lock": "https://stable.repo.amd.com/rocm/whl-next/"}


def _join_pip_lines(text: str) -> list[str]:
    """Join continuation lines like pip's join_lines: comment lines never continue."""
    logical: list[str] = []
    buf: list[str] = []
    for raw in text.splitlines():
        is_comment = raw.lstrip().startswith("#")
        if is_comment or not raw.endswith("\\"):
            piece = f" {raw}" if is_comment else raw
            if buf:
                buf.append(piece)
                logical.append("".join(buf))
                buf = []
            else:
                logical.append(piece)
        else:
            buf.append(raw[:-1])
    if buf:
        logical.append("".join(buf))
    return logical


def _take_option_value(tokens: list[str], idx: int, eq_val: str | None) -> tuple[str | None, int]:
    if eq_val is not None:
        return (eq_val, idx + 1) if eq_val and not eq_val.startswith("-") else (None, idx + 1)
    if idx + 1 < len(tokens) and tokens[idx + 1] and not tokens[idx + 1].startswith("-"):
        return tokens[idx + 1], idx + 2
    return None, idx + 1


def _is_index_flag(tok: str) -> bool:
    return tok == "--index-url" or tok.startswith(("--index-url=", "-i"))


def _parse_index_url(tokens: list[str], idx: int) -> tuple[str | None, int]:
    tok = tokens[idx]
    if tok in ("-i", "--index-url"):
        return _take_option_value(tokens, idx, None)
    if tok.startswith("--index-url="):
        return _take_option_value(tokens, idx, tok.partition("=")[2])
    if tok.startswith("-i") and len(tok) > 2:
        val = tok[2:]
        return (val, idx + 1) if not val.startswith(("=", "-")) else (None, idx + 1)
    return None, idx + 1


def _check_pip_options(name: str, tokens: list[str], allow_hash: bool) -> tuple[bool, str | None]:
    has_hash = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        flag, has_eq, eq_val = tok.partition("=")
        val_in = eq_val if has_eq else None
        if not has_eq and flag in PIP_BOOL_FLAGS:
            i += 1
        elif flag in PIP_VALUE_FLAGS:
            val, i = _take_option_value(tokens, i, val_in)
            if val is None:
                return has_hash, f"{name}: unsafe or unpinned pip option `{tok}`"
        elif _is_index_flag(tok):
            val, i = _parse_index_url(tokens, i)
            if val is None or ALLOWED_PIP_INDEX_URLS.get(name) != val:
                return has_hash, f"{name}: unsafe or unpinned pip option `{tok}`"
        elif allow_hash and flag == "--hash":
            val, i = _take_option_value(tokens, i, val_in)
            if val is None or not PIP_HASH_VALUE.match(val):
                return has_hash, f"{name}: unsafe or unpinned pip option `{tok}`"
            has_hash = True
        else:
            return has_hash, f"{name}: unsafe or unpinned pip option `{tok}`"
    return has_hash, None


def pip_file(name: str, text: str) -> tuple[list[str], list[str]]:
    """(names, problems) of one requirement file. Logical lines continue on a trailing backslash."""
    names, problems = [], []
    for raw_logical in _join_pip_lines(text):
        code = PIP_COMMENT.sub("", raw_logical).strip()
        if not code:
            continue
        try:
            tokens = shlex.split(code)
        except ValueError:
            problems.append(f"{name}: unsafe or unpinned pip option `{code}`")
            continue
        if not tokens:
            continue
        if tokens[0].startswith("-"):
            _, bad = _check_pip_options(name, tokens, allow_hash=False)
            if bad:
                problems.append(bad)
            continue
        opt_idx = next((idx for idx, t in enumerate(tokens) if t.startswith("-")), len(tokens))
        match = REQUIREMENT.match(" ".join(tokens[:opt_idx]))
        if not match:
            problems.append(f"{name}: unpinned or unsupported requirement `{code}`")
            continue
        package, spec = match.group(1), match.group(2) or ""
        names.append(package)
        if not spec.startswith("=="):
            problems.append(f"{name}: `{package}` is not pinned with `==`")
        has_hash, opt_err = _check_pip_options(name, tokens[opt_idx:], allow_hash=True)
        if opt_err:
            problems.append(opt_err)
        if not has_hash:
            problems.append(f"{name}: `{package}` has no `--hash=sha256:` (64 hex digits)")
    return names, problems
