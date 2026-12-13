# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Go module dependency parser for tools/gates/dependencies.py (go.mod and go.sum)."""

import re
from dataclasses import dataclass
from pathlib import Path

GO_MOD_PATH = re.compile(r"^[a-z0-9][\w.\-]*\.[a-z]{2,}/\S+$")
GO_MOD_VERSION = re.compile(r"^v\S+$")
GO_BLOCK_KINDS = frozenset({"require", "replace", "exclude", "retract", "tool"})
GO_SINGLE_KINDS = frozenset({"require", "replace"})

Token = tuple[str, bool]


@dataclass
class _GoModState:
    name: str
    requires: list[tuple[str, str]]
    replaces: list[tuple[list[Token], str]]
    problems: list[str]


def _scan_go_double_quoted(line: str, start: int) -> tuple[str, int] | None:
    """Parse a double-quoted go.mod string starting at `start`, returning `(value, next_index)` or None."""
    chars: list[str] = []
    i = start + 1
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "\\":
            if i + 1 >= n or line[i + 1] not in ("\\", '"'):
                return None
            chars.append(line[i + 1])
            i += 2
            continue
        if ch == '"':
            return "".join(chars), i + 1
        chars.append(ch)
        i += 1
    return None


def _scan_go_unquoted(line: str, start: int) -> int:
    i = start
    n = len(line)
    while i < n:
        ch = line[i]
        if ch.isspace() or ch in ("(", ")", '"', "`") or line.startswith(("//", "=>"), i):
            break
        i += 1
    return i


def _tokenize_go_line(line: str) -> list[Token] | None:
    """Tokenize one go.mod line, handling `\"...\"`, backtick raw strings, adjacent quotes, `(`, `)`, `=>`, and `//`."""
    tokens: list[Token] = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch.isspace():
            i += 1
        elif line.startswith("//", i):
            break
        elif ch in ("(", ")"):
            tokens.append((ch, False))
            i += 1
        elif line.startswith("=>", i):
            tokens.append(("=>", False))
            i += 2
        elif ch == "`":
            end = line.find("`", i + 1)
            if end == -1:
                return None
            tokens.append((line[i + 1 : end], True))
            i = end + 1
        elif ch == '"':
            parsed = _scan_go_double_quoted(line, i)
            if parsed is None:
                return None
            val, i = parsed
            tokens.append((val, True))
        else:
            end = _scan_go_unquoted(line, i)
            tokens.append((line[i:end], False))
            i = end
    return tokens


def _parse_go_require(tokens: list[Token]) -> tuple[str, str] | None:
    if len(tokens) != 2:
        return None
    mod, ver = tokens[0][0], tokens[1][0]
    if GO_MOD_PATH.match(mod) and GO_MOD_VERSION.match(ver):
        return mod, ver
    return None


def _parse_go_replace(
    name: str, tokens: list[Token], raw_body: str, sums: str
) -> tuple[str | None, tuple[str, str | None] | None, str | None]:
    arrows = [idx for idx, (tok, quoted) in enumerate(tokens) if tok == "=>" and not quoted]
    if len(arrows) != 1:
        return None, None, f"{name}: malformed replace directive `{raw_body}`"
    arrow = arrows[0]
    old_parts = [tok for tok, _ in tokens[:arrow]]
    new_parts = [tok for tok, _ in tokens[arrow + 1 :]]
    if not 1 <= len(old_parts) <= 2 or len(new_parts) != 2:
        return None, None, f"{name}: unpinned or local path replace directive `{raw_body}`"
    target_mod, target_ver = new_parts[0], new_parts[1]
    if target_mod.startswith((".", "/")) or not GO_MOD_PATH.match(target_mod) or not GO_MOD_VERSION.match(target_ver):
        return None, None, f"{name}: unpinned or local path replace directive `{raw_body}`"
    old_ver = old_parts[1] if len(old_parts) == 2 else None
    prob = (
        None
        if f"{target_mod} {target_ver} h1:" in sums
        else f"{name}: replacement `{target_mod} {target_ver}` has no hash in go.sum"
    )
    return target_mod, (old_parts[0], old_ver), prob


def _record_go_entry(state: _GoModState, kind: str, tokens: list[Token], raw_entry: str) -> None:
    if not tokens:
        return
    if kind == "require":
        req = _parse_go_require(tokens)
        if req is None:
            state.problems.append(f"{state.name}: malformed require directive `{raw_entry}`")
        else:
            state.requires.append(req)
    elif kind == "replace":
        state.replaces.append((tokens, raw_entry))


def _process_go_block_tokens(state: _GoModState, block: str, tokens: list[Token], raw: str) -> str | None:
    close_idx = next((idx for idx, (tok, quoted) in enumerate(tokens) if tok == ")" and not quoted), -1)
    if close_idx != -1:
        _record_go_entry(state, block, tokens[:close_idx], raw)
        if close_idx + 1 < len(tokens) and block in GO_SINGLE_KINDS:
            state.problems.append(f"{state.name}: malformed {block} directive `{raw}`")
        return None
    _record_go_entry(state, block, tokens, raw)
    return block


def _check_go_mod(state: _GoModState, sums: str) -> tuple[list[str], list[str]]:
    names: list[str] = []
    problems = list(state.problems)
    replaced: set[tuple[str, str | None]] = set()
    for tokens, raw_body in state.replaces:
        target_mod, old_key, prob = _parse_go_replace(state.name, tokens, raw_body, sums)
        if target_mod:
            names.append(target_mod)
        if old_key:
            replaced.add(old_key)
        if prob:
            problems.append(prob)
    for module, version in state.requires:
        names.append(module)
        is_replaced = (module, version) in replaced or (module, None) in replaced
        if not is_replaced and f"{module} {version} h1:" not in sums:
            problems.append(f"{state.name}: `{module} {version}` has no hash in go.sum")
    return names, problems


def go_work_file(name: str, _text: str) -> tuple[list[str], list[str]]:
    """Reject tracked go.work and go.work.sum files so workspace replace directives cannot bypass go.mod/go.sum."""
    return [], [f"{name}: Go workspace files (`go.work`, `go.work.sum`) are not allowed; pin modules in go.mod/go.sum"]


def go_mod_file(name: str, text: str, root: Path) -> tuple[list[str], list[str]]:
    """Required and replaced modules of a go.mod and whether go.sum next to it pins each by hash."""
    sum_path = root / Path(name).parent / "go.sum"
    sums = sum_path.read_text(encoding="utf-8") if sum_path.is_file() else ""
    state = _GoModState(name=name, requires=[], replaces=[], problems=[])
    block: str | None = None
    for raw in text.splitlines():
        tokens = _tokenize_go_line(raw)
        if tokens is None:
            state.problems.append(f"{name}: malformed go.mod line `{raw.strip()}`")
            continue
        if not tokens:
            continue
        raw_clean = raw.strip()
        if block is not None:
            block = _process_go_block_tokens(state, block, tokens, raw_clean)
            continue
        head, head_quoted = tokens[0]
        if head_quoted or head not in GO_BLOCK_KINDS:
            continue
        rest = tokens[1:]
        if rest and rest[0] == ("(", False):
            block = _process_go_block_tokens(state, head, rest[1:], raw_clean)
        elif head in GO_SINGLE_KINDS:
            if not rest:
                state.problems.append(f"{name}: malformed {head} directive `{raw_clean}`")
            else:
                _record_go_entry(state, head, rest, raw_clean)
    return _check_go_mod(state, sums)
