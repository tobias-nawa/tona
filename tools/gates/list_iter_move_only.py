# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""C++ list-iterator gate: structs/classes storing a std::list iterator must be non-copyable.

Usage: list_iter_move_only.py [FILE...]  (no arguments: all tracked C++/HIP/CUDA/ObjC++ files in engine/ and installer/)

On MSVC STL, std::list and std::unordered_map move constructors are noexcept(false), so storing a copyable struct
holding a std::list::iterator (directly or inside a container such as std::unordered_map) in a std::vector causes
std::move_if_noexcept to fall back to copying, leaving dangling list iterators (#808).

Every struct or class with a data member whose type references std::list<...>::iterator / const_iterator (including via
`using` or `typedef` aliases and nested containers) must either explicitly delete its copy constructor and copy
assignment operator (`T(const T&) = delete;` and `T& operator=(const T&) = delete;`) or inherit a non-copyable base.
"""

import re
import sys
from dataclasses import dataclass

from common import CPP_SUFFIXES, fail_if_empty, gate_files, repo_root, report

SCAN_SUFFIXES = (*CPP_SUFFIXES, ".mm")
SCAN_PREFIXES = ("engine/", "installer/")

RAW_STR_RE = re.compile(r'R"([^(\s]{0,16})\(')
CLASS_HEAD_RE = re.compile(
    r"(?<!\w)(?:enum\s+|friend\s+)?(?P<kind>struct|class)\s+"
    r"(?:(?:alignas\s*\([^)]*\)|\[\[[^\]]*\]\]|[A-Za-z_]\w*)\s+)*"
    r"(?:[A-Za-z_]\w*\s*::\s*)*"
    r"(?!final\b)(?P<name>[A-Za-z_]\w*)\b"
)
ANON_RECORD_RE = re.compile(r"^(?:(?:mutable|const|volatile)\s+)*(?:struct|union|class)$")
STD_LIST_RE = re.compile(r"\bstd\s*::\s*list\s*<")
ITER_SUFFIX_RE = re.compile(r"^\s*::\s*(?:const_)?(?:reverse_)?iterator\b")
USING_ALIAS_RE = re.compile(r"^using\s+([A-Za-z_]\w*)\s*=\s*(.+)$", re.S)
TYPEDEF_ALIAS_RE = re.compile(r"^typedef\s+(.+?)\s+([A-Za-z_]\w*)\s*$", re.S)
ACCESS_LABEL_RE = re.compile(r"^(?:public|private|protected)\s*:\s*")
NON_COPYABLE_BASE_RE = re.compile(r"\b(?:non_?copyable|no_?copy|move_?only|immovable)\b", re.IGNORECASE)
NON_MEMBER_PREFIX_RE = re.compile(
    r"^(?:using|typedef|static_assert|friend|enum|struct|class|union|template|namespace)\b"
)
ALIGNAS_RE = re.compile(r"\balignas\s*\([^)]*\)")
ATTR_RE = re.compile(r"\[\[[^\]]*\]\]")


@dataclass
class ClassDef:
    name: str
    line: int
    base_clause: str
    body_start: int
    body_end: int


def _skip_cpp_literal(source: str, start: int, quote: str) -> int:
    i, n = start + 1, len(source)
    while i < n and source[i] != quote and source[i] != "\n":
        i += 2 if source[i] == "\\" else 1
    return min(i + 1, n)


def strip_comments_and_strings(source: str) -> str:
    """Replace C++ comments and string/char literals with spaces while preserving line breaks."""
    out: list[str] = []
    i, n = 0, len(source)
    while i < n:
        ch, two = source[i], source[i : i + 2]
        if two == "//":
            end = source.find("\n", i)
            i = n if end < 0 else end
        elif two == "/*":
            end = source.find("*/", i + 2)
            stop = n if end < 0 else end + 2
            out.append("\n" * source.count("\n", i, stop) + " ")
            i = stop
        elif source.startswith('R"', i) and (m := RAW_STR_RE.match(source, i)):
            delim = ")" + m.group(1) + '"'
            end = source.find(delim, m.end())
            stop = n if end < 0 else end + len(delim)
            out.append("\n" * source.count("\n", i, stop) + " ")
            i = stop
        elif ch in "\"'":
            stop = _skip_cpp_literal(source, i, ch)
            out.append(" ")
            i = stop
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _match_delim(text: str, start: int, opener: str, closer: str) -> int:
    """Return index of matching closer for opener at `start`, or -1."""
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _scan_class_header_end(code: str, start: int) -> tuple[int, str] | None:
    """Scan past template arguments, final, and base-clauses to '{', returning (brace_pos, base_clause)."""
    pos, n, colon_pos = start, len(code), -1
    while pos < n:
        ch = code[pos]
        if ch == "<":
            close = _match_delim(code, pos, "<", ">")
            if close < 0 or not set(";{}").isdisjoint(code[pos:close]):
                return None
            pos = close + 1
            continue
        if ch == "{":
            return pos, code[colon_pos + 1 : pos].strip() if colon_pos >= 0 else ""
        if ch in ";=()>" or (ch == "," and colon_pos < 0):
            return None
        if ch == ":":
            if code[pos : pos + 2] == "::":
                pos += 2
                continue
            if colon_pos < 0:
                colon_pos = pos
        pos += 1
    return None


def _find_classes(code: str) -> list[ClassDef]:
    """Find every struct/class definition span in comment-stripped C++ code."""
    classes: list[ClassDef] = []
    for m in CLASS_HEAD_RE.finditer(code):
        head = m.group(0)
        if head.startswith(("enum ", "enum\t", "enum\n", "friend ", "friend\t", "friend\n")):
            continue
        header_end = _scan_class_header_end(code, m.end())
        if header_end is None:
            continue
        pos, base_clause = header_end
        end_brace = _match_delim(code, pos, "{", "}")
        if end_brace < 0:
            continue
        line = code.count("\n", 0, m.start()) + 1
        classes.append(
            ClassDef(name=m.group("name"), line=line, base_clause=base_clause, body_start=pos + 1, body_end=end_brace)
        )
    return classes


def _is_anonymous_record(chunk: str) -> bool:
    """Return True when a brace-block header introduces an anonymous struct/union/class member."""
    cleaned = ALIGNAS_RE.sub("", ATTR_RE.sub("", _clean_stmt(chunk)))
    return bool(ANON_RECORD_RE.match(" ".join(cleaned.split())))


def _append_brace_chunk(
    stmts: list[tuple[int, str, bool]], text: str, start: int, brace: int, end_brace: int, base_line: int
) -> None:
    """Append a brace-ended statement, flattening anonymous struct/union/class members."""
    chunk = text[start:brace].strip()
    if not chunk:
        return
    if _is_anonymous_record(chunk):
        inner_line = base_line + text.count("\n", 0, brace + 1)
        stmts.extend(_split_top_level_statements(text[brace + 1 : end_brace], inner_line))
    else:
        stmts.append((base_line + text.count("\n", 0, start), chunk, True))


def _split_top_level_statements(text: str, base_line: int) -> list[tuple[int, str, bool]]:
    """Split a block into top-level statements: (line, text, ended_with_brace)."""
    stmts: list[tuple[int, str, bool]] = []
    i, n, start, paren = 0, len(text), 0, 0
    while i < n:
        ch = text[i]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "{":
            end_brace = _match_delim(text, i, "{", "}")
            if end_brace < 0:
                break
            _append_brace_chunk(stmts, text, start, i, end_brace, base_line)
            i = start = end_brace + 1
            paren = 0
            continue
        elif ch == ";" and paren == 0:
            chunk = text[start:i].strip()
            if chunk:
                stmts.append((base_line + text.count("\n", 0, start), chunk, False))
            start = i + 1
        i += 1
    return stmts


def _clean_stmt(stmt: str) -> str:
    """Strip leading access labels (public:/private:/protected:) from a class statement."""
    s = stmt.strip()
    while m := ACCESS_LABEL_RE.match(s):
        s = s[m.end() :].strip()
    return s


def _has_direct_list_iter(expr: str) -> bool:
    """Return True if expr contains `std::list<...>::[const_][reverse_]iterator`."""
    for m in STD_LIST_RE.finditer(expr):
        close = _match_delim(expr, m.end() - 1, "<", ">")
        if close >= 0 and ITER_SUFFIX_RE.match(expr[close + 1 :]):
            return True
    return False


def _is_std_list_type(rhs: str) -> bool:
    """Return True if rhs is a `std::list<...>` type (not an iterator of it)."""
    s = re.sub(r"^(?:const|volatile)\s+", "", rhs.strip())
    m = STD_LIST_RE.match(s)
    if not m:
        return False
    close = _match_delim(s, m.end() - 1, "<", ">")
    return close >= 0 and not s[close + 1 :].strip()


def _expr_uses_list_iter(expr: str, list_aliases: set[str], iter_aliases: set[str]) -> bool:
    """Return True if expr references a std::list iterator directly or via known aliases."""
    if _has_direct_list_iter(expr):
        return True
    for alias in list_aliases:
        if re.search(rf"\b{re.escape(alias)}\s*::\s*(?:const_)?(?:reverse_)?iterator\b", expr):
            return True
    return any(re.search(rf"\b{re.escape(alias)}\b", expr) for alias in iter_aliases)


def _collect_aliases(
    stmts: list[tuple[int, str, bool]], seed_lists: set[str], seed_iters: set[str]
) -> tuple[set[str], set[str]]:
    """Extract list and list-iterator type aliases from statements, propagating transitive aliases."""
    raw_aliases: list[tuple[str, str]] = []
    for _, raw, has_brace in stmts:
        if has_brace:
            continue
        s = _clean_stmt(raw)
        if m := USING_ALIAS_RE.match(s):
            raw_aliases.append((m.group(1), m.group(2).strip()))
        elif m := TYPEDEF_ALIAS_RE.match(s):
            raw_aliases.append((m.group(2), m.group(1).strip()))

    list_aliases = set(seed_lists)
    iter_aliases = set(seed_iters)
    for _ in range(len(raw_aliases) + 1):
        changed = False
        for name, rhs in raw_aliases:
            if name not in list_aliases and (
                _is_std_list_type(rhs) or rhs.strip().removeprefix("const ").strip() in list_aliases
            ):
                list_aliases.add(name)
                changed = True
            if name not in iter_aliases and _expr_uses_list_iter(rhs, list_aliases, iter_aliases):
                iter_aliases.add(name)
                changed = True
        if not changed:
            break
    return list_aliases, iter_aliases


def _is_data_member(stmt: str) -> bool:
    """Return True when a cleaned `;`-terminated class statement is a data member declaration."""
    if not stmt or NON_MEMBER_PREFIX_RE.match(stmt) or stmt.startswith("~"):
        return False
    decl = stmt.split("=", 1)[0]
    decl = ALIGNAS_RE.sub("", ATTR_RE.sub("", decl))
    angle = 0
    for ch in decl:
        if ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        elif ch == "(" and angle == 0:
            return False
    return True


def _is_non_copyable(cls: ClassDef, stmts: list[tuple[int, str, bool]]) -> bool:
    """Return True if cls inherits a non-copyable base or deletes both copy ctor and copy assignment."""
    if NON_COPYABLE_BASE_RE.search(cls.base_clause):
        return True
    name = re.escape(cls.name)
    copy_ctor_re = re.compile(rf"\b{name}\s*\(\s*(?:const\s+)?{name}\s*&\s*(?:[A-Za-z_]\w*\s*)?\)\s*=\s*delete\b")
    copy_assign_re = re.compile(
        rf"\boperator\s*=\s*\(\s*(?:const\s+)?{name}\s*&\s*(?:[A-Za-z_]\w*\s*)?\)\s*=\s*delete\b"
    )
    has_ctor = False
    has_assign = False
    for _, raw, has_brace in stmts:
        if has_brace:
            continue
        s = _clean_stmt(raw)
        if copy_ctor_re.search(s):
            has_ctor = True
        if copy_assign_re.search(s):
            has_assign = True
    return has_ctor and has_assign


def _collect_outer_statements(code: str) -> list[tuple[int, str, bool]]:
    """Collect top-level statements at file scope and inside namespace blocks (outside class/function bodies)."""
    out: list[tuple[int, str, bool]] = []
    i, n = 0, len(code)
    start, paren = 0, 0
    while i < n:
        ch = code[i]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "{":
            end_brace = _match_delim(code, i, "{", "}")
            if end_brace < 0:
                break
            chunk = code[start:i].strip()
            if chunk.startswith("namespace") or re.match(r"^(?:inline\s+)?namespace\b", chunk):
                out += _collect_outer_statements(code[i + 1 : end_brace])
            i = end_brace + 1
            start, paren = i, 0
            continue
        elif ch == ";" and paren == 0:
            chunk = code[start:i].strip()
            if chunk:
                out.append((1, chunk, False))
            start = i + 1
        i += 1
    return out


def _find_list_iter_member_line(
    stmts: list[tuple[int, str, bool]], list_aliases: set[str], iter_aliases: set[str]
) -> int | None:
    """Return the line of the first data member referencing a std::list iterator, or None."""
    for line, raw, _ in stmts:
        s = _clean_stmt(raw)
        if not _is_data_member(s):
            continue
        decl = s.split("=", 1)[0]
        if _expr_uses_list_iter(decl, list_aliases, iter_aliases):
            return line
    return None


def check_file(rel: str, source: str) -> list[str]:
    """Check one C++ source file for copyable structs/classes storing a std::list iterator."""
    code = strip_comments_and_strings(source)
    if "list" not in code:
        return []
    classes = _find_classes(code)
    if not classes:
        return []
    file_lists, file_iters = _collect_aliases(_collect_outer_statements(code), set(), set())

    # Precompute aliases per class so nested structs inherit enclosing class aliases.
    class_stmts: list[list[tuple[int, str, bool]]] = []
    class_aliases: list[tuple[set[str], set[str]]] = []
    for idx, cls in enumerate(classes):
        body_line = code.count("\n", 0, cls.body_start) + 1
        stmts = _split_top_level_statements(code[cls.body_start : cls.body_end], body_line)
        class_stmts.append(stmts)
        seed_lists, seed_iters = set(file_lists), set(file_iters)
        for p_idx in range(idx):
            parent = classes[p_idx]
            if parent.body_start <= cls.body_start and cls.body_end <= parent.body_end:
                seed_lists |= class_aliases[p_idx][0]
                seed_iters |= class_aliases[p_idx][1]
        class_aliases.append(_collect_aliases(stmts, seed_lists, seed_iters))

    problems: list[str] = []
    for cls, stmts, (list_aliases, iter_aliases) in zip(classes, class_stmts, class_aliases, strict=True):
        bad_line = _find_list_iter_member_line(stmts, list_aliases, iter_aliases)
        if bad_line is not None and not _is_non_copyable(cls, stmts):
            problems.append(
                f"{rel}:{cls.line}: {cls.name} stores a std::list iterator member (line {bad_line}) "
                f"without deleting copy constructor and copy assignment"
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = repo_root()
    files, explicit = gate_files(args, SCAN_SUFFIXES)
    files = [f for f in files if f.startswith(SCAN_PREFIXES)]
    if not explicit:
        fail_if_empty(files, "list-iter-move-only")
    problems: list[str] = []
    for rel in files:
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        problems += check_file(rel, text)
    hint = (
        "Delete copy constructor and copy assignment (or inherit a non-copyable base) "
        "on types storing std::list iterators."
    )
    return report("list-iter-move-only", problems, len(files), hint)


if __name__ == "__main__":
    sys.exit(main())
