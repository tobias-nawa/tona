# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Rule 17 of tools/gates/cpp_safety.py, second half: compiler and system extensions that MSVC or macOS lack.

Found only by real Windows and Mac builds, so the gate names them: `__builtin_*` outside a branch for GCC or clang
(MSVC has none: use `std::bit_cast`, `std::unreachable`, an intrinsic behind `_MSC_VER`), an array of size zero (a GNU
extension: use `std::array<T, 0>` or a pointer), and constants that only Linux has (`MAP_POPULATE`, `O_DIRECT`, ...)
outside a `__linux__` branch. The names `near` and `far` are rule 18 (cpp_safety_winmacro.py).

Files that the build never compiles on Windows are exempt from the first two (see cpp_safety_msvc.py), headers never.
"""

import re

from cpp_safety_msvc import _COMMENT, _not_built_on_windows, _posix_lines

# `__builtin_*` that MSVC has as well (VS 2019 16.8 and later, the names its own STL uses in constant evaluation)
MSVC_BUILTINS = frozenset(
    {"__builtin_bit_cast", "__builtin_launder", "__builtin_addressof", "__builtin_is_constant_evaluated",
     "__builtin_offsetof", "__builtin_FILE", "__builtin_LINE", "__builtin_FUNCTION", "__builtin_COLUMN",
     "__builtin_memcpy", "__builtin_memmove", "__builtin_memset", "__builtin_memcmp", "__builtin_strlen"}
)  # fmt: skip
# The AMD and NVIDIA backends are compiled by clang or nvcc; their host code has Linux and Windows branches only
GPU_PREFIXES = ("engine/backends/hip/", "engine/backends/cuda/", "engine/backends/metal/")
NO_MAC_PREFIXES = ("engine/backends/hip/", "engine/backends/cuda/")
_BUILTIN = re.compile(r"\b__builtin_\w+")
_COMPILER_GUARD = re.compile(r"__GNUC__|__clang__|__has_builtin|__builtin")
_MSVC = re.compile(r"_MSC_VER")
# `type name[0]` as a declaration; keywords before a subscript (`return a[0];`) are not a type
_STRING = re.compile(r'"(?:\\.|[^"\\\n])*"')
_ZERO_ARRAY = re.compile(
    r"(?<![\w:.>])(?P<type>[A-Za-z_][\w:<>*&]*)[ \t]+[A-Za-z_]\w*[ \t]*\[[ \t]*0[ \t]*\][ \t]*[;={,)]"
)
_NOT_TYPES = frozenset(
    {"sizeof", "return", "case", "else", "delete", "throw", "co_return", "co_yield", "do", "goto", "new"}
)
LINUX_ONLY = (
    "MAP_POPULATE", "MAP_HUGETLB", "MAP_LOCKED", "MAP_FIXED_NOREPLACE", "MAP_SYNC", "MAP_STACK", "MAP_32BIT",
    "MADV_HUGEPAGE", "MADV_NOHUGEPAGE", "MADV_COLLAPSE", "MADV_DONTDUMP", "MADV_DODUMP", "MADV_REMOVE",
    "MADV_POPULATE_READ", "MADV_POPULATE_WRITE", "MADV_MERGEABLE", "MREMAP_MAYMOVE", "O_DIRECT", "O_NOATIME", "O_PATH",
    "O_TMPFILE", "CLOCK_BOOTTIME", "MSG_NOSIGNAL", "MFD_CLOEXEC", "EFD_CLOEXEC", "EFD_NONBLOCK", "PR_SET_NAME",
    "PR_SET_NO_NEW_PRIVS", "PR_SET_DUMPABLE", "PR_SET_PDEATHSIG", "SO_REUSEPORT", "_SC_PHYS_PAGES",
    "_SC_AVPHYS_PAGES", "RWF_NOWAIT", "POSIX_FADV_DONTNEED",
)  # fmt: skip
_LINUX_CONST = re.compile(r"\b(?:" + "|".join(LINUX_ONLY) + r")\b")
_LINUX_GUARD = re.compile(r"__linux__|__gnu_linux__|__ANDROID__")
_APPLE = re.compile(r"__APPLE__")
_DIRECTIVE = re.compile(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b(.*)")


_NEGATED = re.compile(r"!\s*(?:defined\b|\w)")


def _branch_guarded(kind: str, cond: str, guard: re.Pattern, else_guard: re.Pattern) -> tuple[bool, bool]:
    """(the branch is guarded, its `#else` is guarded) for the opening test of a branch."""
    if kind == "ifndef":
        return bool(else_guard.search(cond)), False
    if _NEGATED.search(cond):
        return bool(else_guard.search(cond)), False
    return bool(guard.search(cond)), bool(else_guard.search(cond))


def _guarded_lines(source: str, guard: re.Pattern, else_guard: re.Pattern) -> set[int]:
    """Lines inside a branch that `guard` names (`#if guard`), or inside the `#else` of a test of `else_guard`."""
    out: set[int] = set()
    stack: list[list[bool]] = []  # [this branch is guarded, the #else of this test is guarded]
    for number, line in enumerate(source.split("\n"), 1):
        m = _DIRECTIVE.match(line)
        if not m:
            if any(entry[0] for entry in stack):
                out.add(number)
            continue
        kind, cond = m.group(1), m.group(2)
        if kind == "elif" and stack:
            stack[-1][0] = _branch_guarded(kind, cond, guard, else_guard)[0]
        elif kind in ("if", "ifdef", "ifndef"):
            stack.append(list(_branch_guarded(kind, cond, guard, else_guard)))
        elif kind == "else" and stack:
            stack[-1][0] = stack[-1][1]
        elif kind == "endif" and stack:
            stack.pop()
    return out


def _lines(source: str) -> list[str]:
    return _STRING.sub('""', _COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), source)).split("\n")


def check_msvc_extensions(rel: str, source: str) -> list[str]:
    """Problems of the `__builtin_*`, zero-size array and Linux-only constant rules for one file."""
    if _not_built_on_windows(rel) or rel.endswith((".hip", ".cu")):
        return []
    lines = _lines(source)
    code = "\n".join(lines)
    gpu = rel.startswith(GPU_PREFIXES)
    no_builtin = _guarded_lines(code, _COMPILER_GUARD, _MSVC)
    linux = _guarded_lines(code, _LINUX_GUARD, _APPLE)
    if rel.startswith(NO_MAC_PREFIXES):
        linux |= _posix_lines(source)  # no Mac build: the branches Windows does not take are Linux
    problems = []
    for number, line in enumerate(lines, 1):
        if not gpu and number not in no_builtin and (m := _BUILTIN.search(line)) and m.group(0) not in MSVC_BUILTINS:
            problems.append(
                f"{rel}:{number}: {m.group(0)} does not exist on MSVC (guard it with #if defined(__GNUC__) || "
                "defined(__clang__), or use std::bit_cast, std::unreachable, an intrinsic)"
            )
        z = _ZERO_ARRAY.search(line)
        if not gpu and z and z.group("type") not in _NOT_TYPES:
            problems.append(f"{rel}:{number}: an array of size 0 is a GNU extension (MSVC rejects it); use std::array")
        if number not in linux and (c := _LINUX_CONST.search(line)):
            problems.append(f"{rel}:{number}: {c.group(0)} exists on Linux only; put it in an #ifdef __linux__ branch")
    return problems
