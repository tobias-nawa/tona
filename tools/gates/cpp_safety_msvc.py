# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Rule 17 of tools/gates/cpp_safety.py: code that MSVC compiles uses no POSIX-only header or call (tests included).

A Linux or macOS build shows none of these; the Windows build stops on them: `#include <unistd.h>` (MSVC has no such
header), `setenv`/`unsetenv` (use tona::test::set_env / unset_env or _putenv_s), and `std::filesystem::path::c_str()`
handed to a `const char*` parameter (it is a `const wchar_t*` there: write `path.string().c_str()`).

A file is exempt from the header and call checks when the build never compiles it on Windows: every mention of it in
the CMake files sits in a branch that Windows does not take (`else()` of `if(WIN32)`, `if(UNIX)`, `if(APPLE)`,
`if(CMAKE_SYSTEM_NAME STREQUAL "Linux")`) or on a target that is `EXCLUDE_FROM_ALL`. Headers and the lines inside
`#ifndef _WIN32`, `#if !defined(_WIN32)`, the `#else` of `#ifdef _WIN32` and `__linux__`/`__unix__`/`__APPLE__`
blocks are never reported.
"""

import re
from functools import cache

from common import repo_root

POSIX_ONLY_HEADERS = frozenset(
    {
        "unistd.h", "pthread.h", "dlfcn.h", "poll.h", "dirent.h", "termios.h", "sched.h", "semaphore.h", "pwd.h",
        "grp.h", "syslog.h", "spawn.h", "libgen.h", "glob.h", "ifaddrs.h", "netdb.h", "execinfo.h", "seccomp.h",
        "arpa/inet.h", "netinet/in.h", "netinet/tcp.h", "net/if.h", "sys/mman.h", "sys/socket.h", "sys/wait.h",
        "sys/time.h", "sys/resource.h", "sys/ioctl.h", "sys/select.h", "sys/un.h", "sys/file.h", "sys/statvfs.h",
        "sys/utsname.h", "sys/sysinfo.h", "sys/prctl.h", "sys/syscall.h", "sys/uio.h", "sys/param.h", "sys/sysctl.h",
        "sys/inotify.h", "sys/epoll.h", "sys/eventfd.h", "sys/auxv.h", "sys/capability.h", "sys/xattr.h",
        "linux/futex.h", "linux/seccomp.h", "linux/io_uring.h", "linux/landlock.h",
    }
)  # fmt: skip
SOURCE_SUFFIXES = (".cpp", ".cc", ".cxx", ".cu", ".hip")  # compiled files; headers are always checked
NOT_ON_WINDOWS_SUFFIXES = (".mm", ".metal")
NOT_ON_WINDOWS_PREFIXES = ("engine/backends/metal/",)  # the Metal backend is built for Apple platforms only

_INCLUDE = re.compile(r"^[ \t]*#[ \t]*include[ \t]*<([^>]+)>")
_DIRECTIVE = re.compile(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b(.*)")
_NOT_WIN = re.compile(r"!\s*defined\s*\(?\s*_WIN32|!\s*_WIN32")
_POSIX_MACROS = r"__linux__|__unix__|__APPLE__|__ANDROID__|__FreeBSD__|__gnu_linux__"
_POSIX_COND = re.compile(rf"\b(?:{_POSIX_MACROS})\b")
_NEG_POSIX_COND = re.compile(rf"!\s*(?:defined\s*\(\s*(?:{_POSIX_MACROS})\s*\)|(?:{_POSIX_MACROS})\b)")
_HAS_INCLUDE = re.compile(r"(!\s*)?__has_include\s*\(\s*<([^>]+)>\s*\)")
_SETENV = re.compile(r"(?<![\w:.>])(?:::)?(?:un)?setenv\s*\(")
_PATH_DECL = re.compile(r"\b(?:std\s*::\s*)?(?:filesystem\s*::\s*|fs\s*::\s*)path\s*&{0,2}\s*(?P<name>[A-Za-z_]\w*)")
_NARROW_CALLEES = r"(?:(?:EnvVar|EnvGuard)(?:\s+\w+)?|set_env|unset_env|getenv|setenv|putenv|fopen)"
ISA_HEADER = "engine/cpu/x86_isa.h"
_BARE_ISA = re.compile(r"\b__(?:FMA|F16C|BMI2)__\b")
_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)


def _posix_clause_excludes_windows(clause: str) -> bool:
    if _NOT_WIN.search(clause):
        return True
    cleaned = _NEG_POSIX_COND.sub("", clause)
    if _POSIX_COND.search(cleaned):
        return True
    return any(not neg and hdr in POSIX_ONLY_HEADERS for neg, hdr in _HAS_INCLUDE.findall(cleaned))


def _posix_only_cond(kind: str, cond: str) -> bool:
    if kind == "ifndef":
        return False
    if kind == "ifdef":
        return bool(_POSIX_COND.search(cond))
    parts = [p for p in cond.split("||") if p.strip()]
    return bool(parts) and all(_posix_clause_excludes_windows(p) for p in parts)


def _guarded(stack: list[list]) -> bool:  # entries: [kind, condition, in #else, Windows took an earlier branch]
    """True when the preprocessor branch is one that a Windows build does not take."""
    for kind, cond, in_else, after_windows in stack:
        if after_windows:
            return True  # an earlier branch of the chain is the one Windows takes
        if "_WIN32" in cond:
            negative = kind == "ifndef" or bool(_NOT_WIN.search(cond))
            if (negative and not in_else) or (not negative and in_else):
                return True
        elif not in_else and _posix_only_cond(kind, cond):
            return True
    return False


def _posix_lines(source: str) -> set[int]:
    """Line numbers (1-based) inside a branch that Windows does not take."""
    out: set[int] = set()
    stack: list[list] = []
    for number, line in enumerate(source.split("\n"), 1):
        m = _DIRECTIVE.match(line)
        if m:
            kind, cond = m.group(1), m.group(2)
            if kind in ("if", "ifdef", "ifndef"):
                stack.append([kind, cond, False, False])
            elif kind == "elif" and stack:
                prev = stack[-1]
                windows_before = prev[3] or (
                    "_WIN32" in prev[1] and prev[0] != "ifndef" and not _NOT_WIN.search(prev[1])
                )
                stack[-1] = ["if", cond, False, windows_before]
            elif kind == "else" and stack:
                stack[-1][2] = True
            elif kind == "endif" and stack:
                stack.pop()
        elif _guarded(stack):
            out.add(number)
    return out


_POSIX_CMAKE = re.compile(r"\bNOT\s+(?:WIN32|MSVC)\b|\bUNIX\b|\bAPPLE\b|\bLINUX\b|STREQUAL\s+\"(?:Linux|Darwin)\"")
_NEG_POSIX_CMAKE = re.compile(r"\bNOT\s+(?:UNIX|APPLE|LINUX)\b")
_WINDOWS_CMAKE = re.compile(r"^\s*(?:WIN32|MSVC)\b")
_CMAKE_SOURCE = re.compile(r"[\w./${}-]*?([\w-]+\.(?:cpp|cc|cxx|cu|hip))\b")
_CMAKE_DIRECTIVE = re.compile(r"(if|elseif|else|endif)\s*\((.*)\)\s*$")


def _cmake_clause_posix_only(clause: str) -> bool:
    return bool(_POSIX_CMAKE.search(_NEG_POSIX_CMAKE.sub("", clause)))


def _cmake_branch_posix_only(kind: str, cond: str, after_windows: bool) -> bool:
    """Whether a CMake branch is one that a Windows build does not take."""
    if kind != "if" and after_windows:
        return True  # every branch after `if(WIN32)` is for another platform
    if kind == "else":
        return False
    parts = [p for p in re.split(r"\bOR\b", cond) if p.strip()]
    return bool(parts) and all(_cmake_clause_posix_only(p) for p in parts)


def _cmake_mentions(text: str, mentions: dict[str, list[bool]]) -> None:
    """Adds, per source file named in one CMake file, whether each mention is in a branch Windows does not take."""
    stack: list[list[bool]] = []  # [after an if(WIN32) branch, this branch is POSIX-only]
    for line in text.split("\n"):
        code = line.split("#", 1)[0].strip()
        m = _CMAKE_DIRECTIVE.match(code)
        if m and m.group(1) == "endif" and stack:
            stack.pop()
        elif m and m.group(1) == "if":
            cond = m.group(2)
            stack.append([bool(_WINDOWS_CMAKE.match(cond)), _cmake_branch_posix_only("if", cond, False)])
        elif m and stack:
            stack[-1][1] = _cmake_branch_posix_only(m.group(1), m.group(2), stack[-1][0])
            stack[-1][0] = stack[-1][0] or bool(_WINDOWS_CMAKE.match(m.group(2)))
        elif not m:
            skipped = any(p for _, p in stack) or "EXCLUDE_FROM_ALL" in code
            for name in _CMAKE_SOURCE.findall(code):
                mentions.setdefault(name, []).append(skipped)


@cache
def _cmake_posix_only() -> frozenset[str]:
    """Basenames of sources whose every CMake mention is in a branch that Windows does not take."""
    root = repo_root()
    mentions: dict[str, list[bool]] = {}
    for pattern in ("engine/**/CMakeLists.txt", "engine/**/*.cmake", "installer/**/*.cmake"):
        for path in root.glob(pattern):
            if "third_party" not in path.parts:
                _cmake_mentions(path.read_text(encoding="utf-8", errors="replace"), mentions)
    return frozenset(name for name, flags in mentions.items() if flags and all(flags))


def _not_built_on_windows(rel: str) -> bool:
    if rel.endswith(NOT_ON_WINDOWS_SUFFIXES) or rel.startswith(NOT_ON_WINDOWS_PREFIXES):
        return True
    return rel.endswith(SOURCE_SUFFIXES) and rel.rsplit("/", 1)[-1] in _cmake_posix_only()


def _check_posix_only_code(rel: str, source: str) -> list[str]:
    """Problems of rule 17 for one file (tests included)."""
    if _not_built_on_windows(rel):
        return []
    posix = _posix_lines(source)
    problems: list[str] = []
    code = _COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), source)
    for number, line in enumerate(code.split("\n"), 1):
        if number in posix:
            continue
        inc = _INCLUDE.match(line)
        if inc and inc.group(1) in POSIX_ONLY_HEADERS:
            problems.append(f"{rel}:{number}: <{inc.group(1)}> is not on MSVC (guard it with #ifndef _WIN32)")
        if _SETENV.search(line):
            problems.append(f"{rel}:{number}: setenv/unsetenv are not on MSVC (use tona::test::set_env / unset_env)")
    problems.extend(_check_path_c_str(rel, code, posix))
    problems.extend(_check_bare_isa(rel, code))
    return problems


def _check_bare_isa(rel: str, code: str) -> list[str]:
    """__FMA__, __F16C__ and __BMI2__ are not defined by MSVC /arch:AVX2: only cpu/x86_isa.h may test them."""
    if rel == ISA_HEADER:
        return []
    return [
        f"{rel}:{n}: {m.group(0)} is never defined by MSVC, which leaves the code scalar; use {ISA_HEADER}"
        for n, line in enumerate(code.split("\n"), 1)
        if (m := _BARE_ISA.search(line))
    ]


def _check_path_c_str(rel: str, code: str, posix: set[int]) -> list[str]:
    """`path.c_str()` is a wide string on Windows: handed to a `const char*` parameter it does not compile."""
    names = {m.group("name") for m in _PATH_DECL.finditer(code)}
    if not names:
        return []
    alt = "|".join(sorted(map(re.escape, names)))
    call = re.compile(rf"\b{_NARROW_CALLEES}\s*[\(\{{][^;]*?\b(?:{alt})\s*\.\s*c_str\s*\(\s*\)")
    problems = []
    for m in call.finditer(code):
        line = code.count("\n", 0, m.start()) + 1
        if line not in posix:
            problems.append(
                f"{rel}:{line}: path::c_str() is a const wchar_t* on Windows and does not convert to "
                "const char*; use path.string().c_str()"
            )
    return problems


def check_msvc_portability(rel: str, source: str) -> list[str]:
    """Problems of rules 17 and 18 for one file (tests included)."""
    from cpp_safety_winmacro import check_win_macro_names  # circular at import time: winmacro uses _posix_lines

    return _check_posix_only_code(rel, source) + check_win_macro_names(rel, source)
