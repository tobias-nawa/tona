# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Rule 18 of tools/gates/cpp_safety.py: no declaration named like a macro of the Windows SDK headers.

`windows.h` and the headers behind it define `near`, `far`, `small`, `interface`, `IN`, `OUT`, `ERROR`, `CONST`,
`VOID` and about 2,000 other identifiers as macros (the list is windows_macro_names.txt, taken from the preprocessed
SDK headers). A variable, parameter, member, function or enumerator with one of these names compiles on Linux and
macOS and fails on Windows, where the macro replaces it: `const bool near = ...;` became `const bool = ...;`. The
check applies to every file of engine/ and installer/ (tests included, headers always: some other file may include
`windows.h` before them), except the lines that only a non-Windows build compiles.
"""

import re
from collections.abc import Iterator
from functools import cache
from pathlib import Path

from cpp_safety_msvc import _posix_lines

DATA = Path(__file__).with_name("windows_macro_names.txt")
# Names that every platform defines or that Winsock defines with the same meaning; using them is not a clash.
SHARED_NAMES = frozenset({"errno", "environ", "NULL", "EOF", "assert", "stdin", "stdout", "stderr"})
NOT_COMPILED_ON_WINDOWS = (".mm", ".metal")
KEYWORDS = frozenset(
    {"return", "case", "throw", "new", "delete", "else", "goto", "co_return", "co_yield", "co_await", "typename",
     "using", "namespace", "sizeof", "do", "and", "or", "not", "noexcept", "decltype", "if", "while", "for", "switch",
     "in", "is"}
)  # fmt: skip
_SKIP = re.compile(
    "|".join(
        (
            r'R"([^()\s]{0,16})\(.*?\)\1"',  # raw string
            r"//[^\n]*",
            r"/\*.*?\*/",
            r'"(?:\\.|[^"\\\n])*"',
            r"'(?:\\.|[^'\\\n])*'",
            r"^[ \t]*#[ \t]*include[^\n]*",
        )
    ),
    re.S | re.M,
)
# `type name` followed by what ends a declarator: a variable, parameter, member or function
_DECLARATION = re.compile(r"(?<![\w:.>])(\w[\w>*&\]]*|>)[ \t]+([A-Za-z]\w*)[ \t]*(?=[=;,)\[{:(])")
# `int *near`, `const T& far`: the declarator after the type is a pointer or reference
_POINTER_DECLARATION = re.compile(r"(?<![\w:.>])(\w[\w>]*)[ \t]*[*&]+[ \t]*([A-Za-z]\w*)[ \t]*(?=[=;,)\[{])")
# `int a, near;`: one statement (no parenthesis) whose declarators after the first are listed; group 2 is that list
_DECLARATOR_LIST = re.compile(
    r"^[ \t\n]*(?:(?:const|static|constexpr|inline|unsigned|signed|volatile|mutable)[ \t]+)*"
    r"([A-Za-z_][\w:]*)(?:[ \t]*[*&]+)?[ \t]+\w+[ \t]*(?:=[^,()]*)?(,[^()]*)$"
)
_STATEMENT = re.compile(r"[^;{}]+")
_NAME = re.compile(r"[A-Za-z]\w*")
_ENUM = re.compile(r"\benum\b[^{;]*\{([^}]*)\}")
_ENUMERATOR = re.compile(r"(?:^|,)\s*([A-Za-z]\w*)(?=\s*(?:=|,|$))")


@cache
def windows_macro_names() -> frozenset[str]:
    lines = DATA.read_text(encoding="utf-8").split("\n")
    return frozenset(line for line in lines if line and not line.startswith("#")) - SHARED_NAMES


def _blank(match: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", match.group(0))


def _declared_names(code: str) -> Iterator[tuple[int, str]]:
    """(offset, name) of every declarator the patterns find, whether or not the name is a macro."""
    for pattern in (_DECLARATION, _POINTER_DECLARATION):
        for m in pattern.finditer(code):
            if m.group(1) not in KEYWORDS:
                yield m.start(2), m.group(2)
    for st in _STATEMENT.finditer(code):
        m = _DECLARATOR_LIST.match(st.group(0))
        if m and m.group(1) not in KEYWORDS:
            for item in re.finditer(r",[ \t\n]*[*&]*[ \t]*(\w+)", m.group(2)):
                yield st.start() + m.start(2) + item.start(1), item.group(1)
    for e in _ENUM.finditer(code):
        for item in _ENUMERATOR.finditer(e.group(1)):
            yield e.start(1) + item.start(1), item.group(1)


def check_win_macro_names(rel: str, source: str) -> list[str]:
    """Each declaration named like a macro of the Windows SDK headers is a problem."""
    if rel.endswith(NOT_COMPILED_ON_WINDOWS):
        return []
    names = windows_macro_names()
    code = _SKIP.sub(_blank, source)
    posix = _posix_lines(source)
    found: dict[int, str] = {}
    for offset, name in _declared_names(code):
        line = code.count("\n", 0, offset) + 1
        if name in names and line not in posix:
            found.setdefault(line, name)
    return [
        f"{rel}:{line}: `{name}` is a macro of the Windows SDK headers (windows_macro_names.txt) and breaks the "
        "Windows build when declared: rename it"
        for line, name in sorted(found.items())
    ]
