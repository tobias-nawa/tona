# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Fixed temporary file name rule for tools/gates/cpp_safety.py (client and installer code)."""

import re

PREFIXES = ("engine/client/", "installer/")
FIXED_TMP_RE = re.compile(r'\+=?\s*"\.(?:new|tmp)"')
COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
STATEMENT_END_RE = re.compile(r"[;{}]")


def check_fixed_temp_name(rel: str, source: str) -> list[str]:
    """Reject `path + ".new"` or `path + ".tmp"` as the temporary file of a write-then-rename.

    Two writers (the TUI and tona-app, or two commands) that share the name open the same inode, truncate each other and
    publish mixed bytes with the first rename. Use install::unique_tmp_path (or add the process id) instead. The text is
    read raw because the suffix is a string literal, which the main gate blanks.
    """
    if not rel.startswith(PREFIXES) or "/tests/" in rel:
        return []
    code = COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), source)
    problems = []
    pos = 0
    for end in [m.end() for m in STATEMENT_END_RE.finditer(code)] + [len(code)]:
        stmt = code[pos:end]
        hit = FIXED_TMP_RE.search(stmt)
        if hit and "pid" not in stmt and "unique_tmp_path" not in stmt:
            line = code.count("\n", 0, pos + hit.start()) + 1
            problems.append(
                f"{rel}:{line}: fixed temporary file suffix (two writers would share one file); use "
                "install::unique_tmp_path(path) or add the process id"
            )
        pos = end
    return problems
