# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Allocator rule for tools/gates/cpp_safety.py: allocate_at_least goes with allocate."""

import re

# A class that derives from an allocator (std::allocator, or a template parameter named like one) and defines its own
# allocate or deallocate. Matched on the comment-free code.
ALLOC_CLASS_RE = re.compile(
    r"\b(?:struct|class)\s+(\w+)\s*:\s*(?:public\s+)?(?:std::allocator\s*<[^>{]*>|Base|Alloc\w*)\s*\{"
)


def _body(code: str, brace: int) -> str:
    depth = 0
    for i in range(brace, len(code)):
        depth += (code[i] == "{") - (code[i] == "}")
        if depth == 0:
            return code[brace : i + 1]
    return code[brace:]


def check_allocate_at_least(rel: str, code: str) -> list[str]:
    """Reject an allocator that inherits std::allocator and overrides allocate or deallocate without allocate_at_least.

    libc++ allocates a vector through allocate_at_least, which std::allocator provides (C++23): a derived allocator
    that only overrides allocate would hand out blocks from operator new, and its own deallocate (munmap, VirtualFree)
    would then free heap memory. Define allocate_at_least next to allocate, or do not inherit from std::allocator.
    """
    if not rel.startswith("engine/") or "third_party" in rel:
        return []
    problems = []
    for m in ALLOC_CLASS_RE.finditer(code):
        body = _body(code, m.end() - 1)
        overrides = re.search(r"\b(?:allocate|deallocate)\s*\(", body)
        if overrides and "allocate_at_least" not in body:
            line = code.count("\n", 0, m.start()) + 1
            problems.append(
                f"{rel}:{line}: allocator {m.group(1)} overrides allocate or deallocate without allocate_at_least "
                "(libc++ would take its blocks from operator new); define allocate_at_least beside allocate"
            )
    return problems
