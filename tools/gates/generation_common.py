# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Shared by the iOS and Android generation gates: which functions count as a generation check."""

import re


def call_pattern(names: set[str]) -> "re.Pattern[str] | None":
    """Matches a call of any of the names; definitions (`func name(`, `fun name(`) are not calls."""
    if not names:
        return None
    alt = "|".join(sorted(map(re.escape, names)))
    return re.compile(rf"(?<!func )(?<!fun )(?<![\w])(?:{alt})\s*\(")


def close_over_calls(bodies: dict[str, str], seeds: set[str]) -> set[str]:
    """`seeds` plus every name in `bodies` whose body calls a name already in the set.

    A helper that only delegates to a check is a check too; the loop runs until nothing is added, so chains of any
    length resolve, and recursion cannot loop because names are only ever added.
    """
    found = set(seeds)
    while True:
        pattern = call_pattern(found)
        added = {n for n, body in bodies.items() if n not in found and pattern and pattern.search(body)}
        if not added:
            return found
        found |= added
