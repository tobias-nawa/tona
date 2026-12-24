# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""A compile database with one entry per distinct command of a file, for clang-tidy.

The engine compiles its server sources again for each test program (up to 41 entries of the same command per file),
and clang-tidy checks a file once per entry. Entries that differ in more than their output paths stay.
"""

import json
import shlex
import shutil
from pathlib import Path

REDUCED_DIR = "tidy-db"  # under the build directory, next to the database it was made from
OUTPUT_OPTIONS = ("-o", "-MF", "-MT", "-MQ")  # the options whose value only names an output


def without_outputs(entry: dict) -> tuple[str, ...]:
    """All arguments of the entry except the output options and their values; both entry forms."""
    args = entry.get("arguments") or shlex.split(entry["command"])
    kept: list[str] = []
    skip = False
    for arg in args:
        if skip:
            skip = False
        elif arg in OUTPUT_OPTIONS:
            skip = True
        else:
            kept.append(arg)
    return tuple(kept)


def reduced_database(build: Path) -> Path:
    """Writes the reduced database under `build` and returns its directory (the CMakeCache is copied along)."""
    entries = json.loads((build / "compile_commands.json").read_text())
    distinct: dict[tuple, dict] = {}
    for entry in entries:
        distinct.setdefault((entry["file"], entry["directory"], without_outputs(entry)), entry)
    out = build / REDUCED_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "compile_commands.json").write_text(json.dumps(list(distinct.values())))
    if (build / "CMakeCache.txt").is_file():
        shutil.copy(build / "CMakeCache.txt", out / "CMakeCache.txt")
    return out
