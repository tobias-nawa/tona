# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""HIP memory gate: hipMemGetInfo is called only in the helper that reads the card.

Usage: hip_mem_info.py [FILE...]  (no arguments: all tracked C++/HIP files under engine/backends/hip/)

hipMemGetInfo counts only the calling process: the desktop and other programs are missing from its free figure
(measured: 1,123 MiB held by the desktop, free = total - 68 MiB). A planner that sized buffers from it filled the card.
engine/backends/hip/platform/vram_sysfs.cpp combines it with the amdgpu counters of the card (matched by PCI address);
every other file asks that helper (vram_info_sysfs).
"""

import re
import sys

from common import CPP_SUFFIXES, fail_if_empty, gate_files, repo_root, report

SCAN_PREFIX = "engine/backends/hip/"
ALLOWED = ("engine/backends/hip/platform/vram_sysfs.cpp",)
CALL_RE = re.compile(r"\bhipMemGetInfo\s*\(")
COMMENT_RE = re.compile(r"//.*|/\*.*?\*/", re.S)


def check_file(rel: str, text: str) -> list[str]:
    if rel in ALLOWED:
        return []
    code = COMMENT_RE.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)
    return [
        f"{rel}:{code.count(chr(10), 0, m.start()) + 1}: hipMemGetInfo outside the helper (use vram_info_sysfs())"
        for m in CALL_RE.finditer(code)
    ]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = repo_root()
    files, explicit = gate_files(args, (*CPP_SUFFIXES, ".hip"))
    files = [f for f in files if f.startswith(SCAN_PREFIX)]
    if not explicit:
        fail_if_empty(files, "hip-mem-info")
    problems: list[str] = []
    for rel in files:
        problems += check_file(rel, (root / rel).read_text(encoding="utf-8", errors="replace"))
    hint = "Call vram_info_sysfs() from backends/hip/platform/vram_sysfs.h: it counts the desktop and other programs."
    return report("hip-mem-info", problems, len(files), hint)


if __name__ == "__main__":
    sys.exit(main())
