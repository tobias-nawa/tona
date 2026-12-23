# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Rule 17 of tools/gates/cpp_safety.py: hipMemGetInfo is called only in the helper that reads the card.

hipMemGetInfo counts only the calling process: the desktop and other programs are missing from its free figure
(measured: 1,123 MiB held by the desktop, free = total - 68 MiB). A planner that sized buffers from it filled the card.
engine/backends/hip/platform/vram_sysfs.cpp combines it with the amdgpu counters of the card (matched by PCI address);
every other file under engine/backends/hip/ asks that helper (vram_info_sysfs).
"""

import re

SCAN_PREFIX = "engine/backends/hip/"
ALLOWED = ("engine/backends/hip/platform/vram_sysfs.cpp",)
_CALL = re.compile(r"\bhipMemGetInfo\s*\(")


def check_hip_mem_info(rel: str, code: str) -> list[str]:
    """`code` has comments stripped (line numbers kept); a call outside the helper is a problem."""
    if not rel.startswith(SCAN_PREFIX) or rel in ALLOWED:
        return []
    return [
        f"{rel}:{code.count(chr(10), 0, m.start()) + 1}: hipMemGetInfo outside the helper: it does not count the "
        "desktop or other programs; call vram_info_sysfs() (backends/hip/platform/vram_sysfs.h)"
        for m in _CALL.finditer(code)
    ]
