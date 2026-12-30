#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Print the register profile of the gfx1200 kernels of an engine build.

Spills decide how fast the persistent megakernel runs, so this lists VGPRs, SGPRs, spills and scratch per kernel from
the code object metadata of the HIP objects (same tools as scripts/isa-diff.py).

Usage: scripts/kernel-regs.py BUILD_DIR_OR_OBJECT [NAME_FILTER]   (e.g. scripts/kernel-regs.py work/build/w66 k_mega)
       scripts/kernel-regs.py --check BUILD_DIR [ARCH ...]

--check lists every kernel that spills VGPRs, SGPRs or scratch on each release architecture (default gfx1101, gfx1200,
gfx1201; the build must be configured with them in TONA_HIP_ARCHS) and exits 1 when a kernel exceeds its limit. The
default limit is zero. A kernel that has to spill states the limit next to its definition, with the reason:

    // spill-limit: k_name_prefix vgpr=N sgpr=M scratch=B: reason

The prefix matches the demangled kernel name; N, M and B bound the worst architecture and toolchain (the Linux and
Windows compilers spill different kernels). A spill within its limit passes. A limit for a name that no kernel has
fails; one for a kernel that does not spill in this build only prints a note.

For a Windows build, copy its *.obj files (without build.ninja) into a directory and pass that directory. The tools
come from TONA_LLVM_BIN (default: the ROCm LLVM of the repository toolchain); no llvm-readelf is needed. Exit 77: the
build has no product kernels yet (ctest SKIP_RETURN_CODE).
"""

import importlib.util
import re
import sys
import tempfile
from pathlib import Path


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


isa = _load("isa_diff", "isa-diff.py")
notes = _load("amdgpu_notes", "amdgpu_notes.py")
DEMANGLED = {}  # mangled kernel name -> demangled, from llvm-nm of each code object (llvm-cxxfilt is not in every ROCm)

COLUMNS = ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size")
WIDTHS = (6, 6, 8, 8, 9)


def collect_names(co):
    mangled = isa.tool("llvm-nm", "-p", "--defined-only", str(co)).splitlines()
    plain = isa.tool("llvm-nm", "-p", "--defined-only", "-C", str(co)).splitlines()
    for a, b in zip(mangled, plain, strict=True):
        DEMANGLED[a.split(maxsplit=2)[-1]] = b.split(maxsplit=2)[-1]


def demangle(name):
    text = DEMANGLED.get(name, name).replace("(anonymous namespace)::", "")
    return re.sub(r"^(void )?tona::gpu::", "", text)


def short_name(name):
    """Kernel name without the argument list, template arguments kept: 'k_gemm2<256, false>'."""
    text, depth = demangle(name), 0
    for i, ch in enumerate(text):
        depth += ch == "<"
        depth -= ch == ">"
        if ch == "(" and depth == 0:
            return text[:i]
    return text


def profile(build, only=None):
    out = {}
    objects = [Path(build)] if Path(build).is_file() else isa.built_objects(build)
    if only:
        objects = [o for o in objects if any(part in str(o) for part in only)]
    with tempfile.TemporaryDirectory() as t:
        for obj in objects:
            co = isa.code_object(obj, Path(t))
            if co is not None:
                collect_names(co)
                for k, v in notes.kernel_records(co).items():
                    out.setdefault(k, v)
    return out


RELEASE_ARCHS = ("gfx1101", "gfx1200", "gfx1201")
# Objects of the shipped libraries; the probe and test kernels are not part of a release
PRODUCT_DIRS = ("tona_gpu.dir", "tona_vision_hip.dir")
LIMIT = re.compile(r"spill-limit:\s*(\S+)\s+vgpr=(\d+)\s+sgpr=(\d+)\s+scratch=(\d+):\s*(\S.*)")


def declared_limits():
    """Maps kernel name prefix to (vgpr, sgpr, scratch) from the spill-limit comments in the HIP backend sources."""
    out = {}
    for src in sorted((Path(__file__).resolve().parent.parent / "engine/backends/hip").rglob("*")):
        if src.suffix in (".hip", ".h", ".cpp"):
            for m in LIMIT.finditer(src.read_text(errors="replace")):
                out[m.group(1)] = tuple(int(m.group(i)) for i in (2, 3, 4))
    return out


def spills(row):
    return (
        int(row.get("vgpr_spill_count", 0)),
        int(row.get("sgpr_spill_count", 0)),
        int(row.get("private_segment_fixed_size", 0)),
    )


def _product_filter(build):
    path = Path(build)
    if path.is_file():
        return None
    if (path / "build.ninja").is_file() or any(any(path.rglob(d)) for d in PRODUCT_DIRS):
        return PRODUCT_DIRS
    return None


def worst_spills(build, archs):
    """(rows, worst): every spilling kernel per architecture, and the worst (vgpr, sgpr, scratch) per kernel name."""
    rows, worst = [], {}
    only = _product_filter(build)
    for arch in archs:
        isa.TARGET = f"hipv4-amdgcn-amd-amdhsa--{arch}"
        for name, row in profile(build, only).items():
            sp, short = spills(row), short_name(name)
            worst[short] = tuple(max(a, b) for a, b in zip(worst.get(short, (0, 0, 0)), sp, strict=True))
            if any(sp):
                rows.append((arch, short, sp))
    return rows, worst


def limit_of(short, limits):
    prefix = max((p for p in limits if short.startswith(p)), key=len, default=None)
    return limits.get(prefix, (0, 0, 0))


def violations(worst, limits):
    bad = [
        f"{short}: spills {sp}, limit {limit_of(short, limits)}"
        for short, sp in sorted(worst.items())
        if any(a > b for a, b in zip(sp, limit_of(short, limits), strict=True))
    ]
    for prefix in sorted(limits):
        matching = [sp for short, sp in worst.items() if short.startswith(prefix)]
        if not matching:
            bad.append(f"stale spill-limit for {prefix}: no kernel of that name")
        elif not any(any(sp) for sp in matching):
            print(f"note: {prefix} has a spill-limit but does not spill in this build (another toolchain may)")
    return bad


def check(build, archs):
    rows, worst = worst_spills(build, archs)
    if not worst:
        print("no product kernels in the build yet (ctest skips)")
        return 77
    print(f"{'arch':<8}{'kernel':<56}{'vspill':>8}{'sspill':>8}{'scratch':>9}")
    for arch, short, sp in sorted(rows):
        print(f"{arch:<8}{short[:55]:<56}{sp[0]:>8}{sp[1]:>8}{sp[2]:>9}")
    bad = violations(worst, declared_limits())
    print("\n".join(bad) if bad else "no kernel spills beyond its stated limit")
    return 1 if bad else 0


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--check":
        sys.exit(check(sys.argv[2], tuple(sys.argv[3:]) or RELEASE_ARCHS))
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    pattern = re.compile(sys.argv[2] if len(sys.argv) == 3 else ".")
    rows = {demangle(k): v for k, v in profile(sys.argv[1]).items()}
    print(f"{'kernel':<48}{'VGPR':>6}{'SGPR':>6}{'vspill':>8}{'sspill':>8}{'scratch':>9}")
    for name in sorted(rows):
        if pattern.search(name):
            r = rows[name]
            short = name.split("(")[0]
            cells = "".join(f"{r.get(c, '-'):>{w}}" for c, w in zip(COLUMNS, WIDTHS, strict=True))
            print(f"{short[:47]:<48}{cells}")


if __name__ == "__main__":
    main()
