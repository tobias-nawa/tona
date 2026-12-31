# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Isolation gate: shared code stays free of per-architecture branches.

Usage: arch_isolation.py [FILE...]  (no arguments: all tracked files)

This is check C6 of docs/architecture/model-architectures.md. Two rules keep a model architecture from leaking into
code that every architecture shares:

1. Kernel headers of the HIP backend (`mega_op_*.h`, `matvec_*.h`, `mega_kernel.h` under engine/backends/hip/kernels/
   and engine/backends/hip/models/<arch>/) do not name `ArchId` and do not include an architecture header (a model
   module models/<arch>/ or backends/hip/models/<arch>/ other than their own, and the model layer's arch.h,
   model_base.h). A kernel decides
   by its profile (a template parameter), never by asking which model runs: the Coder's machine code must not change
   when another architecture is added.
2. `switch (..arch..)` and `case ArchId::..` appear only where an architecture is mapped to its code: `model_registry.*`
   and `arch.*` in engine/models/, the backend registry in engine/core/ and files named `*factory*`. Everywhere else
   the branch belongs into the architecture's own module, behind an interface (the HIP backend: each model module
   registers itself, backends/hip/runtime/arch_registry.h).

That one model module does not include another is a rule of the layer table (tools/gates/layers.py).
Comments are ignored (they may explain the rule). There is no exception list: move the branch.
"""

import re
import sys

from common import CPP_SUFFIXES, fail_if_empty, gate_files, repo_root, report, strip_cpp_comments

ARCH_SUFFIXES = (*CPP_SUFFIXES, ".cuh", ".mm", ".metal")
KERNEL_HEADER = re.compile(
    r"^engine/backends/(?:"
    r"hip/(?:kernels/(?:[^/]+/)?|models/[^/]+/)(?:mega_op_[^/]+|matvec_[^/]+|mega_kernel)\.h"
    r"|cuda/(?:kernels/(?:[^/]+/)?|models/[^/]+/kernels/)[^/]+\.(?:h|cuh)"
    r"|cuda/models/[^/]+/(?:[^/]*kernels[^/]*|[^/]*_(?:mv|dev)|gemm|attn|ops)\.(?:h|cuh)"
    r"|metal/kernels/(?:models/)?[^/]+\.(?:h|metal)"
    r")$"
)
# The model module a kernel header belongs to: it may include its own module, never another
OWN_MODULE = re.compile(r"^engine/backends/(hip|cuda|metal)/(?:models|arch)/([^/]+)/")
# Where an architecture is mapped to its code: the one `switch` of the model layer, the registry, the factories
MAPPING_FILE = re.compile(
    r"^engine/models/(model_registry|arch)\.[^/]+$|^engine/core/registry\.[^/]+$|/[^/]*factory[^/]*$"
)
# Headers of the model layer that belong to one architecture (or to the architecture mechanism itself)
ARCH_MODEL_HEADERS = {
    "arch.h",
    "model_base.h",
    "qwen4exp.h",
    "qwen35moe.h",
    "nemotron_h_moe.h",
    "inkling2_loop.h",
    "kolibri1.h",
    "ministral3.h",
    "granite_docling.h",
}

INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.M)
SWITCH_HEAD = re.compile(r"\bswitch\s*\(")
SWITCH_OVER_ARCH = re.compile(r"\barch\b|ArchId")
CASE_ARCH = re.compile(r"\bcase\s+(?:\w+::)*ArchId::")
ARCH_COMPARE = re.compile(r"(?:[!=]=\s*(?:\w+::)*ArchId::\w+|\b(?:\w+::)*ArchId::\w+\s*[!=]=)")
SHARED_ARCH_SCOPE = re.compile(r"^engine/(?:core|server|apps|client)/")
ARCH_ID = re.compile(r"\bArchId\b")
# An include of a model module: models/<arch>/ or backends/<b>/models/<arch>/ (chat/ and ref/ are shared, not a model)
ARCH_MODULE = re.compile(r"(?:^|/)models/(?!chat/|ref/)[^/]+/")


def strip_comments(text: str) -> str:
    """Blank comments while keeping string literals and line breaks, so reported line numbers stay right."""
    return strip_cpp_comments(text)


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def is_arch_header(path: str) -> bool:
    return bool(ARCH_MODULE.search(path)) or path.rsplit("/", 1)[-1] in ARCH_MODEL_HEADERS


def kernel_header_problems(f: str, code: str) -> list[str]:
    problems = [
        f"{f}:{line_of(code, m.start())}: kernel header names ArchId (decide by the profile)"
        for m in ARCH_ID.finditer(code)
    ]
    own = OWN_MODULE.match(f)
    mine = (
        (
            f"backends/{own.group(1)}/models/{own.group(2)}/",
            f"backends/{own.group(1)}/arch/{own.group(2)}/",
            f"models/{own.group(2)}/",
        )
        if own
        else ()
    )
    problems += [
        f"{f}:{line_of(code, m.start())}: kernel header includes {m.group(1)} (an architecture header)"
        for m in INCLUDE.finditer(code)
        if is_arch_header(m.group(1)) and not m.group(1).startswith(mine)
    ]
    return problems


def _extract_paren_expr(code: str, open_idx: int) -> str:
    """Return the text inside balanced parentheses starting at open_idx."""
    depth = 0
    for i in range(open_idx, len(code)):
        if code[i] == "(":
            depth += 1
        elif code[i] == ")":
            depth -= 1
            if depth == 0:
                return code[open_idx + 1 : i]
    return code[open_idx + 1 :]


def switch_problems(f: str, code: str) -> list[str]:
    problems = [
        f"{f}:{line_of(code, m.start())}: switch over the architecture outside the mapping files"
        for m in SWITCH_HEAD.finditer(code)
        if SWITCH_OVER_ARCH.search(_extract_paren_expr(code, m.end() - 1))
    ]
    problems += [
        f"{f}:{line_of(code, m.start())}: case ArchId:: outside the mapping files" for m in CASE_ARCH.finditer(code)
    ]
    return problems


def compare_problems(f: str, code: str) -> list[str]:
    if not SHARED_ARCH_SCOPE.match(f) or "/tests/" in f:
        return []
    return [
        f"{f}:{line_of(code, m.start())}: ArchId comparison outside the mapping files"
        for m in ARCH_COMPARE.finditer(code)
    ]


def file_problems(f: str, text: str) -> list[str]:
    code = strip_comments(text)
    problems = []
    if KERNEL_HEADER.match(f):
        problems += kernel_header_problems(f, code)
    if not MAPPING_FILE.search(f):
        problems += switch_problems(f, code)
        problems += compare_problems(f, code)
    return problems


def main() -> int:
    root = repo_root()
    files, explicit = gate_files(sys.argv[1:], ARCH_SUFFIXES)
    files = [f for f in files if f.startswith("engine/")]
    if not explicit:
        fail_if_empty(files, "arch-isolation")
    problems = []
    for f in files:
        with open(root / f, encoding="utf-8", errors="replace") as fh:
            problems += file_problems(f, fh.read())
    return report(
        "arch-isolation",
        problems,
        len(files),
        "Move the per-architecture branch into the architecture's module (docs/architecture/model-architectures.md).",
    )


if __name__ == "__main__":
    sys.exit(main())
