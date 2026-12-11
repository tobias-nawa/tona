# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regression checks for the Windows HIP release build (issue #795)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HIP_SUFFIXES = (".h", ".hpp", ".cpp", ".hip")
LITERAL_CONTAINS = re.compile(r"\.contains\s*\(\s*[\"']")
STRING_DECL = re.compile(r"\bstd::(?:string|string_view)\b(?:\s+const|\s*[&*])*\s+([A-Za-z_][A-Za-z0-9_]*)\b")
BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
LINE_COMMENT = re.compile(r"//[^\n]*")


def _hip_blocks(script_text: str) -> list[str]:
    return re.findall(r'^if \[ "\$variant" = hip \]; then\n(.*?)\nfi$', script_text, re.MULTILINE | re.DOTALL)


def _strip_comments(source: str) -> str:
    return LINE_COMMENT.sub("", BLOCK_COMMENT.sub("", source))


def _string_contains_hits(text: str, label: str) -> list[str]:
    cleaned = _strip_comments(text)
    string_vars = set(STRING_DECL.findall(cleaned))
    var_pat = (
        re.compile(r"(?<![.\->:])\b(?:" + "|".join(re.escape(v) for v in sorted(string_vars)) + r")\.contains\s*\(")
        if string_vars
        else None
    )
    hits: list[str] = []
    for lineno, line in enumerate(cleaned.splitlines(), 1):
        if LITERAL_CONTAINS.search(line) or (var_pat is not None and var_pat.search(line)):
            hits.append(f"{label}:{lineno}: {line.strip()}")
    return hits


def test_release_build_windows_hip_sets_c_compiler_and_checks_clang() -> None:
    script = (ROOT / "scripts/release-build-windows.sh").read_text(encoding="utf-8")
    blocks = _hip_blocks(script)
    assert len(blocks) == 2, f"expected preflight and build HIP blocks, found {len(blocks)}"
    preflight, build = blocks

    for compiler in ("amdclang++.exe", "clang.exe", "clang++.exe"):
        assert f'[ -x "$ROCM_PATH/lib/llvm/bin/{compiler}" ]' in preflight, (
            f"missing preflight check for {compiler} in scripts/release-build-windows.sh"
        )

    assert "build_variant windows-x86_64-hip" in build
    for flag in (
        '"-DCMAKE_C_COMPILER=$rocm/lib/llvm/bin/clang.exe"',
        '"-DCMAKE_CXX_COMPILER=$rocm/lib/llvm/bin/clang++.exe"',
        '"-DCMAKE_HIP_COMPILER=$rocm/lib/llvm/bin/amdclang++.exe"',
    ):
        assert flag in build, f"missing {flag} in Windows HIP build_variant call"


def test_hip_backend_has_no_cpp23_string_contains() -> None:
    hip_dir = ROOT / "engine/backends/hip"
    hits: list[str] = []
    for path in sorted(hip_dir.rglob("*")):
        if path.is_file() and path.suffix in HIP_SUFFIXES:
            rel = path.relative_to(ROOT).as_posix()
            hits.extend(_string_contains_hits(path.read_text(encoding="utf-8", errors="replace"), rel))
    assert not hits, (
        "Windows HIP compiles with CMAKE_HIP_STANDARD 20; replace std::string/std::string_view .contains() "
        "with .find(...) != npos:\n" + "\n".join(hits)
    )


def test_string_contains_detector_catches_strings_and_ignores_containers() -> None:
    sample = (
        "bool f(std::string_view s, std::string_view sub) { return s.contains(sub); }\n"
        "bool g(const std::string& name) { return !name.contains('-'); }\n"
        "bool h(const Cache& c, const std::set<int>& seen, int e) { return c.where.contains(e) || seen.contains(e); }\n"
    )
    hits = _string_contains_hits(sample, "sample.cpp")
    assert len(hits) == 2
    assert "sample.cpp:1:" in hits[0]
    assert "sample.cpp:2:" in hits[1]
