# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regression checks keeping release build scripts, workflows, and CMake release flags in sync."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _extract_job_block(workflow: Path, job: str) -> str:
    text = workflow.read_text(encoding="utf-8")
    m = re.search(rf"^  {re.escape(job)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)", text, re.MULTILINE | re.DOTALL)
    assert m, f"job {job!r} not found in {workflow}"
    return m.group(1)


def _macos_macho_assets() -> set[str]:
    script = (ROOT / "scripts/release-build-macos.sh").read_text(encoding="utf-8")
    prefix_match = re.search(r"^p=([A-Za-z0-9_.-]+)$", script, re.MULTILINE)
    assert prefix_match, "platform prefix p=... not found in scripts/release-build-macos.sh"
    prefix = prefix_match.group(1)

    macho: set[str] = set()
    for asset_raw, _dst, mode in re.findall(r"^add_file\s+\S+\s+(\S+)\s+(\S+)\s+(\d{4})\b", script, re.MULTILINE):
        asset = asset_raw.replace("$p", prefix)
        if mode == "0755" or asset.endswith(".dylib"):
            macho.add(asset)
    assert macho, "no macOS Mach-O assets parsed from scripts/release-build-macos.sh"
    return macho


def _windows_exe_assets() -> set[str]:
    script = (ROOT / "scripts/release-build-windows.sh").read_text(encoding="utf-8")
    variants = re.findall(r"^\s*build_variant\s+([A-Za-z0-9_.-]+)\s+", script, re.MULTILINE)
    assert variants, "no build_variant calls parsed from scripts/release-build-windows.sh"

    templates = re.findall(r'^\s*add_file\s+"\$p"\s+\S+\s+"\$p-([^"]+\.exe)"\s+', script, re.MULTILINE)
    assert templates, "no Windows .exe add_file calls parsed from scripts/release-build-windows.sh"

    return {f"{variant}-{name}" for variant in variants for name in templates}


def test_every_macos_macho_asset_is_signed_and_notarized() -> None:
    built_macho = _macos_macho_assets()
    assert "macos-arm64-tona-agent" in built_macho
    assert "macos-arm64-tona-parse" in built_macho
    assert "macos-arm64-libpdfium.dylib" in built_macho
    for name in (
        "macos-arm64-libtranscribe.dylib",
        "macos-arm64-libggml.dylib",
        "macos-arm64-libggml-base.dylib",
        "macos-arm64-libggml-cpu.dylib",
        "macos-arm64-libggml-metal.dylib",
    ):
        assert name in built_macho

    macos_job = _extract_job_block(ROOT / ".github/workflows/release.yml", "build-macos")
    notary_match = re.search(r"^\s*for bin in ([^;]+);\s*do$", macos_job, re.MULTILINE)
    assert notary_match, "notarization binary loop not found in build-macos"
    notarized = set(notary_match.group(1).split())
    assert notarized == built_macho, (
        f"macOS notarization list drift: missing={sorted(built_macho - notarized)}, "
        f"extra={sorted(notarized - built_macho)}"
    )

    script = (ROOT / "scripts/release-build-macos.sh").read_text(encoding="utf-8")
    sign_match = re.search(
        r'codesign --force --timestamp --options runtime --sign "\$APPLE_SIGNING_IDENTITY" \\\n\s*(.+)', script
    )
    assert sign_match, "Developer ID codesign command not found in scripts/release-build-macos.sh"
    signed = {tok.strip('"').replace("$out/$p-", "macos-arm64-") for tok in sign_match.group(1).split()}
    assert signed == built_macho


def test_windows_exe_count_and_dry_run_match_release_build_windows() -> None:
    built_exes = _windows_exe_assets()
    assert "windows-x86_64-tona-agent.exe" in built_exes
    assert "windows-x86_64-cuda-tona-agent.exe" in built_exes
    assert "windows-x86_64-hip-tona-agent.exe" in built_exes
    assert "windows-x86_64-tona-parse.exe" in built_exes
    assert "windows-x86_64-cuda-tona-parse.exe" in built_exes
    assert "windows-x86_64-hip-tona-parse.exe" in built_exes

    cpu_cuda_exes = {exe for exe in built_exes if not exe.startswith("windows-x86_64-hip-")}
    hip_exes = {exe for exe in built_exes if exe.startswith("windows-x86_64-hip-")}

    windows_job = _extract_job_block(ROOT / ".github/workflows/release.yml", "build-windows")
    count_match = re.search(r"\$bins\.Count\s+-ne\s+(\d+)", windows_job)
    assert count_match, "Windows binary count assertion not found in build-windows"
    # 10 .exe binaries + 2 pdfium.dll + 24 transcribe/ggml DLLs (CPU + CUDA)
    assert int(count_match.group(1)) == len(cpu_cuda_exes) + 2 + 24, (
        f"release.yml build-windows expects {count_match.group(1)} binaries, "
        f"but release-build-windows.sh builds {len(cpu_cuda_exes)} .exe + 2 pdfium.dll + 24 transcribe/ggml DLLs"
    )
    assert "files-folder-filter: exe,dll" in windows_job

    hip_job = _extract_job_block(ROOT / ".github/workflows/release.yml", "build-windows-hip")
    hip_count = re.search(r"\$bins\.Count\s+-ne\s+(\d+)", hip_job)
    assert hip_count, "Windows HIP binary count assertion not found in build-windows-hip"
    # 5 .exe binaries + libomp.dll + pdfium.dll + 12 transcribe/ggml DLLs
    assert int(hip_count.group(1)) == len(hip_exes) + 2 + 12
    assert "files-folder-filter: exe,dll" in hip_job

    manifest_job = _extract_job_block(ROOT / ".github/workflows/release.yml", "manifest")
    assert "release-assets-windows-hip" in manifest_job
    assert "parts/windows-hip" in manifest_job

    dry_run_job = _extract_job_block(ROOT / ".github/workflows/tests.yml", "release-build-windows")
    for_match = re.search(r"^\s*for f in ([^;]+);\s*do$", dry_run_job, re.MULTILINE)
    assert for_match, "asset loop not found in tests.yml release-build-windows"
    checked_assets = set(for_match.group(1).split())
    missing = cpu_cuda_exes - checked_assets
    assert not missing, f"tests.yml release-build-windows dry run is missing Windows .exe assets: {sorted(missing)}"


def _cmake_if_block(cmake: str, condition: str) -> str:
    lines = cmake.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == f"if({condition})"), None)
    assert start is not None, f"if({condition}) not found in engine/CMakeLists.txt"
    depth = 0
    block: list[str] = []
    for line in lines[start:]:
        stripped = line.strip()
        if re.match(r"^if\s*\(", stripped):
            depth += 1
        elif re.match(r"^endif\s*\(", stripped):
            depth -= 1
            if depth == 0:
                return "\n".join(block)
        block.append(line)
    raise AssertionError(f"unterminated if({condition}) in engine/CMakeLists.txt")


def test_macos_release_build_enables_tona_release_and_guards_elf_flags() -> None:
    macos_script = (ROOT / "scripts/release-build-macos.sh").read_text(encoding="utf-8")
    assert "-DTONA_RELEASE=ON" in macos_script

    cmake = (ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")
    elf_block = _cmake_if_block(cmake, "NOT APPLE")
    assert "-Wl,--build-id=sha1" in elf_block
    assert "$ORIGIN/../lib" in elf_block
