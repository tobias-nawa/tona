# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regression checks keeping release build scripts, workflows, and CMake release flags in sync."""

import hashlib
import json
import re
import subprocess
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
    for forbidden in ("macos-arm64-libomp.dylib", "macos-arm64-libtranscribe.dylib", "macos-arm64-libggml.dylib"):
        assert forbidden not in built_macho

    macos_job = _extract_job_block(ROOT / ".github/workflows/release.yml", "build-macos-metal")
    notary_match = re.search(r"^\s*for bin in ([^;]+);\s*do$", macos_job, re.MULTILINE)
    assert notary_match, "notarization binary loop not found in build-macos-metal"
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

    cpu_exes = {
        exe
        for exe in built_exes
        if not exe.startswith("windows-x86_64-cuda-") and not exe.startswith("windows-x86_64-hip-")
    }
    cuda_exes = {exe for exe in built_exes if exe.startswith("windows-x86_64-cuda-")}
    hip_exes = {exe for exe in built_exes if exe.startswith("windows-x86_64-hip-")}

    for job_name, exes in (("build-windows-cpu", cpu_exes), ("build-windows-cuda", cuda_exes)):
        win_job = _extract_job_block(ROOT / ".github/workflows/release.yml", job_name)
        count_match = re.search(r"\$bins\.Count\s+-ne\s+(\d+)", win_job)
        assert count_match, f"Windows binary count assertion not found in {job_name}"
        # 5 .exe binaries + 1 pdfium.dll
        assert int(count_match.group(1)) == len(exes) + 1, (
            f"release.yml {job_name} expects {count_match.group(1)} binaries, "
            f"but release-build-windows.sh builds {len(exes)} .exe + 1 pdfium.dll"
        )
        assert "files-folder-filter: exe,dll" in win_job

    hip_job = _extract_job_block(ROOT / ".github/workflows/release.yml", "build-windows-hip")
    hip_count = re.search(r"\$bins\.Count\s+-ne\s+(\d+)", hip_job)
    assert hip_count, "Windows HIP binary count assertion not found in build-windows-hip"
    # 5 .exe binaries + libomp.dll + pdfium.dll
    assert int(hip_count.group(1)) == len(hip_exes) + 2
    assert "files-folder-filter: exe,dll" in hip_job

    manifest_job = _extract_job_block(ROOT / ".github/workflows/release.yml", "manifest")
    for art, part in (
        ("release-assets-windows-cpu", "parts/windows-cpu"),
        ("release-assets-windows-cuda", "parts/windows-cuda"),
        ("release-assets-windows-hip", "parts/windows-hip"),
    ):
        assert art in manifest_job
        assert part in manifest_job

    dry_run_job = _extract_job_block(ROOT / ".github/workflows/tests.yml", "release-build-windows")
    for_match = re.search(r"^\s*for f in ([^;]+);\s*do$", dry_run_job, re.MULTILINE)
    assert for_match, "asset loop not found in tests.yml release-build-windows"
    checked_assets = set(for_match.group(1).split())
    missing = (cpu_exes | cuda_exes) - checked_assets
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
    assert "libomp" not in macos_script

    cmake = (ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")
    elf_block = _cmake_if_block(cmake, "NOT APPLE")
    assert "-Wl,--build-id=sha1" in elf_block
    assert "$ORIGIN/../lib" in elf_block


def test_windows_utf8_manifest_and_opus_static_runtime_cover_hip() -> None:
    cmake = (ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")
    assert "function(tona_embed_win32_manifest target)" in cmake
    assert "-Wl,/MANIFEST:EMBED" in cmake
    assert "-Wl,/MANIFESTINPUT:${PROJECT_SOURCE_DIR}/base/utf8.manifest" in cmake

    apps = (ROOT / "engine/apps/module.cmake").read_text(encoding="utf-8")
    assert "tona_embed_win32_manifest(tona-server)" in apps
    client = (ROOT / "engine/client/module.cmake").read_text(encoding="utf-8")
    assert "tona_embed_win32_manifest(tona)" in client

    audio = (ROOT / "engine/media/audio/module.cmake").read_text(encoding="utf-8")
    assert "if(WIN32 AND TONA_RELEASE)" in audio
    assert "OPUS_STATIC_RUNTIME ON" in audio

    win_script = (ROOT / "scripts/release-build-windows.sh").read_text(encoding="utf-8")
    assert "--check-utf8-manifest" in win_script


def test_linux_release_builds_link_static_openssl_and_check_needed_libs() -> None:
    for rel_path in ("scripts/release-build.sh", "scripts/release-build-linux-cuda.sh"):
        script = (ROOT / rel_path).read_text(encoding="utf-8")
        assert "-DOPENSSL_USE_STATIC_LIBS=TRUE" in script
        assert 'release_needed.py" --runpath-only "$engine_build/tona"' not in script
        assert 'release_needed.py" --runpath-only "$out/linux-x86_64-tona"' not in script
        assert 'release_needed.py" --runpath-only "$out/$p-tona"' not in script
    cuda_script = (ROOT / "scripts/release-build-linux-cuda.sh").read_text(encoding="utf-8")
    assert "libgomp.so.1" not in cuda_script
    for job_name in ("build-linux-hip", "build-linux-cuda"):
        job = _extract_job_block(ROOT / ".github/workflows/release.yml", job_name)
        assert "scripts/ci-openssl-linux.sh" in job
        assert "libssl-dev" not in job


def test_linux_bootstrap_tona_emitted_only_by_reproducible_release_build() -> None:
    install_sh = (ROOT / "scripts/install.sh").read_text(encoding="utf-8")
    linux_match = re.search(r'Linux:x86_64\)\s+asset="([^"]+)"', install_sh)
    assert linux_match, "Linux:x86_64 asset assignment not found in scripts/install.sh"
    bootstrap_asset = linux_match.group(1)
    assert bootstrap_asset == "linux-x86_64-tona"

    hip_script = (ROOT / "scripts/release-build.sh").read_text(encoding="utf-8")
    assert f'add_program "$engine_build/tona" {bootstrap_asset} bin/tona' in hip_script
    assert 'add_program "$engine_build/tona" "$p-tona" bin/tona' not in hip_script

    cuda_script = (ROOT / "scripts/release-build-linux-cuda.sh").read_text(encoding="utf-8")
    assert 'add_program "$engine_build/tona" "$p-tona" bin/tona' in cuda_script
    assert f'add_program "$engine_build/tona" "{bootstrap_asset}"' not in cuda_script
    assert f'add_program "$engine_build/tona" {bootstrap_asset}' not in cuda_script
    assert f'"$out/{bootstrap_asset}"' not in cuda_script

    build_job = _extract_job_block(ROOT / ".github/workflows/release.yml", "build-linux-hip")
    container_match = re.search(r"^\s*container:\s*(\S+)$", build_job, re.MULTILINE)
    assert container_match, "pinned container not found in release.yml build-linux-hip job"
    verify_script = (ROOT / "scripts/release-verify-build.sh").read_text(encoding="utf-8")
    assert f'RELEASE_CONTAINER="{container_match.group(1)}"' in verify_script
    assert "release-build.sh" in verify_script
    assert bootstrap_asset in verify_script

    release_doc = (ROOT / "docs/maintain/release.md").read_text(encoding="utf-8")
    assert "compares SHA-256 of every Linux asset" not in release_doc
    assert "`linux-x86_64-hip-tona`" not in release_doc
    assert "`linux-x86_64-cuda-tona`" in release_doc


def test_release_merge_joins_linux_hip_bootstrap_and_cuda_without_collision(tmp_path: Path) -> None:
    part_hip, part_cuda, merged = tmp_path / "linux-hip", tmp_path / "linux-cuda", tmp_path / "merged"
    for d in (part_hip, part_cuda):
        d.mkdir()
    for name, content in (
        ("tona-server", b"hip server\n"),
        ("linux-x86_64-tona", b"universal linux bootstrap\n"),
    ):
        (part_hip / name).write_bytes(content)
    for name, content in (
        ("linux-x86_64-cuda-tona-server", b"cuda server\n"),
        ("linux-x86_64-cuda-tona", b"cuda tona\n"),
    ):
        (part_cuda / name).write_bytes(content)
    for part_dir, specs in (
        (
            part_hip,
            [
                "tona-server:bin/tona-server:0755:linux-x86_64-hip",
                "linux-x86_64-tona:bin/tona:0755:linux-x86_64-hip",
            ],
        ),
        (
            part_cuda,
            [
                "linux-x86_64-cuda-tona-server:bin/tona-server:0755:linux-x86_64-cuda",
                "linux-x86_64-cuda-tona:bin/tona:0755:linux-x86_64-cuda",
            ],
        ),
    ):
        subprocess.run(
            [
                "python3",
                str(ROOT / "scripts/release_manifest.py"),
                "create",
                "--dir",
                str(part_dir),
                "--output",
                str(part_dir / "manifest.json"),
                "--version",
                "1.0.0",
                "--seq",
                "1",
                "--expires-days",
                "180",
                "--source-date-epoch",
                "1793836800",
                "--commit",
                "a" * 40,
                "--changelog",
                "Release 1.0.0",
                *[arg for spec in specs for arg in ("--file", spec)],
            ],
            check=True,
        )

    subprocess.run(
        ["bash", str(ROOT / "scripts/release-merge.sh"), str(merged), str(part_hip), str(part_cuda)],
        check=True,
    )
    manifest = json.loads((merged / "manifest.json").read_text(encoding="utf-8"))
    by_plat = {(e["platform"], e["path"]): e["asset"] for e in manifest["files"]}
    assert by_plat[("linux-x86_64-hip", "bin/tona")] == "linux-x86_64-tona"
    assert by_plat[("linux-x86_64-cuda", "bin/tona")] == "linux-x86_64-cuda-tona"
    sums = (merged / "SHA256SUMS").read_text(encoding="utf-8")
    assert "  linux-x86_64-tona\n" in sums
    assert "  linux-x86_64-cuda-tona\n" in sums
    sbom = json.loads((merged / "tona-sbom.spdx.json").read_text(encoding="utf-8"))
    sbom_names = {pkg["name"] for pkg in sbom["packages"]}
    assert {"linux-x86_64-tona", "linux-x86_64-cuda-tona"} <= sbom_names


def test_linux_openssl_is_reproducible_across_ci_and_verify_build() -> None:
    openssl_script = (ROOT / "scripts/ci-openssl-linux.sh").read_text(encoding="utf-8")
    assert "SOURCE_DATE_EPOCH" in openssl_script
    assert "canonical_prefix=/opt/tona-openssl" in openssl_script
    assert '"--prefix=$canonical_prefix"' in openssl_script
    assert 'make DESTDIR="$work/destdir" install_sw' in openssl_script
    assert "export ZERO_AR_DATE=1" in openssl_script

    expected_args = "ci-openssl-linux.sh /var/tmp/tona-openssl /var/tmp/tona-openssl-build"
    for job_name in ("build-linux-hip", "build-linux-cuda"):
        job = _extract_job_block(ROOT / ".github/workflows/release.yml", job_name)
        assert "SOURCE_DATE_EPOCH=$(git log -1 --format=%ct HEAD)" in job
        assert "export SOURCE_DATE_EPOCH" in job
        assert f"scripts/{expected_args}" in job
        assert 'echo "OPENSSL_ROOT_DIR=/var/tmp/tona-openssl" >> "$GITHUB_ENV"' in job

    verify_script = (ROOT / "scripts/release-verify-build.sh").read_text(encoding="utf-8")
    assert "SOURCE_DATE_EPOCH=$(git -C /src log -1 --format=%ct HEAD)" in verify_script
    assert "export SOURCE_DATE_EPOCH" in verify_script
    assert f"/src/scripts/{expected_args}" in verify_script
    assert "OPENSSL_ROOT_DIR=/var/tmp/tona-openssl" in verify_script

    cmake = (ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")
    release_block = _cmake_if_block(cmake, "NOT APPLE")
    assert "-ffile-prefix-map=${OPENSSL_ROOT_DIR}=/openssl" in release_block


def test_all_release_build_jobs_need_hw_preflight() -> None:
    workflow = ROOT / ".github/workflows/release.yml"
    for job_name in (
        "build-linux-hip",
        "build-linux-cuda",
        "build-macos-metal",
        "build-windows-cpu",
        "build-windows-cuda",
        "build-windows-hip",
    ):
        job = _extract_job_block(workflow, job_name)
        assert "    needs: hw-preflight\n" in job, f"release.yml job {job_name!r} is missing needs: hw-preflight"
        assert "    environment: release\n" in job, f"release.yml job {job_name!r} is missing environment: release"
        if job_name.startswith("build-linux-"):
            assert "secrets." not in job, f"release.yml Linux job {job_name!r} must not reference secrets"


def test_desktop_release_workflow_is_decoupled_from_mobile() -> None:
    workflow_text = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    assert "\n  build-android:\n" not in workflow_text
    assert "ANDROID_KEYSTORE" not in workflow_text

    manifest_job = _extract_job_block(ROOT / ".github/workflows/release.yml", "manifest")
    assert "build-android" not in manifest_job
    assert "release-assets-android" not in manifest_job
    assert "parts/android" not in manifest_job
    assert "--extra-dir parts/android" not in manifest_job

    sign_script = (ROOT / "scripts/release-sign.sh").read_text(encoding="utf-8")
    assert "tona-android-" not in sign_script


def _write_part_manifest(part_dir: Path, file_spec: str) -> None:
    subprocess.run(
        [
            "python3",
            str(ROOT / "scripts/release_manifest.py"),
            "create",
            "--dir",
            str(part_dir),
            "--output",
            str(part_dir / "manifest.json"),
            "--version",
            "1.0.0",
            "--seq",
            "1",
            "--expires-days",
            "180",
            "--source-date-epoch",
            "1793836800",
            "--commit",
            "a" * 40,
            "--changelog",
            "Release 1.0.0",
            "--file",
            file_spec,
        ],
        check=True,
    )


def test_release_merge_includes_standalone_android_apk_in_sums_and_sbom(tmp_path: Path) -> None:
    part_a, part_b, part_android, merged = (
        tmp_path / "linux",
        tmp_path / "mac",
        tmp_path / "android",
        tmp_path / "merged",
    )
    for d in (part_a, part_b, part_android):
        d.mkdir()
    (part_a / "tona-server").write_bytes(b"linux server\n")
    (part_b / "macos-arm64-tona-server").write_bytes(b"mac server\n")
    apk_bytes = b"PK\x03\x04fake-android-release-apk\n"
    (part_android / "tona-android-1.0.0.apk").write_bytes(apk_bytes)
    _write_part_manifest(part_a, "tona-server:bin/tona-server:0755:linux-x86_64-hip")
    _write_part_manifest(part_b, "macos-arm64-tona-server:bin/tona-server:0755:macos-arm64")

    subprocess.run(
        [
            "bash",
            str(ROOT / "scripts/release-merge.sh"),
            str(merged),
            "--extra-dir",
            str(part_android),
            str(part_a),
            str(part_b),
        ],
        check=True,
    )

    apk_sha = hashlib.sha256(apk_bytes).hexdigest()
    sums = (merged / "SHA256SUMS").read_text(encoding="utf-8")
    assert f"{apk_sha}  tona-android-1.0.0.apk" in sums

    manifest = json.loads((merged / "manifest.json").read_text(encoding="utf-8"))
    assert all(entry["asset"] != "tona-android-1.0.0.apk" for entry in manifest["files"])

    sbom = json.loads((merged / "tona-sbom.spdx.json").read_text(encoding="utf-8"))
    apk_pkg = next(p for p in sbom["packages"] if p["name"] == "tona-android-1.0.0.apk")
    assert apk_pkg["checksums"] == [{"algorithm": "SHA256", "checksumValue": apk_sha}]
    assert {
        "spdxElementId": "SPDXRef-Tona-Release",
        "relationshipType": "CONTAINS",
        "relatedSpdxElement": apk_pkg["SPDXID"],
    } in sbom["relationships"]
