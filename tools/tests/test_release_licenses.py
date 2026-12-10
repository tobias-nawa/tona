# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""release/licenses/ and all four release-build scripts: what every platform's LICENSES.txt must contain."""

import hashlib
import re

import pytest
from conftest import ROOT

LICENSES = ROOT / "release/licenses"
# Vendored in the order release-build.sh concatenates them (after overview.txt)
VENDORED = ["llvm-LICENSE.TXT", "llvm-third-party.txt", "rocm-extra.txt", "rocm-sysdeps.txt"]
SCRIPT = (ROOT / "scripts/release-build.sh").read_text(encoding="utf-8")
ALL_RELEASE_SCRIPTS = [
    "scripts/release-build.sh",
    "scripts/release-build-linux-cuda.sh",
    "scripts/release-build-macos.sh",
    "scripts/release-build-windows.sh",
]

# One marker per licence that the shipped ROCm runtime binaries make mandatory
MARKERS = [
    "Apache License",
    "LLVM Exceptions",
    "University of Illinois/NCSA",
    "Igor Sysoev",
    "Serge Lamikhov-Center",
    "Google Inc.",
    "Henry Spencer",
    "Unicode, Inc.",
    "Yann Collet",
    "Victor Zverovich",
]


def assembled() -> str:
    """The part of rocm-*-LICENSES.txt that comes from the repository (the wheel files follow it in the release)."""
    return "\n".join((LICENSES / name).read_text(encoding="utf-8") for name in ["overview.txt", *VENDORED])


@pytest.mark.parametrize("marker", MARKERS)
def test_marker_present(marker):
    assert marker in assembled()


def test_lgpl3_carries_gpl3_and_self_contained_source_offer():
    """LGPL-3.0 section 4(b) requires accompanying GPL-3.0 text, and source offers must not point to repo-only paths."""
    sysdeps = (LICENSES / "rocm-sysdeps.txt").read_text(encoding="utf-8")
    assert "GNU LESSER GENERAL PUBLIC LICENSE" in sysdeps
    assert re.search(r"GNU GENERAL PUBLIC LICENSE\s+Version 3", sysdeps)
    assert "Written offer" in sysdeps
    assert "docs/maintain/release.md" not in sysdeps
    # Guard against stray packages from AMD's omnibus NOTICES.txt
    for forbidden in ("rocgdb", "GNU Bash", "binutils"):
        assert forbidden not in assembled()


def test_llvm_license_is_the_upstream_file():
    digest = hashlib.sha256((LICENSES / "llvm-LICENSE.TXT").read_bytes()).hexdigest()
    assert digest == "8d85c1057d742e597985c7d4e6320b015a9139385cff4cbae06ffc0ebe89afee"


def test_openssl_license_has_full_apache2_text():
    """Windows and macOS link OpenSSL 3 statically; Apache-2.0 section 4(a) requires the full licence text."""
    ossl = (LICENSES / "openssl-LICENSE.txt").read_text(encoding="utf-8")
    assert "The OpenSSL Project Authors" in ossl
    assert "Apache License" in ossl
    assert "Version 2.0, January 2004" in ossl
    assert "END OF TERMS AND CONDITIONS" in ossl
    assert "LLVM OpenMP" not in ossl


def test_go_app_licenses_cover_stdlib_and_compiled_modules():
    """tona-app ships on all four platforms and statically compiles Go stdlib + third-party modules."""
    go_lic = (LICENSES / "go-app-LICENSES.txt").read_text(encoding="utf-8")
    required = [
        "Go standard library",
        "The Go Authors",
        "modernc.org/sqlite",
        "modernc.org/libc",
        "musl",
        "go-netdb",
        "modernc.org/mathutil",
        "modernc.org/memory",
        "golang.org/x/crypto",
        "golang.org/x/sys",
        "github.com/dustin/go-humanize",
        "github.com/gen2brain/gav1d",
        "Alliance for Open Media Patent License 1.0",
        "github.com/google/uuid",
        "github.com/kr/fs",
        "github.com/pkg/sftp",
        "github.com/remyoudompheng/bigfft",
    ]
    for marker in required:
        assert marker in go_lic, f"missing Go notice for {marker!r}"


def test_every_excerpt_names_source_and_pin():
    for name in ("llvm-third-party.txt", "rocm-extra.txt"):
        text = (LICENSES / name).read_text(encoding="utf-8")
        for header in re.findall(r"^Source: (.+)$", text, re.M):
            assert re.match(r"https://raw\.githubusercontent\.com/.+/[0-9a-f]{40}/", header), header
        assert text.count("Source: ") == text.count("Included in: ") > 0


def test_overview_names_every_vendored_file():
    overview = (LICENSES / "overview.txt").read_text(encoding="utf-8")
    for name in VENDORED[:-1]:
        assert f"release/licenses/{name}" in overview
    assert "release/licenses/rocm-sysdeps.txt" in overview
    assert "libomp.so" in overview and "libgomp.so.1" in overview


def test_script_uses_vendored_files_and_not_the_wheel_notices():
    section = SCRIPT.split("license=rocm-")[1].split("chmod")[0]
    for name in VENDORED:
        assert f"release/licenses/{name}" in section
    assert '"$src/release/licenses/overview.txt"' in section
    assert "NOTICES.txt" not in section
    assert "llvm/Support/LICENSE.TXT" not in section
    assert "curl" not in SCRIPT


@pytest.mark.parametrize("rel_path", ALL_RELEASE_SCRIPTS)
def test_all_four_release_scripts_ship_complete_tona_licenses(rel_path):
    text = (ROOT / rel_path).read_text(encoding="utf-8")
    assert '"$src/LICENSE"' in text
    assert '"$src"/engine/third_party/LICENSE-*' in text
    assert '"$src"/app/web/fonts/OFL-*.txt' in text
    assert '"$src/release/licenses/go-app-LICENSES.txt"' in text
    assert '"$src/release/licenses/pdfium-LICENSES.txt"' in text
    assert '"$src/release/licenses/transcribe-LICENSE.txt"' in text
    if "macos" in rel_path or "windows" in rel_path:
        assert '"$src/release/licenses/openssl-LICENSE.txt"' in text
    if "macos" in rel_path:
        assert '"$src/release/licenses/llvm-LICENSE.TXT"' in text
    if "cuda" in rel_path or "windows" in rel_path:
        assert "Copyright (c) NVIDIA Corporation." in text


def test_pdfium_licenses_cover_pdfium_and_bundled_third_party():
    """tona-parse links pinned PDFium (libpdfium.so); BSD-3-Clause and bundled library notices must ship verbatim."""
    text = (LICENSES / "pdfium-LICENSES.txt").read_text(encoding="utf-8")
    required = [
        "chromium/8152",
        "Benoit Blanchon",
        "The PDFium Authors",
        "Apache License",
        "Version 2.0, January 2004",
        "licenses/abseil.txt",
        "licenses/agg23.txt",
        "licenses/dragonbox-Boost.txt",
        "licenses/fast_float.txt",
        "licenses/freetype.txt",
        "licenses/harfbuzz.txt",
        "licenses/highway.txt",
        "licenses/icu.txt",
        "licenses/lcms.txt",
        "licenses/libjpeg_turbo.ijg",
        "licenses/libopenjpeg.txt",
        "licenses/libpng.txt",
        "licenses/llvm-libc.txt",
        "licenses/simdutf.txt",
        "licenses/zlib.txt",
    ]
    for marker in required:
        assert marker in text, f"missing PDFium notice marker {marker!r}"


def test_transcribe_license_covers_transcribe_and_bundled_deps():
    """transcribe.cpp (libtranscribe) carries MIT notices for itself, ggml, miniz, and Silero VAD."""
    text = (LICENSES / "transcribe-LICENSE.txt").read_text(encoding="utf-8")
    required = [
        "v0.6.0",
        "MIT License",
        "The transcribe.cpp authors",
        "The ggml authors",
        "Rich Geldreich",
        "Silero Team",
    ]
    for marker in required:
        assert marker in text, f"missing transcribe.cpp notice marker {marker!r}"


@pytest.mark.parametrize("rel_path", ["scripts/release-build.sh", "scripts/release-build-linux-cuda.sh"])
def test_linux_release_scripts_ship_tona_parse_and_libpdfium(rel_path):
    """Both Linux release builds ship sandboxed tona-parse with libpdfium.so next to it in bin/."""
    text = (ROOT / rel_path).read_text(encoding="utf-8")
    assert '"$src/scripts/pdfium.sh"' in text
    assert ":bin/tona-parse:0755:" in text
    assert ":bin/libpdfium.so:0644:" in text
    assert "libpdfium.so" in text


def test_macos_and_windows_release_scripts_ship_tona_parse_and_pdfium():
    """macOS and Windows release builds ship tona-parse with pinned libpdfium.dylib / pdfium.dll next to it in bin/."""
    mac = (ROOT / "scripts/release-build-macos.sh").read_text(encoding="utf-8")
    assert '"$src/scripts/pdfium.sh"' in mac
    assert "$p-tona-parse bin/tona-parse 0755" in mac
    assert "$p-libpdfium.dylib bin/libpdfium.dylib 0644" in mac
    assert "@loader_path/libpdfium.dylib" in mac

    win = (ROOT / "scripts/release-build-windows.sh").read_text(encoding="utf-8")
    assert '"$src/scripts/pdfium.sh"' in win
    assert '"$p-tona-parse.exe" bin/tona-parse.exe 0755' in win
    assert "pdfium.dll|$pdfium_dir/bin/pdfium.dll" in win


@pytest.mark.parametrize("rel_path", ["scripts/release-build.sh", "scripts/release-build-linux-cuda.sh"])
def test_linux_release_scripts_ship_libtranscribe_and_cpu_ggml(rel_path):
    """Both Linux release builds ship pinned libtranscribe.so and CPU libggml*.so next to tona-server in bin/."""
    text = (ROOT / rel_path).read_text(encoding="utf-8")
    assert 'TONA_TRANSCRIBE_LANE=cpu-vulkan TONA_TRANSCRIBE_DIR="$work/transcribe" "$src/scripts/transcribe.sh"' in text
    assert "libtranscribe.so libggml.so libggml-base.so" in text
    assert "libggml-cpu-*.so" in text
    assert ":bin/$tlib:0644:" in text


def test_macos_and_windows_release_scripts_ship_libtranscribe():
    """macOS and Windows release builds ship pinned libtranscribe and companion ggml libraries next to tona-server."""
    mac = (ROOT / "scripts/release-build-macos.sh").read_text(encoding="utf-8")
    assert 'TONA_TRANSCRIBE_DIR="$work/transcribe" "$src/scripts/transcribe.sh"' in mac
    for dylib in (
        "libtranscribe.dylib",
        "libggml.dylib",
        "libggml-base.dylib",
        "libggml-cpu.dylib",
        "libggml-metal.dylib",
    ):
        assert f"$p-{dylib} bin/{dylib} 0644" in mac
    assert "@loader_path/$tlib" in mac

    win = (ROOT / "scripts/release-build-windows.sh").read_text(encoding="utf-8")
    assert 'TONA_TRANSCRIBE_LANE=cpu-vulkan TONA_TRANSCRIBE_DIR="$work/transcribe" "$src/scripts/transcribe.sh"' in win
    assert "TRANSCRIBE_DLLS=(transcribe.dll ggml.dll ggml-base.dll)" in win
    assert "ggml-cpu-*.dll" in win
    assert "--allow-vcredist-crt" in win


def test_install_local_assembles_complete_licenses():
    """scripts/install-local.sh bundles Tona and third-party license texts into versions/dev/tona-LICENSES.txt."""
    text = (ROOT / "scripts/install-local.sh").read_text(encoding="utf-8")
    for marker in (
        '"$repo/LICENSE"',
        '"$repo"/engine/third_party/LICENSE-*',
        '"$repo"/app/web/fonts/OFL-*.txt',
        '"$repo/release/licenses/go-app-LICENSES.txt"',
        '"$repo/release/licenses/pdfium-LICENSES.txt"',
        '"$repo/release/licenses/transcribe-LICENSE.txt"',
    ):
        assert marker in text, f"install-local.sh missing license source {marker!r}"
