# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/release_imports.py: what a Windows release program may import."""

import io
import struct
from pathlib import Path

import pytest
from conftest import ROOT, load_script

ri = load_script("scripts/release_imports.py")

DUMPBIN = """Microsoft (R) COFF/PE Dumper Version 14.52.0
Dump of file tona-server.exe

File Type: EXECUTABLE IMAGE

  Image has the following dependencies:

    KERNEL32.dll
    WS2_32.dll
    api-ms-win-core-synch-l1-2-0.dll
    nvcuda.dll

  Image has the following delay load dependencies:

    CRYPT32.dll

  Summary

        1000 .data
"""


def test_names_are_read_in_order_without_repeats():
    names = ri.imported_dlls(DUMPBIN + "\n    kernel32.dll\n")
    assert names == [
        "kernel32.dll",
        "ws2_32.dll",
        "api-ms-win-core-synch-l1-2-0.dll",
        "nvcuda.dll",
        "crypt32.dll",
    ]


def test_system_and_driver_dlls_pass():
    assert ri.refused(DUMPBIN) == []
    assert ri.refused(DUMPBIN + "\n    amdhip64_7.dll\n") == []


@pytest.mark.parametrize(
    "name",
    [
        "cudart64_13.dll",
        "cublasLt64_13.dll",
        "amd_comgr0702.dll",
        "hiprtc0702.dll",
        "libomp140.x86_64.dll",
        "vcomp140.dll",
        "msvcp140.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "transcribe.dll",
        "ggml.dll",
        "ggml-base.dll",
        "ggml-cpu-x64.dll",
        "ggml-vulkan.dll",
        "vulkan-1.dll",
        "libssl-3-x64.dll",
    ],
)
def test_vcredist_and_other_unshipped_files_fail(name):
    assert ri.refused(DUMPBIN + f"\n    {name}\n") == [name.lower()]


def test_the_release_list_is_the_hook(monkeypatch):
    assert set(ri.RELEASE_DLLS) == {"pdfium.dll"}
    assert ri.refused(DUMPBIN + "\n    pdfium.dll\n") == []
    monkeypatch.setattr(ri, "RELEASE_DLLS", frozenset({"libssl-3-x64.dll"}))
    assert ri.refused(DUMPBIN + "\n    libssl-3-x64.dll\n") == []


def _fake_stdin(text: str) -> io.TextIOWrapper:
    """Wrap UTF-8 bytes in a cp1252 TextIOWrapper to simulate Windows default text-mode stdin."""
    return io.TextIOWrapper(io.BytesIO(text.encode("utf-8")), encoding="cp1252", newline="\r\n")


def test_main_refuses_empty_input_vcredist_and_unknown_dlls(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", _fake_stdin("nothing here"))
    assert ri.main(["x", "tona.exe"]) == 1
    monkeypatch.setattr("sys.stdin", _fake_stdin(DUMPBIN + "\n    evil.dll\n"))
    assert ri.main(["x", "tona.exe"]) == 1
    assert "evil.dll" in capsys.readouterr().err
    for vc_dll in ("VCOMP140.DLL", "VCRUNTIME140.dll", "MSVCP140.dll"):
        monkeypatch.setattr("sys.stdin", _fake_stdin(DUMPBIN + f"\n    {vc_dll}\n"))
        assert ri.main(["x", "tona-server.exe"]) == 1
        assert vc_dll.lower() in capsys.readouterr().err
    monkeypatch.setattr("sys.stdin", _fake_stdin(DUMPBIN))
    assert ri.main(["x", "tona.exe"]) == 0
    monkeypatch.setattr("sys.stdin", _fake_stdin(DUMPBIN + "\n    libomp.dll\n"))
    assert ri.main(["x", "tona-server.exe"]) == 1
    monkeypatch.setattr("sys.stdin", _fake_stdin(DUMPBIN + "\n    libomp.dll\n"))
    assert ri.main(["x", "--allow-dll", "libomp.dll", "tona-server.exe"]) == 0
    # tona.exe starts the AAC helper without PATH: it imports Windows DLLs only, shipped or allowed per variant or not
    for extra in (["--allow-dll", "libomp.dll"], []):
        monkeypatch.setattr("sys.stdin", _fake_stdin(DUMPBIN + "\n    libomp.dll\n"))
        assert ri.main(["x", *extra, "tona.exe"]) == 1
        assert "libomp.dll" in capsys.readouterr().err
    monkeypatch.setattr("sys.stdin", _fake_stdin(DUMPBIN + "\n    pdfium.dll\n"))
    assert ri.main(["x", "tona.exe"]) == 1
    monkeypatch.setattr("sys.stdin", _fake_stdin(DUMPBIN + "\n    pdfium.dll\n"))
    assert ri.main(["x", "tona-parse.exe"]) == 0
    # UTF-8 path header on a CP1252 Windows console does not raise UnicodeDecodeError.
    monkeypatch.setattr("sys.stdin", _fake_stdin("Dump of file café\\tona.exe\r\n" + DUMPBIN))
    assert ri.main(["x", "tona.exe"]) == 0
    for variant in ("build/tona.exe", r"C:\out\TONA.EXE", "TONA.EXE"):
        monkeypatch.setattr("sys.stdin", _fake_stdin(DUMPBIN + "\n    pdfium.dll\n"))
        assert ri.main(["x", variant]) == 1


def _build_minimal_pe64(manifest: bytes | None) -> bytes:
    """Build a minimal valid PE32+ binary with an optional RT_MANIFEST (type 24) resource."""
    pe_off = 0x80
    opt_size = 240
    sec_off = pe_off + 24 + opt_size
    rsrc_raw = 0x200
    rsrc_rva = 0x2000

    buf = bytearray(rsrc_raw)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\0\0"
    struct.pack_into("<H", buf, pe_off + 6, 1 if manifest is not None else 0)
    struct.pack_into("<H", buf, pe_off + 20, opt_size)
    struct.pack_into("<H", buf, pe_off + 24, 0x20B)  # PE32+
    if manifest is None:
        return bytes(buf)

    # 3 nested resource directory tables (24 bytes each) + 1 data entry (16 bytes) + manifest bytes
    rsrc = bytearray(24 * 3 + 16)
    struct.pack_into("<HH", rsrc, 12, 0, 1)
    struct.pack_into("<II", rsrc, 16, 24, 0x80000000 | 24)  # Type = RT_MANIFEST (24) -> subdir at +24
    struct.pack_into("<HH", rsrc, 24 + 12, 0, 1)
    struct.pack_into("<II", rsrc, 24 + 16, 1, 0x80000000 | 48)  # ID = 1 -> subdir at +48
    struct.pack_into("<HH", rsrc, 48 + 12, 0, 1)
    struct.pack_into("<II", rsrc, 48 + 16, 1033, 72)  # Lang = en-US -> leaf at +72
    struct.pack_into("<IIII", rsrc, 72, rsrc_rva + len(rsrc), len(manifest), 0, 0)
    rsrc.extend(manifest)

    struct.pack_into("<II", buf, pe_off + 24 + 112 + 16, rsrc_rva, len(rsrc))
    buf[sec_off : sec_off + 8] = b".rsrc\0\0\0"
    struct.pack_into("<IIII", buf, sec_off + 8, len(rsrc), rsrc_rva, len(rsrc), rsrc_raw)
    buf.extend(rsrc)
    return bytes(buf)


def test_check_utf8_manifest_verifies_embedded_rt_manifest(tmp_path: Path):
    manifest_bytes = (ROOT / "engine/base/utf8.manifest").read_bytes()
    with_utf8 = tmp_path / "tona.exe"
    with_utf8.write_bytes(_build_minimal_pe64(manifest_bytes))
    assert ri.has_utf8_manifest(with_utf8.read_bytes())
    assert ri.main(["x", "--check-utf8-manifest", str(with_utf8)]) == 0

    without_rsrc = tmp_path / "no_manifest.exe"
    without_rsrc.write_bytes(_build_minimal_pe64(None))
    assert not ri.has_utf8_manifest(without_rsrc.read_bytes())
    assert ri.main(["x", "--check-utf8-manifest", str(without_rsrc)]) == 1

    wrong_cp = tmp_path / "ansi.exe"
    wrong_cp.write_bytes(
        _build_minimal_pe64(b'<assembly manifestVersion="1.0"><activeCodePage>ANSI</activeCodePage></assembly>')
    )
    assert not ri.has_utf8_manifest(wrong_cp.read_bytes())
    assert ri.main(["x", "--check-utf8-manifest", str(wrong_cp)]) == 1
