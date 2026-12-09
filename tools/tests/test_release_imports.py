# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/release_imports.py: what a Windows release program may import."""

import pytest
from conftest import load_script

ri = load_script("scripts/release_imports.py")

DUMPBIN = """Microsoft (R) COFF/PE Dumper Version 14.52.0
Dump of file tona-server.exe

File Type: EXECUTABLE IMAGE

  Image has the following dependencies:

    KERNEL32.dll
    WS2_32.dll
    VCOMP140.DLL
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
        "vcomp140.dll",
        "api-ms-win-core-synch-l1-2-0.dll",
        "nvcuda.dll",
        "crypt32.dll",
    ]


def test_system_driver_and_openmp_dlls_pass():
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
        "msvcp140.dll",
        "vcruntime140.dll",
        "libssl-3-x64.dll",
    ],
)
def test_other_files_fail(name):
    assert ri.refused(DUMPBIN + f"\n    {name}\n") == [name.lower()]


def test_the_release_list_is_the_hook(monkeypatch):
    for name in ("pdfium.dll", "transcribe.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu-x64.dll"):
        assert name in ri.RELEASE_DLLS
        assert ri.refused(DUMPBIN + f"\n    {name}\n") == []
    assert "ggml-vulkan.dll" not in ri.RELEASE_DLLS
    assert "vulkan-1.dll" not in ri.RELEASE_DLLS
    monkeypatch.setattr(ri, "RELEASE_DLLS", frozenset({"libssl-3-x64.dll"}))
    assert ri.refused(DUMPBIN + "\n    libssl-3-x64.dll\n") == []


def test_vcredist_crt_opt_in_for_prebuilt_transcribe_dlls(monkeypatch, capsys):
    import io

    transcribe_dump = (
        DUMPBIN + "\n    ggml.dll\n    ggml-base.dll\n    MSVCP140.dll\n    VCRUNTIME140.dll\n    VCRUNTIME140_1.dll\n"
    )
    # Tona's own /MT executables continue to refuse VC++ Redistributable CRT DLLs by default.
    assert ri.refused(transcribe_dump) == ["msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"]
    assert ri.refused(transcribe_dump, allow_vcredist_crt=True) == []
    # Vulkan and CUDA runtime DLLs stay refused even with --allow-vcredist-crt.
    assert ri.refused(transcribe_dump + "\n    vulkan-1.dll\n", allow_vcredist_crt=True) == ["vulkan-1.dll"]
    monkeypatch.setattr("sys.stdin", io.StringIO(transcribe_dump))
    assert ri.main(["x", "--allow-vcredist-crt", "transcribe.dll"]) == 0
    assert "transcribe.dll" in capsys.readouterr().out


def test_main_refuses_empty_input_and_unknown_dlls(monkeypatch, capsys):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("nothing here"))
    assert ri.main(["x", "tona.exe"]) == 1
    monkeypatch.setattr("sys.stdin", io.StringIO(DUMPBIN + "\n    evil.dll\n"))
    assert ri.main(["x", "tona.exe"]) == 1
    assert "evil.dll" in capsys.readouterr().err
    monkeypatch.setattr("sys.stdin", io.StringIO(DUMPBIN))
    assert ri.main(["x", "tona.exe"]) == 0
    monkeypatch.setattr("sys.stdin", io.StringIO(DUMPBIN + "\n    libomp.dll\n"))
    assert ri.main(["x", "tona-server.exe"]) == 1
    monkeypatch.setattr("sys.stdin", io.StringIO(DUMPBIN + "\n    libomp.dll\n"))
    assert ri.main(["x", "--allow-dll", "libomp.dll", "tona-server.exe"]) == 0
