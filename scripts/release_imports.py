#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Check what a Windows release program imports (the counterpart of release_needed.py for Linux).

    dumpbin /dependents tona-server.exe | python3 -I scripts/release_imports.py tona-server.exe

Every DLL the program imports (also delay-loaded) must be a Windows system DLL, nvcuda.dll (the NVIDIA display
driver), amdhip64_7.dll (the AMD Radeon display driver HIP 7.x runtime), a DLL shipped next to the programs in
RELEASE_DLLS (pinned pdfium.dll for tona-parse.exe), or a per-variant DLL passed via `--allow-dll` (such as
libomp.dll for windows-x86_64-hip). Every Windows release binary links the C/C++ runtime statically (/MT) and
imports zero Visual C++ Redistributable DLLs (vcruntime140*.dll, msvcp140*.dll, vcomp140.dll). Anything else would
be a file the release does not ship, and the program would not start on a clean Windows: the build fails.
"""

import re
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# DLLs the release ships next to the programs (the file names as dumpbin prints them, lower case). Nothing from
# NVIDIA, AMD, or Microsoft's Visual C++ runtime ships; a name goes here only after the license is cleared
# (docs/contribute/licenses.md).
RELEASE_DLLS: frozenset[str] = frozenset({"pdfium.dll"})

# Not part of Windows itself, but present where Tona can run (GPU display driver).
EXTERNAL_OK = frozenset({"nvcuda.dll", "amdhip64_7.dll"})

# The system DLLs the programs may use. api-ms-win-* and ext-ms-win-* are API sets of Windows.
SYSTEM_DLLS = frozenset(
    {
        "kernel32.dll", "kernelbase.dll", "ntdll.dll", "user32.dll", "gdi32.dll", "advapi32.dll", "shell32.dll",
        "ole32.dll", "oleaut32.dll", "ws2_32.dll", "mswsock.dll", "crypt32.dll", "bcrypt.dll", "ncrypt.dll",
        "secur32.dll", "rpcrt4.dll", "iphlpapi.dll", "psapi.dll", "userenv.dll", "shlwapi.dll", "version.dll",
        "winmm.dll", "wintrust.dll", "setupapi.dll", "cfgmgr32.dll", "dbghelp.dll", "comdlg32.dll", "imm32.dll",
        "dnsapi.dll", "wldap32.dll", "normaliz.dll", "msvcrt.dll", "ucrtbase.dll", "sechost.dll",
    }
)  # fmt: skip

DLL_LINE = re.compile(r"^\s*([A-Za-z0-9_.+-]+\.dll)\s*$", re.IGNORECASE)


def imported_dlls(dumpbin_output: str) -> list[str]:
    """The DLL names in the output of `dumpbin /dependents`, lower case, in order, without repeats."""
    seen: list[str] = []
    for line in dumpbin_output.splitlines():
        match = DLL_LINE.match(line)
        if match and match.group(1).lower() not in seen:
            seen.append(match.group(1).lower())
    return seen


# Programs that import Windows DLLs only, whatever else ships: tona.exe starts the AAC helper in an AppContainer with
# no PATH and read access to the program file alone, so any DLL next to it or on PATH makes the helper fail to start.
SYSTEM_ONLY_PROGRAMS: frozenset[str] = frozenset({"tona.exe"})


def is_allowed(name: str, extra: frozenset[str] = frozenset(), system_only: bool = False) -> bool:
    return (
        name in SYSTEM_DLLS
        or name in EXTERNAL_OK
        or (not system_only and (name in RELEASE_DLLS or name in extra))
        or name.startswith(("api-ms-win-", "ext-ms-win-"))
    )


def refused(dumpbin_output: str, extra: frozenset[str] = frozenset(), system_only: bool = False) -> list[str]:
    return [name for name in imported_dlls(dumpbin_output) if not is_allowed(name, extra, system_only)]


def _pe_sections_and_rsrc(data: bytes) -> tuple[list[tuple[int, int, int]], int] | None:
    if len(data) < 0x40 or data[:2] != b"MZ":
        return None
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if pe_off + 24 > len(data) or data[pe_off : pe_off + 4] != b"PE\0\0":
        return None
    num_sec = struct.unpack_from("<H", data, pe_off + 6)[0]
    opt_size = struct.unpack_from("<H", data, pe_off + 20)[0]
    opt_off = pe_off + 24
    if opt_off + opt_size > len(data) or opt_size < 120:
        return None
    magic = struct.unpack_from("<H", data, opt_off)[0]
    dd_off = opt_off + (112 if magic == 0x20B else 96 if magic == 0x10B else -1)
    if dd_off < opt_off or dd_off + 24 > len(data):
        return None
    rsrc_rva, rsrc_size = struct.unpack_from("<II", data, dd_off + 16)
    if rsrc_rva == 0 or rsrc_size == 0:
        return None
    sections: list[tuple[int, int, int]] = []
    sec_off = opt_off + opt_size
    for i in range(num_sec):
        off = sec_off + i * 40
        if off + 40 > len(data):
            break
        vsize, vrva, raw_size, raw_ptr = struct.unpack_from("<IIII", data, off + 8)
        sections.append((vrva, max(vsize, raw_size), raw_ptr))
    return sections, rsrc_rva


def _rva_to_offset(sections: list[tuple[int, int, int]], rva: int) -> int | None:
    for vrva, span, raw_ptr in sections:
        if vrva <= rva < vrva + span:
            return raw_ptr + (rva - vrva)
    return None


def _rsrc_entries(data: bytes, dir_off: int) -> list[tuple[int, int]]:
    if dir_off + 16 > len(data):
        return []
    n_named, n_id = struct.unpack_from("<HH", data, dir_off + 12)
    out: list[tuple[int, int]] = []
    for i in range(n_named + n_id):
        off = dir_off + 16 + i * 8
        if off + 8 > len(data):
            break
        out.append(struct.unpack_from("<II", data, off))
    return out


def extract_pe_manifest(data: bytes) -> bytes | None:
    """Return the first RT_MANIFEST (resource type 24) payload embedded in a PE binary, or None."""
    parsed = _pe_sections_and_rsrc(data)
    if parsed is None:
        return None
    sections, rsrc_rva = parsed
    rsrc_off = _rva_to_offset(sections, rsrc_rva)
    if rsrc_off is None:
        return None
    for type_id, type_val in _rsrc_entries(data, rsrc_off):
        if type_id != 24 or not (type_val & 0x80000000):
            continue
        name_off = rsrc_off + (type_val & 0x7FFFFFFF)
        for _name_id, name_val in _rsrc_entries(data, name_off):
            if not (name_val & 0x80000000):
                continue
            lang_off = rsrc_off + (name_val & 0x7FFFFFFF)
            for _lang_id, leaf_rel in _rsrc_entries(data, lang_off):
                if leaf_rel & 0x80000000:
                    continue
                leaf_off = rsrc_off + leaf_rel
                if leaf_off + 8 > len(data):
                    continue
                data_rva, data_size = struct.unpack_from("<II", data, leaf_off)
                raw_off = _rva_to_offset(sections, data_rva)
                if raw_off is not None and raw_off + data_size <= len(data):
                    return data[raw_off : raw_off + data_size]
    return None


def has_utf8_manifest(data: bytes) -> bool:
    """Check that the PE embeds an RT_MANIFEST setting activeCodePage to UTF-8."""
    manifest = extract_pe_manifest(data)
    if not manifest:
        return False
    try:
        root = ET.fromstring(manifest.decode("utf-8-sig"))
    except (UnicodeDecodeError, ET.ParseError):
        return False
    for elem in root.iter():
        if elem.tag.endswith("activeCodePage") and (elem.text or "").strip().upper() == "UTF-8":
            return True
    return False


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[1] == "--check-utf8-manifest":
        target = Path(argv[2])
        if not target.is_file() or not has_utf8_manifest(target.read_bytes()):
            print(f"release_imports: {target} is missing an embedded UTF-8 activeCodePage manifest", file=sys.stderr)
            return 1
        print(
            f"release_imports: {target.name}: embedded UTF-8 activeCodePage manifest verified",
            file=sys.stderr,
        )
        return 0
    program = "the program"
    extra: set[str] = set()
    i = 1
    while i < len(argv):
        if argv[i] == "--allow-dll" and i + 1 < len(argv):
            extra.add(argv[i + 1].lower())
            i += 2
        else:
            program = argv[i]
            i += 1
    text = sys.stdin.buffer.read().decode("utf-8", errors="replace")
    names = imported_dlls(text)
    if not names:
        print(f"release_imports: no DLL found in the dumpbin output for {program}", file=sys.stderr)
        return 1
    system_only = Path(program.replace("\\", "/")).name.lower() in SYSTEM_ONLY_PROGRAMS
    bad = refused(text, frozenset(extra), system_only)
    if bad:
        print(f"release_imports: {program} imports files the release does not ship: {', '.join(bad)}", file=sys.stderr)
        return 1
    print(f"release_imports: {program}: {len(names)} imports, all system, driver or runtime DLLs", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
