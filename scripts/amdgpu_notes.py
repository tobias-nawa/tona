# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Kernel resource records of an AMDGPU code object (ELF64), read without llvm-readelf.

The Windows ROCm LLVM ships no llvm-readelf or llvm-readobj, so scripts/kernel-regs.py reads the NT_AMDGPU_METADATA
note itself: a msgpack map with the list "amdhsa.kernels".
"""

import struct

NT_AMDGPU_METADATA = 32
SHT_NOTE = 7


def msgpack_load(buf, pos=0):
    """Decodes one msgpack value (the subset the AMDGPU metadata uses); returns (value, next position)."""
    b = buf[pos]
    pos += 1
    if b < 0x80:
        return b, pos
    if b >= 0xE0:
        return b - 0x100, pos
    if 0xA0 <= b <= 0xBF:
        return buf[pos : pos + (b & 0x1F)].decode(), pos + (b & 0x1F)
    if 0x80 <= b <= 0x8F or 0x90 <= b <= 0x9F:
        return _container(buf, pos, b & 0x0F, b < 0x90)
    fixed = {0xC0: None, 0xC2: False, 0xC3: True}
    if b in fixed:
        return fixed[b], pos
    ints = {0xCC: "B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q", 0xD0: "b", 0xD1: ">h", 0xD2: ">i", 0xD3: ">q"}
    if b in ints:
        (v,) = struct.unpack_from(ints[b], buf, pos)
        return v, pos + struct.calcsize(ints[b])
    floats = {0xCA: ">f", 0xCB: ">d"}
    if b in floats:
        (v,) = struct.unpack_from(floats[b], buf, pos)
        return v, pos + struct.calcsize(floats[b])
    return _sized(buf, pos, b)


def _sized(buf, pos, b):
    lengths = {0xC4: "B", 0xC5: ">H", 0xC6: ">I", 0xD9: "B", 0xDA: ">H", 0xDB: ">I"}
    if b in lengths:
        (n,) = struct.unpack_from(lengths[b], buf, pos)
        pos += struct.calcsize(lengths[b])
        raw = buf[pos : pos + n]
        return (raw.decode() if b >= 0xD9 else bytes(raw)), pos + n
    counts = {0xDC: (">H", False), 0xDD: (">I", False), 0xDE: (">H", True), 0xDF: (">I", True)}
    if b in counts:
        fmt, is_map = counts[b]
        (n,) = struct.unpack_from(fmt, buf, pos)
        return _container(buf, pos + struct.calcsize(fmt), n, is_map)
    raise ValueError(f"msgpack type {b:#x} is not supported")


def _container(buf, pos, n, is_map):
    if is_map:
        out = {}
        for _ in range(n):
            k, pos = msgpack_load(buf, pos)
            out[k], pos = msgpack_load(buf, pos)
        return out, pos
    items = []
    for _ in range(n):
        v, pos = msgpack_load(buf, pos)
        items.append(v)
    return items, pos


def _notes(data):
    """(owner, type, descriptor) of every note in the SHT_NOTE sections of an ELF64 little-endian file."""
    shoff, shentsize, shnum = struct.unpack_from("<Q", data, 0x28)[0], *struct.unpack_from("<HH", data, 0x3A)
    for i in range(shnum):
        base = shoff + i * shentsize
        (sh_type,) = struct.unpack_from("<I", data, base + 4)
        off, size = struct.unpack_from("<QQ", data, base + 0x18)
        if sh_type != SHT_NOTE:
            continue
        pos = off
        while pos + 12 <= off + size:
            namesz, descsz, ntype = struct.unpack_from("<III", data, pos)
            name = data[pos + 12 : pos + 12 + namesz].rstrip(b"\0").decode()
            desc = pos + 12 + ((namesz + 3) & ~3)
            yield name, ntype, data[desc : desc + descsz]
            pos = desc + ((descsz + 3) & ~3)


def kernel_records(path):
    """Maps each kernel name to its metadata record, keys without the leading dot."""
    with open(path, "rb") as f:
        data = f.read()
    out = {}
    for owner, ntype, desc in _notes(data):
        if owner == "AMDGPU" and ntype == NT_AMDGPU_METADATA:
            meta, _ = msgpack_load(desc)
            for k in meta.get("amdhsa.kernels", []):
                out[k[".name"]] = {key.lstrip("."): str(v) for key, v in k.items()}
    return out
