#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Generate multi-resolution app icons (PNG, ICO, ICNS, and embedded C++ data) from docs/brand/tona-mark.svg.

Uses only the Python standard library (zero external dependencies) and produces deterministic bytes
(no timestamps or machine paths) so release builds remain reproducible.

Usage:
  tools/gen_app_icons.py --cpp OUT.cpp [--svg FILE]
  tools/gen_app_icons.py --out-dir DIR [--svg FILE]
"""

import argparse
import struct
import sys
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SVG = REPO / "docs" / "brand" / "tona-mark.svg"
SVG_NS = "{http://www.w3.org/2000/svg}"
ICO_SIZES = (16, 32, 48, 256)
ICNS_ENTRIES = ((b"ic07", 128), (b"ic08", 256), (b"ic09", 512), (b"ic10", 1024))
# macOS Big Sur+ Dock icons sit inside ~82% of the 1024px canvas so they match system app proportions.
MACOS_INSET_RATIO = 0.09


@dataclass(frozen=True)
class RectSpec:
    x: float
    y: float
    w: float
    h: float
    rgba: tuple[int, int, int, int]


@dataclass(frozen=True)
class SvgMark:
    size: float
    tile_rx: float
    tile_rgba: tuple[int, int, int, int]
    rects: tuple[RectSpec, ...]


def parse_hex_color(value: str) -> tuple[int, int, int, int]:
    """Parse #rgb or #rrggbb hex color into an opaque RGBA tuple."""
    s = value.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"unsupported color: {value!r}")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), 255)


def local_tag(tag: str) -> str:
    return tag.removeprefix(SVG_NS)


def parse_svg_mark(svg_text: str) -> SvgMark:
    """Parse docs/brand/tona-mark.svg into tile background and pixel-grid rectangles."""
    root = ET.fromstring(svg_text)
    viewbox = [float(v) for v in root.attrib.get("viewBox", "0 0 32 32").split()]
    if len(viewbox) != 4 or viewbox[2] <= 0 or viewbox[2] != viewbox[3]:
        raise ValueError(f"expected square viewBox, got {viewbox!r}")
    size = viewbox[2]
    tile_rx = 0.0
    tile_rgba = (15, 59, 62, 255)
    rects: list[RectSpec] = []

    def walk(node: ET.Element, inherited_fill: str | None, is_root: bool) -> None:
        nonlocal tile_rx, tile_rgba
        fill = node.attrib.get("fill", inherited_fill)
        for child in node:
            tag = local_tag(child.tag)
            if tag == "g":
                walk(child, fill, False)
                continue
            if tag != "rect":
                continue
            c_fill = child.attrib.get("fill", fill)
            if c_fill is None:
                continue
            rgba = parse_hex_color(c_fill)
            x = float(child.attrib.get("x", "0"))
            y = float(child.attrib.get("y", "0"))
            w = float(child.attrib["width"])
            h = float(child.attrib["height"])
            if is_root and x == 0.0 and y == 0.0 and w == size and h == size:
                tile_rx = float(child.attrib.get("rx", "0"))
                tile_rgba = rgba
            else:
                rects.append(RectSpec(x, y, w, h, rgba))

    walk(root, None, True)
    if not rects:
        raise ValueError("SVG contains no foreground mark rectangles")
    return SvgMark(size=size, tile_rx=tile_rx, tile_rgba=tile_rgba, rects=tuple(rects))


def in_rounded_tile(fx: float, fy: float, lo: float, hi: float, radius: float) -> bool:
    if fx < lo or fx > hi or fy < lo or fy > hi:
        return False
    dx = max(lo + radius - fx, 0.0, fx - (hi - radius))
    dy = max(lo + radius - fy, 0.0, fy - (hi - radius))
    return dx * dx + dy * dy <= radius * radius


def rounded_rect_coverage(px: int, py: int, size: int, inset: float, radius: float) -> float:
    """Return 4x4 supersampled coverage [0, 1] of pixel (px, py) inside the rounded square tile."""
    lo = inset
    hi = size - inset
    if px + 1 <= lo or px >= hi or py + 1 <= lo or py >= hi:
        return 0.0
    in_h = px >= lo + radius and px + 1 <= hi - radius
    in_v = py >= lo + radius and py + 1 <= hi - radius
    if (in_h and py >= lo and py + 1 <= hi) or (in_v and px >= lo and px + 1 <= hi):
        return 1.0
    hits = sum(
        in_rounded_tile(px + (sx + 0.5) * 0.25, py + (sy + 0.5) * 0.25, lo, hi, radius)
        for sy in range(4)
        for sx in range(4)
    )
    return hits / 16.0


def rasterize_mark(mark: SvgMark, size: int, inset_ratio: float = 0.0) -> bytearray:
    """Rasterize SvgMark to a size x size RGBA bytearray with anti-aliased tile corners."""
    buf = bytearray(size * size * 4)
    inset = size * inset_ratio
    tile_span = size - 2.0 * inset
    scale = tile_span / mark.size
    radius = mark.tile_rx * scale
    tr, tg, tb, _ = mark.tile_rgba

    for py in range(size):
        row = py * size * 4
        for px in range(size):
            cov = rounded_rect_coverage(px, py, size, inset, radius)
            if cov <= 0.0:
                continue
            off = row + px * 4
            buf[off] = tr
            buf[off + 1] = tg
            buf[off + 2] = tb
            buf[off + 3] = round(cov * 255.0)

    for rect in mark.rects:
        x0 = max(0, round(inset + rect.x * scale))
        y0 = max(0, round(inset + rect.y * scale))
        x1 = min(size, round(inset + (rect.x + rect.w) * scale))
        y1 = min(size, round(inset + (rect.y + rect.h) * scale))
        r, g, b, a = rect.rgba
        for py in range(y0, y1):
            row = py * size * 4
            for px in range(x0, x1):
                off = row + px * 4
                buf[off] = r
                buf[off + 1] = g
                buf[off + 2] = b
                buf[off + 3] = a
    return buf


def png_chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(kind + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def encode_png(size: int, rgba: bytes | bytearray) -> bytes:
    """Encode a square RGBA buffer as an uncompressed-filter PNG with deterministic zlib level 9."""
    stride = size * 4
    raw = bytearray((stride + 1) * size)
    for y in range(size):
        dst = y * (stride + 1)
        src = y * stride
        raw[dst] = 0
        raw[dst + 1 : dst + 1 + stride] = rgba[src : src + stride]
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=9)
    return b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", idat) + png_chunk(b"IEND", b"")


def build_ico(mark: SvgMark, sizes: tuple[int, ...] = ICO_SIZES) -> bytes:
    """Build a multi-resolution Windows .ico container embedding PNG frames."""
    pngs = [(sz, encode_png(sz, rasterize_mark(mark, sz, inset_ratio=0.0))) for sz in sizes]
    header = struct.pack("<HHH", 0, 1, len(pngs))
    offset = 6 + 16 * len(pngs)
    entries = []
    for sz, data in pngs:
        dim = 0 if sz >= 256 else sz
        entries.append(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset))
        offset += len(data)
    return header + b"".join(entries) + b"".join(data for _, data in pngs)


def build_icns(mark: SvgMark, entries: tuple[tuple[bytes, int], ...] = ICNS_ENTRIES) -> bytes:
    """Build a macOS .icns container with PNG chunks (ic07..ic10) sized to macOS Dock proportions."""
    chunks = []
    for ostype, sz in entries:
        png = encode_png(sz, rasterize_mark(mark, sz, inset_ratio=MACOS_INSET_RATIO))
        chunks.append(ostype + struct.pack(">I", 8 + len(png)) + png)
    body = b"".join(chunks)
    return b"icns" + struct.pack(">I", 8 + len(body)) + body


def format_cpp_array(name: str, data: bytes) -> str:
    rows = [", ".join(str(b) for b in data[i : i + 24]) for i in range(0, len(data), 24)]
    body = ",\n".join("    " + r for r in rows)
    return (
        f"std::span<const uint8_t> {name}() {{\n"
        f"    static constexpr uint8_t kData[] = {{\n{body},\n    }};\n"
        f"    return kData;\n"
        f"}}"
    )


def generate_cpp(svg_bytes: bytes, png256: bytes, icns: bytes, ico: bytes) -> str:
    """Emit deterministic C++ source implementing installer/core/desktop_icons.h."""
    parts = [
        "// Copyright the Tona contributors.",
        "// SPDX-License-Identifier: MIT",
        "// Generated by tools/gen_app_icons.py from docs/brand/tona-mark.svg. Do not edit.",
        '#include "core/desktop/icons.h"',
        "",
        "namespace tona::install {",
        "",
        format_cpp_array("tona_icon_svg", svg_bytes),
        "",
        format_cpp_array("tona_icon_png", png256),
        "",
        format_cpp_array("tona_icon_icns", icns),
        "",
        format_cpp_array("tona_icon_ico", ico),
        "",
        "}  // namespace tona::install",
        "",
    ]
    return "\n".join(parts)


def write_if_changed(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == data:
        return
    path.write_bytes(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--svg", type=Path, default=DEFAULT_SVG, help="source SVG mark")
    parser.add_argument("--cpp", type=Path, help="output C++ source file")
    parser.add_argument("--out-dir", type=Path, help="output directory for tona-icon-256.png, tona.ico, tona.icns")
    args = parser.parse_args(argv)
    if args.cpp is None and args.out_dir is None:
        parser.error("give --cpp OUT.cpp and/or --out-dir DIR")

    svg_bytes = args.svg.read_bytes()
    mark = parse_svg_mark(svg_bytes.decode("utf-8"))
    png256 = encode_png(256, rasterize_mark(mark, 256, inset_ratio=0.0))
    ico = build_ico(mark)
    icns = build_icns(mark)

    if args.cpp is not None:
        cpp_text = generate_cpp(svg_bytes, png256, icns, ico)
        write_if_changed(args.cpp, cpp_text.encode("utf-8"))
    if args.out_dir is not None:
        write_if_changed(args.out_dir / "tona-icon-256.png", png256)
        write_if_changed(args.out_dir / "tona.ico", ico)
        write_if_changed(args.out_dir / "tona.icns", icns)
    return 0


if __name__ == "__main__":
    sys.exit(main())
