#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Generate multi-resolution app icons (PNG, ICO, ICNS, AppIcon.appiconset, and C++ data) from docs/brand/tona-mark.svg.

Uses only the Python standard library (zero external dependencies) and produces deterministic bytes
(no timestamps or machine paths) so release builds remain reproducible.
"""

import argparse
import json
import math
import struct
import sys
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SVG = REPO / "docs" / "brand" / "tona-mark.svg"
DEFAULT_DARK_SVG = REPO / "docs" / "brand" / "tona-mark-dark.svg"
SVG_NS = "{http://www.w3.org/2000/svg}"
ICO_SIZES = (16, 32, 48, 256)
ICNS_ENTRIES = ((b"ic07", 128), (b"ic08", 256), (b"ic09", 512), (b"ic10", 1024))
# macOS Big Sur+ Dock icons sit inside ~82% of the 1024px canvas so they match system app proportions.
MACOS_INSET_RATIO = 0.09
MIN_BORDER_SIZE = 48
SHADOW_MASK_MAX = 128

Rgba = tuple[int, int, int, int]


@dataclass(frozen=True)
class RectSpec:
    x: float
    y: float
    w: float
    h: float
    rgba: Rgba


@dataclass(frozen=True)
class ShadowSpec:
    dy: float
    sigma: float
    rgb: tuple[int, int, int]
    opacity: float


@dataclass(frozen=True)
class SvgMark:
    size: float
    tile_rx: float
    tile_top: Rgba
    tile_bottom: Rgba
    border_rgba: Rgba | None
    border_width: float
    shadows: tuple[ShadowSpec, ...]
    rects: tuple[RectSpec, ...]


def parse_hex_color(value: str) -> Rgba:
    """Parse #rgb or #rrggbb hex color into an opaque RGBA tuple."""
    s = value.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"unsupported color: {value!r}")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), 255)


def local_tag(tag: str) -> str:
    return tag.removeprefix(SVG_NS)


def parse_gradients(root: ET.Element) -> dict[str, tuple[Rgba, Rgba]]:
    """Extract linearGradient id -> (top_rgba, bottom_rgba) stops from <defs>."""
    grads: dict[str, tuple[Rgba, Rgba]] = {}
    for elem in root.iter():
        if local_tag(elem.tag) != "linearGradient":
            continue
        gid = elem.attrib.get("id", "")
        stops = [
            parse_hex_color(ch.attrib["stop-color"])
            for ch in elem
            if local_tag(ch.tag) == "stop" and "stop-color" in ch.attrib
        ]
        if gid and stops:
            grads[gid] = (stops[0], stops[-1])
    return grads


def parse_drop_shadows(root: ET.Element) -> tuple[ShadowSpec, ...]:
    """Extract ordered <feDropShadow> filter layers from <defs>."""
    out: list[ShadowSpec] = []
    for elem in root.iter():
        if local_tag(elem.tag) != "feDropShadow":
            continue
        r, g, b, _ = parse_hex_color(elem.attrib.get("flood-color", "#0a2a44"))
        out.append(
            ShadowSpec(
                float(elem.attrib.get("dy", "0")),
                float(elem.attrib.get("stdDeviation", "1.0")),
                (r, g, b),
                float(elem.attrib.get("flood-opacity", "0.35")),
            )
        )
    return tuple(out)


def resolve_tile_fill(fill: str, gradients: dict[str, tuple[Rgba, Rgba]]) -> tuple[Rgba, Rgba]:
    if fill.startswith("url(#") and fill.endswith(")"):
        gid = fill[5:-1]
        if gid in gradients:
            return gradients[gid]
        raise ValueError(f"unknown gradient: {fill!r}")
    rgba = parse_hex_color(fill)
    return (rgba, rgba)


def parse_svg_mark(svg_text: str) -> SvgMark:
    """Parse docs/brand/tona-mark*.svg into tile gradient, optional rim/shadows, and pixel-grid rectangles."""
    root = ET.fromstring(svg_text)
    viewbox = [float(v) for v in root.attrib.get("viewBox", "0 0 50 50").split()]
    if len(viewbox) != 4 or viewbox[2] <= 0 or viewbox[2] != viewbox[3]:
        raise ValueError(f"expected square viewBox, got {viewbox!r}")
    size = viewbox[2]
    gradients = parse_gradients(root)
    tile_rx, border_width = 0.0, 0.0
    tile_top: Rgba = (248, 252, 255, 255)
    tile_bottom: Rgba = (227, 239, 248, 255)
    border_rgba: Rgba | None = None
    rects: list[RectSpec] = []

    def walk(node: ET.Element, inherited_fill: str | None, is_root: bool) -> None:
        nonlocal tile_rx, tile_top, tile_bottom, border_rgba, border_width
        fill = node.attrib.get("fill", inherited_fill)
        for child in node:
            tag = local_tag(child.tag)
            if tag == "g":
                walk(child, fill, False)
            elif tag == "rect":
                c_fill = child.attrib.get("fill", fill)
                if is_root and c_fill == "none" and "stroke" in child.attrib:
                    border_rgba = parse_hex_color(child.attrib["stroke"])
                    border_width = float(child.attrib.get("stroke-width", "1.0"))
                elif c_fill and c_fill != "none":
                    x, y = float(child.attrib.get("x", "0")), float(child.attrib.get("y", "0"))
                    w, h = float(child.attrib["width"]), float(child.attrib["height"])
                    if is_root and x == 0.0 and y == 0.0 and w == size and h == size:
                        tile_rx = float(child.attrib.get("rx", "0"))
                        tile_top, tile_bottom = resolve_tile_fill(c_fill, gradients)
                    else:
                        rects.append(RectSpec(x, y, w, h, parse_hex_color(c_fill)))

    walk(root, None, True)
    if not rects:
        raise ValueError("SVG contains no foreground mark rectangles")
    return SvgMark(
        size, tile_rx, tile_top, tile_bottom, border_rgba, border_width, parse_drop_shadows(root), tuple(rects)
    )


def signed_dist_rounded_rect(fx: float, fy: float, lo: float, hi: float, radius: float) -> float:
    """Signed distance to rounded square [lo, hi]^2 with corner radius; negative inside, positive outside."""
    half, center = (hi - lo) * 0.5, (lo + hi) * 0.5
    qx, qy = abs(fx - center) - (half - radius), abs(fy - center) - (half - radius)
    return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - radius


def sample_tile_pixel(px: int, py: int, geom: tuple[float, float, float, float], mark: SvgMark) -> Rgba:
    """Compute RGBA for a single tile pixel (outer anti-aliased edge, vertical gradient, and subtle inner rim)."""
    lo, hi, radius, border_px = geom
    if px + 1 <= lo or px >= hi or py + 1 <= lo or py >= hi:
        return (0, 0, 0, 0)
    t = max(0.0, min(1.0, (py + 0.5 - lo) / max(hi - lo, 1.0)))
    c0, c1 = mark.tile_top, mark.tile_bottom
    bg_r, bg_g, bg_b = c0[0] + (c1[0] - c0[0]) * t, c0[1] + (c1[1] - c0[1]) * t, c0[2] + (c1[2] - c0[2]) * t
    center_sd = signed_dist_rounded_rect(px + 0.5, py + 0.5, lo, hi, radius)
    if center_sd <= -(border_px + 1.5):
        return (round(bg_r), round(bg_g), round(bg_b), 255)
    if center_sd >= 1.5:
        return (0, 0, 0, 0)

    inside_hits, border_hits = 0, 0
    for sy in range(4):
        fy = py + (sy + 0.5) * 0.25
        for sx in range(4):
            sd = signed_dist_rounded_rect(px + (sx + 0.5) * 0.25, fy, lo, hi, radius)
            if sd <= 0.0:
                inside_hits += 1
                if border_px > 0.0 and sd >= -border_px:
                    border_hits += 1
    if inside_hits == 0:
        return (0, 0, 0, 0)
    if border_hits > 0 and mark.border_rgba is not None:
        bf = border_hits / inside_hits
        br, bg2, bb, _ = mark.border_rgba
        bg_r, bg_g, bg_b = bg_r * (1.0 - bf) + br * bf, bg_g * (1.0 - bf) + bg2 * bf, bg_b * (1.0 - bf) + bb * bf
    return (round(bg_r), round(bg_g), round(bg_b), round((inside_hits / 16.0) * 255.0))


def snapped_fish_transform(mark: SvgMark, size: int, inset: float) -> tuple[float, float, float]:
    """Compute (ox, oy, scale) snapping the fish pixel grid to uniform integer cells on sizes >= 64."""
    raw_scale = (size - 2.0 * inset) / mark.size
    if size < 64:
        return (inset, inset, raw_scale)
    unit = min(min(r.w, r.h) for r in mark.rects)
    min_x, max_x = min(r.x for r in mark.rects), max(r.x + r.w for r in mark.rects)
    min_y, max_y = min(r.y for r in mark.rects), max(r.y + r.h for r in mark.rects)
    cols, rows = round((max_x - min_x) / unit), round((max_y - min_y) / unit)
    cell_px = max(1, round(raw_scale * unit))
    scale = cell_px / unit
    return ((size - cols * cell_px) * 0.5 - min_x * scale, (size - rows * cell_px) * 0.5 - min_y * scale, scale)


def blur_mask_gaussian(mask: list[float], w: int, h: int, sigma: float) -> list[float]:
    """Separable 1D Gaussian blur for smooth fractional-sigma drop shadows and ambient halos."""
    if sigma < 0.25:
        return list(mask)
    rad = max(1, math.ceil(2.5 * sigma))
    inv2s2 = -0.5 / (sigma * sigma)
    raw = [math.exp(d * d * inv2s2) for d in range(-rad, rad + 1)]
    norm = 1.0 / sum(raw)
    ks = tuple((d, v * norm) for d, v in zip(range(-rad, rad + 1), raw, strict=True))
    cx = [max(0, min(w - 1, i)) for i in range(-rad, w + rad)]
    tmp = [0.0] * (w * h)
    for y in range(h):
        row = y * w
        for x in range(w):
            base, acc = x + rad, 0.0
            for d, kw in ks:
                acc += mask[row + cx[base + d]] * kw
            tmp[row + x] = acc
    cy = [max(0, min(h - 1, i)) * w for i in range(-rad, h + rad)]
    dst = [0.0] * (w * h)
    for y in range(h):
        row, base = y * w, y + rad
        for x in range(w):
            acc = 0.0
            for d, kw in ks:
                acc += tmp[cy[base + d] + x] * kw
            dst[row + x] = acc
    return dst


def build_shadow_rgba(
    mark: SvgMark, size: int, inset: float
) -> tuple[int, list[float], list[float], list[float], list[float]]:
    """Composite ordered <feDropShadow> layers in premultiplied RGBA on a compact grid (<= 128x128)."""
    ms = min(size, SHADOW_MASK_MAX)
    ratio = ms / size
    ox, oy, fscale = snapped_fish_transform(mark, size, inset)
    n = ms * ms
    ar, ag, ab, aa = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n
    for spec in mark.shadows:
        dy_ms = round(spec.dy * fscale) * ratio if spec.dy != 0.0 else 0.0
        layer = [0.0] * n
        for rect in mark.rects:
            x0, x1 = (
                max(0, round((ox + rect.x * fscale) * ratio)),
                min(ms, round((ox + (rect.x + rect.w) * fscale) * ratio)),
            )
            y0 = max(0, round((oy + rect.y * fscale) * ratio + dy_ms))
            y1 = min(ms, round((oy + (rect.y + rect.h) * fscale) * ratio + dy_ms))
            for py in range(y0, y1):
                layer[py * ms + x0 : py * ms + x1] = [1.0] * max(0, x1 - x0)
        blurred = blur_mask_gaussian(layer, ms, ms, spec.sigma * fscale * ratio)
        sr, sg, sb = spec.rgb
        for i in range(n):
            a = blurred[i] * spec.opacity
            if a > 0.0:
                inv = 1.0 - a
                ar[i], ag[i], ab[i] = sr * a + ar[i] * inv, sg * a + ag[i] * inv, sb * a + ab[i] * inv
                aa[i] = a + aa[i] * inv
    return (ms, ar, ag, ab, aa)


def bilerp(ch: list[float], idx: tuple[int, int, int, int], tx: float, ty: float) -> float:
    r0, r1, x0, x1 = idx
    return (ch[r0 + x0] * (1.0 - tx) + ch[r0 + x1] * tx) * (1.0 - ty) + (
        ch[r1 + x0] * (1.0 - tx) + ch[r1 + x1] * tx
    ) * ty


def composite_shadow_rgba(
    buf: bytearray, size: int, ms: int, channels: tuple[list[float], list[float], list[float], list[float]]
) -> None:
    """Bilinearly composite premultiplied shadow/halo channels onto tile pixels in buf."""
    ar, ag, ab, aa = channels
    scale = (ms - 1) / max(size - 1, 1)
    for py in range(size):
        fy = py * scale
        y0, ty = int(fy), fy - int(fy)
        r0, r1, dst_row = y0 * ms, min(ms - 1, y0 + 1) * ms, py * size * 4
        for px in range(size):
            off = dst_row + px * 4
            if buf[off + 3] == 0:
                continue
            fx = px * scale
            x0, tx = int(fx), fx - int(fx)
            idx = (r0, r1, x0, min(ms - 1, x0 + 1))
            sa = bilerp(aa, idx, tx, ty)
            if sa <= 0.002:
                continue
            inv = 1.0 - sa
            buf[off] = min(255, max(0, round(buf[off] * inv + bilerp(ar, idx, tx, ty))))
            buf[off + 1] = min(255, max(0, round(buf[off + 1] * inv + bilerp(ag, idx, tx, ty))))
            buf[off + 2] = min(255, max(0, round(buf[off + 2] * inv + bilerp(ab, idx, tx, ty))))


def rasterize_mark(mark: SvgMark, size: int, inset_ratio: float = 0.0) -> bytearray:
    """Rasterize SvgMark to a size x size RGBA bytearray with gradient tile, rim, shadows, and crisp tuna."""
    buf = bytearray(size * size * 4)
    inset = size * inset_ratio
    scale = (size - 2.0 * inset) / mark.size
    border_px = max(1.0, mark.border_width * scale) if (mark.border_rgba and size >= MIN_BORDER_SIZE) else 0.0
    geom = (inset, size - inset, mark.tile_rx * scale, border_px)
    for py in range(size):
        row = py * size * 4
        for px in range(size):
            r, g, b, a = sample_tile_pixel(px, py, geom, mark)
            if a:
                buf[row + px * 4 : row + px * 4 + 4] = bytes((r, g, b, a))

    if mark.shadows and size >= 24:
        ms, ar, ag, ab, aa = build_shadow_rgba(mark, size, inset)
        composite_shadow_rgba(buf, size, ms, (ar, ag, ab, aa))

    ox, oy, fscale = snapped_fish_transform(mark, size, inset)
    for rect in mark.rects:
        x0, y0 = max(0, round(ox + rect.x * fscale)), max(0, round(oy + rect.y * fscale))
        x1, y1 = min(size, round(ox + (rect.x + rect.w) * fscale)), min(size, round(oy + (rect.y + rect.h) * fscale))
        span = bytes(rect.rgba) * max(0, x1 - x0)
        for py in range(y0, y1):
            start = (py * size + x0) * 4
            buf[start : start + len(span)] = span
    return buf


def png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def encode_png(size: int, rgba: bytes | bytearray) -> bytes:
    """Encode a square RGBA buffer as an uncompressed-filter PNG with deterministic zlib level 9."""
    stride = size * 4
    raw = bytearray((stride + 1) * size)
    for y in range(size):
        dst, src = y * (stride + 1), y * stride
        raw[dst + 1 : dst + 1 + stride] = rgba[src : src + stride]
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=9)
    return b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", idat) + png_chunk(b"IEND", b"")


def build_ico(mark: SvgMark, sizes: tuple[int, ...] = ICO_SIZES) -> bytes:
    """Build a multi-resolution Windows .ico container embedding PNG frames."""
    pngs = [(sz, encode_png(sz, rasterize_mark(mark, sz, inset_ratio=0.0))) for sz in sizes]
    offset = 6 + 16 * len(pngs)
    entries = []
    for sz, data in pngs:
        dim = 0 if sz >= 256 else sz
        entries.append(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset))
        offset += len(data)
    return struct.pack("<HHH", 0, 1, len(pngs)) + b"".join(entries) + b"".join(d for _, d in pngs)


def build_icns(mark: SvgMark, entries: tuple[tuple[bytes, int], ...] = ICNS_ENTRIES) -> bytes:
    """Build a macOS .icns container with PNG chunks (ic07..ic10) sized to macOS Dock proportions."""
    chunks = []
    for ostype, sz in entries:
        png = encode_png(sz, rasterize_mark(mark, sz, inset_ratio=MACOS_INSET_RATIO))
        chunks.append(ostype + struct.pack(">I", 8 + len(png)) + png)
    body = b"".join(chunks)
    return b"icns" + struct.pack(">I", 8 + len(body)) + body


def write_appiconset(out_dir: Path, light_mark: SvgMark, dark_mark: SvgMark) -> None:
    """Write a macOS AppIcon.appiconset with Light and Dark 1024px appearances for actool."""
    if out_dir.parent.suffix == ".xcassets":
        root_contents = {"info": {"author": "tona", "version": 1}}
        write_if_changed(out_dir.parent / "Contents.json", (json.dumps(root_contents, indent=2) + "\n").encode("utf-8"))
    for name, m in (("icon-light-1024.png", light_mark), ("icon-dark-1024.png", dark_mark)):
        write_if_changed(out_dir / name, encode_png(1024, rasterize_mark(m, 1024, MACOS_INSET_RATIO)))
    contents = {
        "images": [
            {"filename": "icon-light-1024.png", "idiom": "mac", "scale": "2x", "size": "512x512"},
            {
                "appearances": [{"appearance": "luminosity", "value": "dark"}],
                "filename": "icon-dark-1024.png",
                "idiom": "mac",
                "scale": "2x",
                "size": "512x512",
            },
        ],
        "info": {"author": "tona", "version": 1},
    }
    write_if_changed(out_dir / "Contents.json", (json.dumps(contents, indent=2) + "\n").encode("utf-8"))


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
    """Emit deterministic C++ source implementing installer/core/desktop/icons.h."""
    header = (
        "// Copyright the Tona contributors.\n"
        "// SPDX-License-Identifier: MIT\n"
        "// Generated by tools/gen_app_icons.py from docs/brand/tona-mark.svg. Do not edit.\n"
        '#include "core/desktop/icons.h"\n\nnamespace tona::install {\n\n'
    )
    arrays = "\n\n".join(
        format_cpp_array(n, d)
        for n, d in (
            ("tona_icon_svg", svg_bytes),
            ("tona_icon_png", png256),
            ("tona_icon_icns", icns),
            ("tona_icon_ico", ico),
        )
    )
    return header + arrays + "\n\n}  // namespace tona::install\n"


def write_if_changed(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not (path.exists() and path.read_bytes() == data):
        path.write_bytes(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--svg", type=Path, default=DEFAULT_SVG, help="source light SVG mark")
    parser.add_argument("--dark-svg", type=Path, default=DEFAULT_DARK_SVG, help="source dark SVG mark")
    parser.add_argument("--cpp", type=Path, help="output C++ source file")
    parser.add_argument("--out-dir", type=Path, help="output directory for tona-icon-256.png, tona.ico, tona.icns")
    parser.add_argument("--appiconset", type=Path, help="output AppIcon.appiconset directory for macOS actool")
    args = parser.parse_args(argv)
    if args.cpp is None and args.out_dir is None and args.appiconset is None:
        parser.error("give --cpp OUT.cpp, --out-dir DIR, and/or --appiconset DIR")

    svg_bytes = args.svg.read_bytes()
    mark = parse_svg_mark(svg_bytes.decode("utf-8"))
    if args.cpp is not None or args.out_dir is not None:
        png256, ico, icns = encode_png(256, rasterize_mark(mark, 256, 0.0)), build_ico(mark), build_icns(mark)
        if args.cpp is not None:
            write_if_changed(args.cpp, generate_cpp(svg_bytes, png256, icns, ico).encode("utf-8"))
        if args.out_dir is not None:
            for name, payload in (("tona-icon-256.png", png256), ("tona.ico", ico), ("tona.icns", icns)):
                write_if_changed(args.out_dir / name, payload)
    if args.appiconset is not None:
        write_appiconset(args.appiconset, mark, parse_svg_mark(args.dark_svg.read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
