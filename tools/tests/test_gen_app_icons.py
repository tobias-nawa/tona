# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for tools/gen_app_icons.py (Light E2 + shadow, Dark D companion, ICO, ICNS, AppIcon.appiconset)."""

import json
import struct
import sys
import zlib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import gen_app_icons as icons  # noqa: E402

PNG_SIG = b"\x89PNG\r\n\x1a\n"


def decode_png_raw(data: bytes) -> tuple[bytes, bytes]:
    """Return (ihdr, decompressed_scanlines) so pixel checks are independent of zlib vs zlib-ng."""
    assert data.startswith(PNG_SIG)
    pos = len(PNG_SIG)
    ihdr = b""
    idat = bytearray()
    while pos < len(data):
        length, kind = struct.unpack(">I4s", data[pos : pos + 8])
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            ihdr = payload
        elif kind == b"IDAT":
            idat.extend(payload)
    return ihdr, zlib.decompress(bytes(idat))


def test_parse_hex_color():
    assert icons.parse_hex_color("#1b3152") == (27, 49, 82, 255)
    assert icons.parse_hex_color("#fff") == (255, 255, 255, 255)
    with pytest.raises(ValueError, match="unsupported color"):
        icons.parse_hex_color("#12345")


def test_parse_svg_marks_and_errors():
    light_text = (REPO / "docs/brand/tona-mark.svg").read_text(encoding="utf-8")
    light = icons.parse_svg_mark(light_text)
    assert light.size == 50.0
    assert light.tile_rx == 11.0
    assert light.tile_top == (248, 252, 255, 255)
    assert light.tile_bottom == (227, 239, 248, 255)
    assert light.border_rgba == (205, 224, 237, 255)
    assert len(light.shadows) == 2
    assert light.shadows[0].rgb == (10, 42, 68)
    assert len(light.rects) > 10

    dark_text = (REPO / "docs/brand/tona-mark-dark.svg").read_text(encoding="utf-8")
    dark = icons.parse_svg_mark(dark_text)
    assert dark.tile_top == (28, 51, 86, 255)
    assert dark.tile_bottom == (14, 28, 51, 255)
    assert dark.border_rgba == (43, 73, 117, 255)
    assert len(dark.shadows) == 2
    assert dark.shadows[0].rgb == (145, 205, 245)
    assert dark.shadows[1].rgb == (2, 7, 16)

    with pytest.raises(ValueError, match="square viewBox"):
        icons.parse_svg_mark('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 16"/>')
    with pytest.raises(ValueError, match="no foreground"):
        icons.parse_svg_mark(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 50 50">'
            '<rect width="50" height="50" rx="11" fill="#1b3152"/></svg>'
        )
    with pytest.raises(ValueError, match="unknown gradient"):
        icons.parse_svg_mark(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 50 50">'
            '<rect width="50" height="50" fill="url(#missing)"/><rect x="10" y="10" width="2" height="2" fill="#fff"/>'
            "</svg>"
        )


def test_rasterize_png_ico_icns():
    light = icons.parse_svg_mark((REPO / "docs/brand/tona-mark.svg").read_text(encoding="utf-8"))
    dark = icons.parse_svg_mark((REPO / "docs/brand/tona-mark-dark.svg").read_text(encoding="utf-8"))

    rgba = icons.rasterize_mark(light, 64, inset_ratio=0.0)
    # Outer corner (0, 0) is transparent outside the rounded tile
    assert rgba[3] == 0
    # Upper tile interior is light Nordic Mist
    off = (8 * 64 + 32) * 4
    assert rgba[off] > 235 and rgba[off + 2] > 245 and rgba[off + 3] == 255
    # Inset macOS tile has transparent top border
    mac_rgba = icons.rasterize_mark(dark, 64, inset_ratio=icons.MACOS_INSET_RATIO)
    assert mac_rgba[(1 * 64 + 32) * 4 + 3] == 0

    png = icons.encode_png(64, rgba)
    assert png.startswith(PNG_SIG)
    w, h = struct.unpack(">II", png[16:24])
    assert (w, h) == (64, 64)

    ico = icons.build_ico(light, sizes=(16, 32, 48))
    reserved, kind, count = struct.unpack("<HHH", ico[:6])
    assert (reserved, kind, count) == (0, 1, 3)
    for i in range(count):
        _, _, _, _, _, bpp, size, offset = struct.unpack("<BBBBHHII", ico[6 + i * 16 : 6 + (i + 1) * 16])
        assert bpp == 32
        assert ico[offset : offset + 8] == PNG_SIG
        assert size > 64

    icns = icons.build_icns(dark, entries=((b"ic07", 128),))
    assert icns[:4] == b"icns"
    assert struct.unpack(">I", icns[4:8])[0] == len(icns)
    assert icns[8:12] == b"ic07"
    assert icns[16:24] == PNG_SIG


def test_cli_outputs_and_committed_pngs(tmp_path: Path):
    cpp_out = tmp_path / "icons.cpp"
    dir_out = tmp_path / "light"
    dark_out = tmp_path / "dark"
    appiconset = tmp_path / "AppIcon.appiconset"

    assert (
        icons.main(
            [
                "--svg",
                str(icons.DEFAULT_SVG),
                "--dark-svg",
                str(icons.DEFAULT_DARK_SVG),
                "--cpp",
                str(cpp_out),
                "--out-dir",
                str(dir_out),
                "--appiconset",
                str(appiconset),
            ]
        )
        == 0
    )
    cpp_text = cpp_out.read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: MIT" in cpp_text
    for fn in ("tona_icon_svg", "tona_icon_png", "tona_icon_icns", "tona_icon_ico"):
        assert f"std::span<const uint8_t> {fn}()" in cpp_text

    # Re-running is deterministic and hits the unchanged-file fast path
    assert icons.main(["--svg", str(icons.DEFAULT_SVG), "--cpp", str(cpp_out)]) == 0
    assert cpp_out.read_text(encoding="utf-8") == cpp_text

    # Committed PNGs match generator output pixel-for-pixel (independent of zlib vs zlib-ng)
    assert decode_png_raw((REPO / "docs/brand/tona-icon-256.png").read_bytes()) == decode_png_raw(
        (dir_out / "tona-icon-256.png").read_bytes()
    )
    assert icons.main(["--svg", str(icons.DEFAULT_DARK_SVG), "--out-dir", str(dark_out)]) == 0
    assert decode_png_raw((REPO / "docs/brand/tona-icon-dark-256.png").read_bytes()) == decode_png_raw(
        (dark_out / "tona-icon-256.png").read_bytes()
    )

    # AppIcon.appiconset carries Light + Dark 1024px PNGs and valid Contents.json
    manifest = json.loads((appiconset / "Contents.json").read_text(encoding="utf-8"))
    assert len(manifest["images"]) == 2
    assert (appiconset / "icon-light-1024.png").read_bytes()[:8] == PNG_SIG
    assert (appiconset / "icon-dark-1024.png").read_bytes()[:8] == PNG_SIG


def test_appiconset_light_and_dark_contents(tmp_path: Path):
    """--appiconset inside *.xcassets emits root Contents.json, Light and Dark entries, and 1024px PNGs."""
    xcassets = tmp_path / "Assets.xcassets"
    appiconset = xcassets / "AppIcon.appiconset"
    assert icons.main(["--appiconset", str(appiconset)]) == 0

    root_manifest = json.loads((xcassets / "Contents.json").read_text(encoding="utf-8"))
    assert root_manifest == {"info": {"author": "tona", "version": 1}}

    manifest = json.loads((appiconset / "Contents.json").read_text(encoding="utf-8"))
    assert manifest["info"] == {"author": "tona", "version": 1}
    images = manifest["images"]
    assert len(images) == 2

    light_entries = [img for img in images if "appearances" not in img]
    dark_entries = [img for img in images if img.get("appearances") == [{"appearance": "luminosity", "value": "dark"}]]
    assert len(light_entries) == 1
    assert len(dark_entries) == 1

    light_entry, dark_entry = light_entries[0], dark_entries[0]
    for entry in (light_entry, dark_entry):
        assert entry["idiom"] == "mac"
        assert entry["size"] == "512x512"
        assert entry["scale"] == "2x"
        png_bytes = (appiconset / entry["filename"]).read_bytes()
        ihdr, _ = decode_png_raw(png_bytes)
        w, h = struct.unpack(">II", ihdr[:8])
        assert (w, h) == (1024, 1024)

    light_raw = decode_png_raw((appiconset / light_entry["filename"]).read_bytes())[1]
    dark_raw = decode_png_raw((appiconset / dark_entry["filename"]).read_bytes())[1]
    assert light_raw != dark_raw
