# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for tools/gen_app_icons.py (PNG, ICO, ICNS, and C++ icon embedding from docs/brand/tona-mark.svg)."""

import struct
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import gen_app_icons as icons  # noqa: E402

PNG_SIG = b"\x89PNG\r\n\x1a\n"


def test_parse_hex_color():
    assert icons.parse_hex_color("#0f3b3e") == (15, 59, 62, 255)
    assert icons.parse_hex_color("#fff") == (255, 255, 255, 255)
    with pytest.raises(ValueError, match="unsupported color"):
        icons.parse_hex_color("#12345")


def test_parse_svg_mark_real_and_errors():
    svg_text = (REPO / "docs/brand/tona-mark.svg").read_text(encoding="utf-8")
    mark = icons.parse_svg_mark(svg_text)
    assert mark.size == 32.0
    assert mark.tile_rx == 7.0
    assert mark.tile_rgba == (15, 59, 62, 255)
    assert len(mark.rects) > 10

    with pytest.raises(ValueError, match="square viewBox"):
        icons.parse_svg_mark('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 16"/>')
    with pytest.raises(ValueError, match="no foreground"):
        icons.parse_svg_mark(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
            '<rect width="32" height="32" rx="7" fill="#0f3b3e"/></svg>'
        )


def test_rasterize_png_ico_icns():
    svg_text = (REPO / "docs/brand/tona-mark.svg").read_text(encoding="utf-8")
    mark = icons.parse_svg_mark(svg_text)

    rgba = icons.rasterize_mark(mark, 64, inset_ratio=0.0)
    # Outer corner (0, 0) is transparent outside the rx=7 rounded tile
    assert rgba[3] == 0
    # Tile interior (32, 8) is Petrol #0f3b3e opaque
    off = (8 * 64 + 32) * 4
    assert tuple(rgba[off : off + 4]) == (15, 59, 62, 255)
    # Inset macOS tile has transparent top edge
    mac_rgba = icons.rasterize_mark(mark, 64, inset_ratio=icons.MACOS_INSET_RATIO)
    assert mac_rgba[(1 * 64 + 32) * 4 + 3] == 0

    png = icons.encode_png(64, rgba)
    assert png.startswith(PNG_SIG)
    w, h = struct.unpack(">II", png[16:24])
    assert (w, h) == (64, 64)

    ico = icons.build_ico(mark)
    reserved, kind, count = struct.unpack("<HHH", ico[:6])
    assert (reserved, kind, count) == (0, 1, len(icons.ICO_SIZES))
    for i in range(count):
        _, _, _, _, _, bpp, size, offset = struct.unpack("<BBBBHHII", ico[6 + i * 16 : 6 + (i + 1) * 16])
        assert bpp == 32
        assert ico[offset : offset + 8] == PNG_SIG
        assert size > 64

    icns = icons.build_icns(mark)
    assert icns[:4] == b"icns"
    total_len = struct.unpack(">I", icns[4:8])[0]
    assert total_len == len(icns)
    pos = 8
    seen = []
    while pos < len(icns):
        tag = icns[pos : pos + 4]
        chunk_len = struct.unpack(">I", icns[pos + 4 : pos + 8])[0]
        assert icns[pos + 8 : pos + 16] == PNG_SIG
        seen.append(tag)
        pos += chunk_len
    assert seen == [b"ic07", b"ic08", b"ic09", b"ic10"]


def test_cli_cpp_and_out_dir_match_committed_png(tmp_path: Path):
    cpp_out = tmp_path / "icons.cpp"
    dir_out = tmp_path / "out"
    assert icons.main(["--svg", str(icons.DEFAULT_SVG), "--cpp", str(cpp_out), "--out-dir", str(dir_out)]) == 0
    cpp_text = cpp_out.read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: MIT" in cpp_text
    for fn in ("tona_icon_svg", "tona_icon_png", "tona_icon_icns", "tona_icon_ico"):
        assert f"std::span<const uint8_t> {fn}()" in cpp_text

    # Re-running is deterministic and hits the unchanged-file fast path
    assert icons.main(["--svg", str(icons.DEFAULT_SVG), "--cpp", str(cpp_out)]) == 0
    assert cpp_out.read_text(encoding="utf-8") == cpp_text

    # Committed docs/brand/tona-icon-256.png stays byte-identical to generator output
    committed_png = REPO / "docs/brand/tona-icon-256.png"
    assert committed_png.read_bytes() == (dir_out / "tona-icon-256.png").read_bytes()
    assert (dir_out / "tona.ico").read_bytes()[:4] == b"\x00\x00\x01\x00"
    assert (dir_out / "tona.icns").read_bytes()[:4] == b"icns"
