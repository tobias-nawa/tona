# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Deterministic zero-dependency generator for the 10-page synthetic Helios-9 handbook PDF.

Generates ``helios-9-handbuch.pdf`` containing invented, contamination-free technical facts
spread across pages 1-10 (error codes, ports, VLAN, spare parts, and procedures) for
reproducible RAG and live UX evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import zlib
from pathlib import Path

_FIXTURES_DIR = str(Path(__file__).resolve().parent)
if _FIXTURES_DIR not in sys.path:
    sys.path.insert(0, _FIXTURES_DIR)

from handbook_pages_part1 import (  # noqa: E402
    CHROME_DOC_PREFIX,
    CHROME_HEADER,
    HANDBOOK_AUTHOR,
    HANDBOOK_SUBJECT,
    HANDBOOK_TITLE,
    MARGIN_L,
    MARGIN_R,
    PAGE_COUNTER_FMT,
    PAGE_H,
    PAGE_W,
    TOTAL_PAGES,
    build_first_half,
)
from handbook_pages_part2 import build_second_half  # noqa: E402

CONTENT_W = MARGIN_R - MARGIN_L
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "helios-9-handbuch.pdf"

Point = tuple[float, float]
Box = tuple[float, float, float, float]
Rgb = tuple[float, float, float]


def pdf_escape_winansi(text: str) -> str:
    """Encode Unicode text as a WinAnsi (cp1252) PDF literal string with octal escapes."""
    raw = text.encode("cp1252", errors="replace")
    out: list[str] = []
    for byte in raw:
        if byte in (0x28, 0x29, 0x5C):
            out.append("\\" + chr(byte))
        elif 0x20 <= byte <= 0x7E:
            out.append(chr(byte))
        else:
            out.append(f"\\{byte:03o}")
    return "".join(out)


def _wrap_text(text: str, font_size: float, max_width: float, mono: bool = False) -> list[str]:
    """Word-wrap text using conservative average character widths for Helvetica and Courier."""
    char_w = font_size * (0.60 if mono else 0.50)
    max_chars = max(12, int(max_width / char_w))
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


class PageBuilder:
    """Builds a single A4 PDF page content stream with simple typography and tables."""

    def __init__(self, page_num: int, header_section: str, show_chrome: bool = True) -> None:
        self.page_num = page_num
        self.header_section = header_section
        self.ops: list[str] = []
        self.y = PAGE_H - 72.0
        if show_chrome:
            self._draw_chrome()

    def _draw_chrome(self) -> None:
        muted = (0.35, 0.38, 0.42)
        rule = (0.72, 0.76, 0.80)
        self.draw_text((MARGIN_L, PAGE_H - 36.0), CHROME_HEADER, "F1", 8.5, muted)
        self.draw_text((MARGIN_R - 140.0, PAGE_H - 36.0), CHROME_DOC_PREFIX, "F3", 8.5, muted)
        self.draw_line((MARGIN_L, PAGE_H - 44.0), (MARGIN_R, PAGE_H - 44.0), 0.6, rule)

        self.draw_line((MARGIN_L, 48.0), (MARGIN_R, 48.0), 0.6, rule)
        self.draw_text((MARGIN_L, 34.0), self.header_section, "F1", 8.5, muted)
        counter = PAGE_COUNTER_FMT.format(page=self.page_num, total=TOTAL_PAGES)
        self.draw_text((MARGIN_R - 72.0, 34.0), counter, "F1", 8.5, muted)
        self.y = PAGE_H - 70.0

    def draw_line(self, start: Point, end: Point, width: float = 0.5, rgb: Rgb = (0.75, 0.78, 0.82)) -> None:
        r, g, b = rgb
        x1, y1 = start
        x2, y2 = end
        self.ops.append(f"q {width:.2f} w {r:.2f} {g:.2f} {b:.2f} RG {x1:.1f} {y1:.1f} m {x2:.1f} {y2:.1f} l S Q")

    def draw_rect(
        self,
        box: Box,
        fill_rgb: Rgb | None = None,
        stroke_rgb: Rgb | None = None,
        line_w: float = 0.6,
    ) -> None:
        x, y, w, h = box
        parts = ["q", f"{line_w:.2f} w"]
        if fill_rgb is not None:
            parts.append(f"{fill_rgb[0]:.2f} {fill_rgb[1]:.2f} {fill_rgb[2]:.2f} rg")
        if stroke_rgb is not None:
            parts.append(f"{stroke_rgb[0]:.2f} {stroke_rgb[1]:.2f} {stroke_rgb[2]:.2f} RG")
        op = "B" if (fill_rgb and stroke_rgb) else ("f" if fill_rgb else "S")
        parts.append(f"{x:.1f} {y:.1f} {w:.1f} {h:.1f} re {op} Q")
        self.ops.append(" ".join(parts))

    def draw_text(
        self,
        pos: Point,
        text: str,
        font: str = "F1",
        size: float = 10.0,
        rgb: Rgb = (0.10, 0.12, 0.14),
    ) -> None:
        x, y = pos
        r, g, b = rgb
        esc = pdf_escape_winansi(text)
        self.ops.append(f"BT /{font} {size:.1f} Tf {r:.2f} {g:.2f} {b:.2f} rg 1 0 0 1 {x:.1f} {y:.1f} Tm ({esc}) Tj ET")

    def gap(self, pts: float) -> None:
        self.y -= pts

    def h1(self, title: str) -> None:
        self.y -= 4.0
        self.draw_text((MARGIN_L, self.y), title, "F2", 15.0, (0.06, 0.23, 0.24))
        self.y -= 7.0
        self.draw_line((MARGIN_L, self.y), (MARGIN_R, self.y), 1.2, (0.05, 0.49, 0.48))
        self.y -= 16.0

    def h2(self, title: str) -> None:
        self.y -= 6.0
        self.draw_text((MARGIN_L, self.y), title, "F2", 11.5, (0.06, 0.23, 0.24))
        self.y -= 15.0

    def para(self, text: str, size: float = 9.8, indent: float = 0.0, bold: bool = False) -> None:
        font = "F2" if bold else "F1"
        leading = size * 1.42
        for line in _wrap_text(text, size, CONTENT_W - indent):
            self.draw_text((MARGIN_L + indent, self.y), line, font, size)
            self.y -= leading
        self.y -= 4.0

    def bullet(self, label: str, body: str, size: float = 9.6) -> None:
        full = f"- {label}: {body}" if label else f"- {body}"
        leading = size * 1.40
        lines = _wrap_text(full, size, CONTENT_W - 14.0)
        for idx, line in enumerate(lines):
            x = MARGIN_L + (6.0 if idx == 0 else 14.0)
            self.draw_text((x, self.y), line, "F1", size)
            self.y -= leading
        self.y -= 2.5

    def callout(self, title: str, lines: list[str], accent: Rgb = (0.05, 0.49, 0.48)) -> None:
        wrapped: list[str] = []
        for item in lines:
            wrapped.extend(_wrap_text(item, 9.4, CONTENT_W - 26.0))
        box_h = 26.0 + len(wrapped) * 13.4 + 8.0
        top_y = self.y + 8.0
        bot_y = top_y - box_h
        self.draw_rect((MARGIN_L, bot_y, CONTENT_W, box_h), fill_rgb=(0.95, 0.97, 0.97), stroke_rgb=(0.80, 0.86, 0.86))
        self.draw_rect((MARGIN_L, bot_y, 3.5, box_h), fill_rgb=accent)
        cy = top_y - 17.0
        self.draw_text((MARGIN_L + 12.0, cy), title, "F2", 10.0, (0.06, 0.23, 0.24))
        cy -= 15.0
        for line in wrapped:
            self.draw_text((MARGIN_L + 12.0, cy), line, "F1", 9.4)
            cy -= 13.4
        self.y = bot_y - 12.0

    def table(self, headers: list[str], rows: list[list[str]], col_widths: list[float], size: float = 8.9) -> None:
        pad_x = 5.0
        leading = size * 1.35
        total_w = sum(col_widths)

        hdr_h = 20.0
        top_y = self.y + 8.0
        self.draw_rect((MARGIN_L, top_y - hdr_h, total_w, hdr_h), fill_rgb=(0.06, 0.23, 0.24))
        cx = MARGIN_L
        for title, cw in zip(headers, col_widths, strict=True):
            self.draw_text((cx + pad_x, top_y - 13.5), title, "F2", size, (1.0, 1.0, 1.0))
            cx += cw
        cur_y = top_y - hdr_h

        for r_idx, row in enumerate(rows):
            cell_lines = [_wrap_text(cell, size, cw - 2.0 * pad_x) for cell, cw in zip(row, col_widths, strict=True)]
            row_h = max(18.0, max(len(cl) for cl in cell_lines) * leading + 8.0)
            fill = (0.97, 0.98, 0.98) if (r_idx % 2 == 1) else (1.0, 1.0, 1.0)
            self.draw_rect((MARGIN_L, cur_y - row_h, total_w, row_h), fill, (0.82, 0.85, 0.87), 0.45)

            cx = MARGIN_L
            for c_idx, (lines, cw) in enumerate(zip(cell_lines, col_widths, strict=True)):
                font = "F2" if c_idx == 0 else "F1"
                ty = cur_y - 12.5
                for line in lines:
                    self.draw_text((cx + pad_x, ty), line, font, size)
                    ty -= leading
                cx += cw
            cur_y -= row_h

        self.y = cur_y - 12.0

    def stream_bytes(self) -> bytes:
        return ("\n".join(self.ops) + "\n").encode("ascii")


def build_pages() -> list[bytes]:
    """Construct all 10 content streams of the Helios-9 technical handbook."""
    pages = build_first_half(PageBuilder) + build_second_half(PageBuilder)
    return [p.stream_bytes() for p in pages]


def build_pdf(page_streams: list[bytes]) -> bytes:
    """Assemble a deterministic, cross-OS PDF 1.4 binary using uncompressed content streams."""
    objects: list[bytes] = [b"", b""]

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    f1 = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    f2 = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    f3 = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>")
    resources = f"<< /Font << /F1 {f1} 0 R /F2 {f2} 0 R /F3 {f3} 0 R >> >>"

    page_ids: list[int] = []
    for raw_stream in page_streams:
        # Uncompressed streams avoid zlib vs zlib-ng byte differences across operating systems.
        stream_obj = f"<< /Length {len(raw_stream)} >>\nstream\n".encode("ascii") + raw_stream + b"endstream"
        content_id = add_obj(stream_obj)
        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W:.0f} {PAGE_H:.0f}] "
            f"/Resources {resources} /Contents {content_id} 0 R >>"
        ).encode("ascii")
        page_ids.append(add_obj(page_dict))

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [ {kids} ] /Count {len(page_ids)} >>".encode("ascii")

    title_esc = pdf_escape_winansi(HANDBOOK_TITLE)
    author_esc = pdf_escape_winansi(HANDBOOK_AUTHOR)
    subject_esc = pdf_escape_winansi(HANDBOOK_SUBJECT)
    info_id = add_obj(
        (
            f"<< /Title ({title_esc}) /Author ({author_esc}) /Subject ({subject_esc}) "
            "/Creator (gen_handbook.py) /Producer (Tona UX Fixture Generator) "
            "/CreationDate (D:20261114120000+01'00') /ModDate (D:20261114120000+01'00') >>"
        ).encode("ascii")
    )
    return _serialize_pdf(objects, info_id)


def _serialize_pdf(objects: list[bytes], info_id: int) -> bytes:
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info {info_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")
    out.extend(trailer)
    return bytes(out)


def generate_handbook_bytes() -> bytes:
    """Return the deterministic uncompressed bytes of the 10-page Helios-9 handbook PDF."""
    return build_pdf(build_pages())


def _unescape_pdf_literal(raw: str) -> str:
    """Decode a WinAnsi-escaped PDF literal string back to Unicode text."""
    out = bytearray()
    idx = 0
    length = len(raw)
    while idx < length:
        ch = raw[idx]
        if ch == "\\" and idx + 1 < length:
            nxt = raw[idx + 1]
            if "0" <= nxt <= "7":
                oct_str = raw[idx + 1 : idx + 4]
                out.append(int(oct_str, 8) & 0xFF)
                idx += 1 + len(oct_str)
            else:
                out.append(ord(nxt))
                idx += 2
        else:
            out.append(ord(ch) & 0xFF)
            idx += 1
    return out.decode("cp1252", errors="replace")


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract literal text runs from FlateDecode or raw PDF content streams without external tools."""
    chunks: list[str] = []
    stream_re = re.compile(rb"stream\r?\n(.*?)\r?\n?endstream", re.DOTALL)
    text_re = re.compile(r"\(((?:\\.|[^\\)])*)\)\s*Tj")
    for match in stream_re.finditer(pdf_bytes):
        blob = match.group(1)
        try:
            decoded = zlib.decompress(blob).decode("latin1")
        except zlib.error:
            decoded = blob.decode("latin1", errors="replace")
        for lit in text_re.finditer(decoded):
            chunks.append(_unescape_pdf_literal(lit.group(1)))
    return "\n".join(chunks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or verify the synthetic 10-page Helios-9 handbook PDF.")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT, help="Target PDF path.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that the target PDF exists and matches the deterministic generator byte-for-byte.",
    )
    args = parser.parse_args(argv)
    expected = generate_handbook_bytes()
    expected_sha = hashlib.sha256(expected).hexdigest()

    if args.check:
        if not args.output.is_file():
            print(f"MISSING: {args.output}", file=sys.stderr)
            return 1
        actual = args.output.read_bytes()
        actual_sha = hashlib.sha256(actual).hexdigest()
        if actual != expected:
            print(f"MISMATCH: {args.output} ({actual_sha} != {expected_sha})", file=sys.stderr)
            return 1
        print(f"OK: {args.output} ({len(actual)} bytes, sha256={actual_sha})")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(expected)
    print(f"Wrote {args.output} ({len(expected)} bytes, {TOTAL_PAGES} pages, sha256={expected_sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
