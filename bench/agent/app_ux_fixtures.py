# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Synthetic fixture generator for the live tona-app Playwright UX journey runner.

Generates all 9 contamination-free test fixtures into a caller-supplied directory using only the
Python standard library (plus optional espeak-ng TTS when requested and installed).
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import struct
import subprocess
import sys
import wave
import zipfile
from pathlib import Path

_AGENT_DIR = str(Path(__file__).resolve().parent)
_FIXTURES_MOD_DIR = str(Path(__file__).resolve().parent / "fixtures")
for _p in (_AGENT_DIR, _FIXTURES_MOD_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import app_ux_png as png_mod  # noqa: E402
import app_ux_prompts as prompts  # noqa: E402
import gen_handbook  # noqa: E402

HANDBOOK_COMMITTED = Path(__file__).resolve().parent / "fixtures" / "helios-9-handbuch.pdf"

EXPECTED_FIXTURES: tuple[str, ...] = (
    "helios-9-handbuch.pdf",
    "cv-max-example.pdf",
    "kunden-geheimvertrag.pdf",
    "rechnung-scan.png",
    "projekt-budget.csv",
    "unterlagen-paket.zip",
    "batch-folder",
    "kunden-memo.wav",
    "tona-ui-screenshot.png",
)


def _write_simple_pdf(path: Path, lines: tuple[str, ...]) -> None:
    """Write a deterministic single-page PDF 1.4 containing plain Helvetica text lines."""
    ops = ["BT", "/F1 11 Tf", "50 760 Td", "16 TL"]
    for idx, line in enumerate(lines):
        esc = gen_handbook.pdf_escape_winansi(line)
        prefix = "" if idx == 0 else "T* "
        ops.append(f"{prefix}({esc}) Tj")
    ops.append("ET")
    stream = ("\n".join(ops) + "\n").encode("ascii")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    path.write_bytes(bytes(out))


def _write_invoice_scan_png(path: Path) -> None:
    """Render a high-contrast synthetic scanned invoice PNG readable by OCR and VLM."""
    canvas = png_mod.PngCanvas(864, 520, bg=(252, 252, 250))
    canvas.fill_rect((40, 108, 784, 3), (30, 34, 38))
    canvas.fill_rect((40, 278, 784, 2), (50, 56, 62))
    canvas.fill_rect((40, 348, 784, 2), (180, 186, 192))

    y = 36
    for text, scale in prompts.INVOICE_SCAN_LINES:
        if text:
            canvas.draw_text((44, y), text, scale=scale, color=(20, 24, 28))
        y += 14 + scale * 10
    path.write_bytes(canvas.to_png_bytes())


def _write_ui_screenshot_png(path: Path) -> None:
    """Render a synthetic Tona UI mockup PNG with sidebar items and a Canvas weather chart."""
    canvas = png_mod.PngCanvas(960, 560, bg=(255, 255, 255))
    # Left sidebar panel
    canvas.fill_rect((0, 0, 220, 560), (244, 247, 247))
    canvas.fill_rect((220, 0, 2, 560), (218, 226, 226))
    canvas.draw_text((24, 24), "TONA", scale=3, color=(15, 59, 61))

    sidebar_labels = (
        "NEW CHAT",
        "SEARCH CTRL K",
        "CHATS",
        "NOTES",
        "DOCUMENTS",
        "SOURCES",
        "SCHEDULED",
        "KNOWLEDGE",
    )
    sy = 78
    for label in sidebar_labels:
        canvas.draw_text((24, sy), label, scale=2, color=(32, 44, 46))
        sy += 34
    canvas.draw_text((24, 512), "SETTINGS", scale=2, color=(32, 44, 46))

    # Center chat column
    canvas.draw_text((246, 24), "WETTER PUCHHEIM", scale=2, color=(24, 30, 34))
    canvas.fill_rect((244, 60, 290, 64), (240, 244, 244))
    canvas.draw_text((254, 78), "5-TAGE PUCHHEIM", scale=2, color=(30, 38, 40))

    # Right Canvas pane with weather bar chart and dark hover tooltip for Wednesday (2 C)
    canvas.fill_rect((556, 0, 2, 560), (218, 226, 226))
    canvas.draw_text((580, 24), "CANVAS: 5-TAGE TEMPERATUR", scale=2, color=(15, 59, 61))
    canvas.stroke_rect((576, 64, 360, 440), (206, 216, 216), thickness=2)
    canvas.draw_text((596, 82), "PUCHHEIM 5-TAGE CHART", scale=2, color=(24, 32, 34))

    bars = (("MI", 2, 70), ("DO", 3, 100), ("FR", 4, 130), ("SA", 5, 160), ("SO", 6, 190))
    bx = 608
    for day, _temp, height in bars:
        canvas.fill_rect((bx, 440 - height, 38, height), (14, 124, 122))
        canvas.draw_text((bx + 6, 452), day, scale=2, color=(30, 38, 40))
        bx += 62

    # Dark hover tooltip highlighting Wednesday 2 °C
    canvas.fill_rect((594, 152, 232, 92), (24, 32, 36))
    canvas.draw_text((610, 170), "MITTWOCH (MI)", scale=2, color=(245, 248, 248))
    canvas.draw_text((610, 206), "HOECHSTTEMP: 2 °C", scale=2, color=(140, 235, 225))
    path.write_bytes(canvas.to_png_bytes())


def _write_budget_csv(path: Path) -> None:
    """Write the synthetic 4-project budget CSV (Summe_EUR total = 15150)."""
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerows(prompts.BUDGET_CSV_ROWS)


def _write_archive_zip(path: Path) -> None:
    """Write a deterministic ZIP archive with two plain text entries."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, body in sorted(prompts.ZIP_ARCHIVE_MEMBERS.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 8, 12, 0, 0))
            zf.writestr(info, body.encode("utf-8"))


def _write_batch_folder(folder: Path) -> None:
    """Write the 3 synthetic German meeting notes for batch-job preview tests."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, body in sorted(prompts.BATCH_MEETING_NOTES.items()):
        (folder / name).write_text(body, encoding="utf-8")


def _write_tone_wav(path: Path, duration_s: float = 2.0, sample_rate: int = 16000) -> None:
    """Write a deterministic 16 kHz mono 16-bit PCM WAV tone fallback."""
    total_frames = int(duration_s * sample_rate)
    samples = bytearray()
    for i in range(total_frames):
        t = i / sample_rate
        freq = 440.0 if t < duration_s / 2.0 else 523.25
        env = min(1.0, t * 20.0, (duration_s - t) * 20.0)
        val = int(12000.0 * env * math.sin(2.0 * math.pi * freq * t))
        samples.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(samples))


def _write_audio_wav(path: Path, *, use_tts: bool) -> None:
    """Generate a German speech WAV via espeak-ng/espeak when requested, else a tone WAV."""
    if use_tts:
        for binary in ("espeak-ng", "espeak"):
            exe = shutil.which(binary)
            if exe:
                proc = subprocess.run(
                    [exe, "-v", "de", "-w", str(path), prompts.AUDIO_MEMO_SCRIPT],
                    capture_output=True,
                    check=False,
                )
                if proc.returncode == 0 and path.is_file() and path.stat().st_size > 44:
                    return
    _write_tone_wav(path)


def _copy_or_generate_handbook(dest: Path) -> None:
    """Copy the committed Helios-9 handbook PDF, or regenerate it if missing."""
    if HANDBOOK_COMMITTED.is_file():
        shutil.copyfile(HANDBOOK_COMMITTED, dest)
    else:
        dest.write_bytes(gen_handbook.generate_handbook_bytes())


def generate_fixtures(out_dir: Path, *, use_tts: bool = False) -> dict[str, Path]:
    """Generate all 9 synthetic UX fixtures into ``out_dir`` and return name -> path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / name for name in EXPECTED_FIXTURES}

    _copy_or_generate_handbook(paths["helios-9-handbuch.pdf"])
    _write_simple_pdf(paths["cv-max-example.pdf"], prompts.CV_PDF_LINES)
    _write_simple_pdf(paths["kunden-geheimvertrag.pdf"], prompts.CONTRACT_PDF_LINES)
    _write_invoice_scan_png(paths["rechnung-scan.png"])
    _write_budget_csv(paths["projekt-budget.csv"])
    _write_archive_zip(paths["unterlagen-paket.zip"])
    _write_batch_folder(paths["batch-folder"])
    _write_audio_wav(paths["kunden-memo.wav"], use_tts=use_tts)
    _write_ui_screenshot_png(paths["tona-ui-screenshot.png"])
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate all 9 synthetic UX fixtures into a target directory.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for synthetic fixtures.")
    parser.add_argument("--tts", action="store_true", help="Use espeak-ng/espeak for kunden-memo.wav when available.")
    args = parser.parse_args(argv)
    paths = generate_fixtures(args.out_dir, use_tts=args.tts)
    print(f"Generated {len(paths)} fixtures in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
