# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for the Helios-9 handbook generator, synthetic UX fixtures, and live journey CLI."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import wave
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BENCH_AGENT = str(ROOT / "bench" / "agent")
BENCH_FIXTURES = str(ROOT / "bench" / "agent" / "fixtures")
for _dir in (BENCH_AGENT, BENCH_FIXTURES):
    if _dir not in sys.path:
        sys.path.insert(0, _dir)

import app_ux_fixtures as fixtures_mod  # noqa: E402
import app_ux_live as live_mod  # noqa: E402
import app_ux_runner as runner_mod  # noqa: E402
import gen_handbook  # noqa: E402

HANDBOOK_PDF = ROOT / "bench" / "agent" / "fixtures" / "helios-9-handbuch.pdf"
REQUIRED_HANDBOOK_FACTS = (
    "ERR-492-K",
    "V-19",
    "CAL-7",
    "TCP 17483",
    "VLAN 412",
    "NW-88412",
    "640 EUR",
    "9 Werktage",
    "HEPA-H9-340",
    "FORM-H9-NOT",
    "4409",
)


def test_handbook_check_matches_committed_pdf_byte_for_byte():
    assert HANDBOOK_PDF.is_file()
    expected = gen_handbook.generate_handbook_bytes()
    actual = HANDBOOK_PDF.read_bytes()
    assert actual == expected
    assert hashlib.sha256(actual).hexdigest() == hashlib.sha256(expected).hexdigest()
    assert gen_handbook.main(["--check", "--output", str(HANDBOOK_PDF)]) == 0


def test_handbook_check_detects_mismatch_and_missing(tmp_path: Path):
    missing = tmp_path / "missing.pdf"
    assert gen_handbook.main(["--check", "--output", str(missing)]) == 1

    tampered = tmp_path / "tampered.pdf"
    tampered.write_bytes(b"%PDF-1.4\ncorrupt\n")
    assert gen_handbook.main(["--check", "--output", str(tampered)]) == 1


def test_handbook_extracts_all_invented_facts():
    pdf_bytes = HANDBOOK_PDF.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-1.4\n")
    assert b"/FlateDecode" not in pdf_bytes
    extracted = gen_handbook.extract_pdf_text(pdf_bytes)
    for fact in REQUIRED_HANDBOOK_FACTS:
        assert fact in extracted, f"Missing expected fact {fact!r} in pure-Python extraction"

    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        proc = subprocess.run([pdftotext, str(HANDBOOK_PDF), "-"], capture_output=True, text=True, check=True)
        for fact in REQUIRED_HANDBOOK_FACTS:
            assert fact in proc.stdout, f"Missing expected fact {fact!r} in pdftotext output"


def test_generate_fixtures_creates_all_nine_with_valid_headers(tmp_path: Path):
    created = fixtures_mod.generate_fixtures(tmp_path, use_tts=False)
    assert set(created.keys()) == set(fixtures_mod.EXPECTED_FIXTURES)
    assert len(created) == 9

    # PDFs
    assert created["helios-9-handbuch.pdf"].read_bytes() == HANDBOOK_PDF.read_bytes()
    for pdf_name, needles in (
        ("cv-max-example.pdf", ("Max Beispiel", "1.150 EUR", "Nordlicht")),
        ("kunden-geheimvertrag.pdf", ("POLAR-8842", "92 EUR", "25.000 EUR")),
    ):
        raw = created[pdf_name].read_bytes()
        assert raw.startswith(b"%PDF-1.4")
        text = gen_handbook.extract_pdf_text(raw)
        for needle in needles:
            assert needle in text

    # PNGs
    for png_name in ("rechnung-scan.png", "tona-ui-screenshot.png"):
        raw = created[png_name].read_bytes()
        assert raw.startswith(b"\x89PNG\r\n\x1a\n")
        width, height = struct.unpack(">II", raw[16:24])
        assert width >= 600 and height >= 400

    # CSV
    with created["projekt-budget.csv"].open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert sum(int(row["Summe_EUR"]) for row in rows) == 15150

    # ZIP
    zip_bytes = created["unterlagen-paket.zip"].read_bytes()
    assert zip_bytes.startswith(b"PK\x03\x04")
    with zipfile.ZipFile(created["unterlagen-paket.zip"]) as zf:
        assert sorted(zf.namelist()) == ["checkliste.txt", "vertrag-entwurf.txt"]

    # Batch folder
    batch_files = sorted(p.name for p in created["batch-folder"].iterdir() if p.is_file())
    assert batch_files == ["meeting-01.txt", "meeting-02.txt", "meeting-03.txt"]

    # WAV
    wav_bytes = created["kunden-memo.wav"].read_bytes()
    assert wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE"
    with wave.open(str(created["kunden-memo.wav"]), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() > 0


def test_flow_registry_and_list_cli_without_playwright(capsys: pytest.CaptureFixture[str]):
    assert sorted(live_mod.FLOW_REGISTRY.keys()) == list(range(1, 10))
    assert live_mod.parse_flows("all") == list(range(1, 10))
    assert live_mod.parse_flows("1, 4, 9, 4") == [1, 4, 9]
    with pytest.raises(ValueError):
        live_mod.parse_flows("0")
    with pytest.raises(ValueError):
        live_mod.parse_flows("10")

    rc = live_mod.main(["--list"])
    assert rc == 0
    out = capsys.readouterr().out
    for fid in range(1, 10):
        assert f"{fid}: {live_mod.FLOW_REGISTRY[fid].slug}" in out


def test_live_cli_dry_run_writes_reports_and_fixtures(tmp_path: Path):
    out_dir = tmp_path / "run-out"
    json_out = tmp_path / "custom-report.json"
    rc = live_mod.main(
        [
            "--dry-run",
            "--no-tts",
            "--flow",
            "1,2,9",
            "--out-dir",
            str(out_dir),
            "--json-report",
            str(json_out),
        ]
    )
    assert rc == 0
    assert json_out.is_file()
    assert (out_dir / "report.md").is_file()
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["dry_run"] is True
    assert payload["flows"] == [1, 2, 9]
    assert payload["fixture_count"] == 9
    assert len(payload["steps"]) == 3


def test_canvas_selectors_cover_pre_and_post_636_naming():
    for selector in (
        runner_mod.CANVAS_CONTAINERS,
        runner_mod.CANVAS_ITEMS,
        runner_mod.CANVAS_CHARTS,
        runner_mod.CANVAS_DATUM,
        runner_mod.CANVAS_READOUT,
        runner_mod.CANVAS_INSERT_NOTE,
    ):
        assert "#cv-blocks" in selector
        assert "#cv-widgets" in selector
    assert ".blk" in runner_mod.CANVAS_ITEMS
    assert ".widget" in runner_mod.CANVAS_ITEMS
