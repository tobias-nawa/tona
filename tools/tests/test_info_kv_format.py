# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Every backend that reports the size of its KV cache (backend::Info::kv_bytes) also names the format the cache stores
(Info::kv_format), so that the load line never claims a format the code does not use. The value is set where the cache
is sized; this test only finds a backend that leaves it out."""

import re
from pathlib import Path

BACKENDS = Path(__file__).resolve().parents[2] / "engine" / "backends"
SOURCES = {".cpp", ".cu", ".hip", ".mm"}


def sources():
    return [p for p in BACKENDS.rglob("*") if p.suffix in SOURCES and "tests" not in p.parts]


def test_every_info_with_kv_bytes_names_its_format():
    missing = []
    for p in sources():
        text = p.read_text()
        if re.search(r"\b(info_|i)\.kv_bytes\s*=", text) and not re.search(r"\b(info_|i)\.kv_format\s*=", text):
            missing.append(str(p.relative_to(BACKENDS)))
    assert not missing, f"Info::kv_format not set in: {missing}"


def test_every_mega_model_sets_its_format_next_to_the_row():
    missing = []
    for p in (BACKENDS / "hip" / "models").glob("*/buffers.cpp"):
        text = p.read_text()
        if "g_.kv_row_" in text and "g_.kv_format_" not in text:
            missing.append(str(p.relative_to(BACKENDS)))
    assert not missing, f"kv_format_ not set next to kv_row_ in: {missing}"


def test_mega_reports_the_format_it_was_given():
    assert "kv_format_" in (BACKENDS / "hip" / "runtime" / "mega_init.cpp").read_text()


def test_the_load_line_prints_the_format_and_not_a_literal():
    server = (BACKENDS.parent / "apps" / "tona_server.cpp").read_text()
    assert "KV int8" not in server and "info.kv_format" in server
