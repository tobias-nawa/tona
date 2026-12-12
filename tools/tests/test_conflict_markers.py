# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/gates/conflict_markers.py."""

import conflict_markers
from conftest import commit_all, write

START = "<" * 7 + " HEAD"
SEP = "=" * 7
END = ">" * 7 + " main"


def test_clean_file_passes():
    src = "# Title\n\nPlain prose without any conflict markers.\n"
    assert conflict_markers.check_text("docs/guide.md", src) == []


def test_markdown_setext_heading_does_not_false_positive():
    src = f"Section Heading\n{SEP}\n\nParagraph text.\n\nAnother Heading\n{SEP}\n"
    assert conflict_markers.check_text("README.md", src) == []


def test_flags_full_conflict_block():
    src = f"before\n{START}\nours\n{SEP}\ntheirs\n{END}\nafter\n"
    problems = conflict_markers.check_text("BENCHMARKS.md", src)
    assert problems == [
        "BENCHMARKS.md:2: merge conflict marker",
        "BENCHMARKS.md:4: merge conflict marker",
        "BENCHMARKS.md:6: merge conflict marker",
    ]


def test_setext_heading_after_closed_conflict_block_is_not_flagged():
    src = f"{START}\nours\n{SEP}\ntheirs\n{END}\n\nHeading\n{SEP}\n"
    problems = conflict_markers.check_text("notes.md", src)
    assert problems == [
        "notes.md:1: merge conflict marker",
        "notes.md:3: merge conflict marker",
        "notes.md:5: merge conflict marker",
    ]


def test_flags_stray_end_marker():
    src = f"line 1\n{END}\n"
    problems = conflict_markers.check_text("app/main.go", src)
    assert problems == ["app/main.go:2: merge conflict marker"]


def test_cli_skips_binary_and_detects_conflicts(repo):
    write(repo, "README.md", f"Heading\n{SEP}\n\nClean content.\n")
    (repo / "image.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00" + START.encode("ascii"))
    commit_all(repo)
    assert conflict_markers.main([]) == 0

    write(repo, "docs/broken.md", f"top\n{START}\na\n{SEP}\nb\n{END}\n")
    commit_all(repo)
    assert conflict_markers.main([]) == 1
    assert conflict_markers.main([str(repo / "README.md")]) == 0
    assert conflict_markers.main([str(repo / "docs/broken.md")]) == 1
