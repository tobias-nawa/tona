# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""CLI and orchestration tests for tools/papers/scan.py (no network)."""

from __future__ import annotations

import json
from datetime import date

import papers_book as book
import papers_common as pc
import papers_github as gh
import papers_screen as scr
import pytest
import scan


def test_check_window_and_select_topics():
    with pytest.raises(SystemExit, match="after"):
        scan.check_window(date(2026, 11, 5), date(2026, 11, 1))
    data = {"topic": [{"id": "a"}, {"id": "b"}]}
    assert [t["id"] for t in scan.select_topics(data, None)] == ["a", "b"]
    assert [t["id"] for t in scan.select_topics(data, ["b"])] == ["b"]
    with pytest.raises(SystemExit, match="unknown topic"):
        scan.select_topics(data, ["missing"])


def test_cmd_arxiv_settled_and_unsettled(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pc, "OUT_ROOT", tmp_path)
    book_path = tmp_path / "cov.md"
    monkeypatch.setattr(
        book,
        "append_row",
        lambda row: book.append_row.__wrapped__(row) if hasattr(book.append_row, "__wrapped__") else None,
    )
    rows_written = []
    monkeypatch.setattr(book, "append_row", rows_written.append)
    monkeypatch.setattr(
        pc,
        "load_topics",
        lambda: {
            "version": 3,
            "topic": [
                {"id": "a", "query": "q", "github_terms": ["x"]},
                {"id": "b", "query": "q2", "github_terms": ["y"]},
            ],
        },
    )
    monkeypatch.setattr(pc, "read_known", lambda: ({"2611.00001"}, set()))
    monkeypatch.setattr(pc, "yesterday", lambda: date(2026, 11, 15))
    monkeypatch.setattr(
        scan,
        "scan_arxiv",
        lambda topics, win, step: (
            {
                "2611.00001": {"id": "2611.00001", "date": "2026-11-01"},
                "2611.00002": {"id": "2611.00002", "date": "2026-11-02"},
            },
            2,
            True,
        ),
    )

    # Settled window, all topics -> writes book row, exit 0
    monkeypatch.setattr(scan, "arxiv_settled", lambda _last: True)
    rc = scan.main(["arxiv", "--from", "2026-11-01", "--to", "2026-11-05"])
    assert rc == 0 and len(rows_written) == 1 and rows_written[0]["scope"] == "all" and rows_written[0]["new"] == 1
    assert "arxiv: 2 hits, 1 not in papers.md" in capsys.readouterr().out

    # Unsettled window, single topic, --no-book -> complete=False, exit 1
    monkeypatch.setattr(scan, "arxiv_settled", lambda _last: False)
    rc2 = scan.main(["arxiv", "--from", "2026-11-10", "--to", "2026-11-14", "--topic", "a", "--no-book"])
    assert rc2 == 1 and len(rows_written) == 1
    assert "younger than" in capsys.readouterr().err
    assert not book_path.exists()


def test_cmd_github_both_and_filtered(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pc, "OUT_ROOT", tmp_path)
    monkeypatch.setattr(pc, "yesterday", lambda: date(2026, 11, 15))
    monkeypatch.setattr(pc, "load_topics", lambda: {"version": 2, "topic": [{"id": "t", "github_terms": ["MTP"]}]})
    monkeypatch.setattr(pc, "read_known", lambda: (set(), {"a/b#1"}))
    rows_written = []
    monkeypatch.setattr(book, "append_row", rows_written.append)
    monkeypatch.setattr(
        scan,
        "scan_github",
        lambda topics, repos, win, kinds: (
            {
                "a/b#1": {"key": "a/b#1", "kind": "pr", "created": "2026-11-01"},
                "a/b#2": {"key": "a/b#2", "kind": "issue", "created": "2026-11-02"},
            },
            4,
            True,
        ),
    )

    rc = scan.main(["github", "--from", "2026-11-01", "--to", "2026-11-03", "--repo", "a/b"])
    assert rc == 0 and len(rows_written) == 2
    assert {r["source"] for r in rows_written} == {"github-issue", "github-pr"}
    assert all(r["scope"] == "a/b" for r in rows_written)
    assert "github-pr:" in capsys.readouterr().out


def test_scan_github_issues_kind(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "OUT_ROOT", tmp_path)
    monkeypatch.setattr(
        gh,
        "search_issues",
        lambda repo, term, lo, hi, net: gh.SearchResult(
            [{"key": f"{repo}#9", "kind": "issue", "title": "MTP draft", "body": "", "terms": [term]}], 1, True
        ),
    )
    found, reqs, comp = scan.scan_github(
        [{"id": "spec", "github_terms": ["MTP"]}],
        ["o/r"],
        (date(2026, 11, 1), date(2026, 11, 2)),
        {"issue"},
        net=gh.Net(lambda *_: {}, pc.Pacer(0.0), lambda _s: None),
    )
    assert comp and reqs == 1 and found["o/r#9"]["topics"] == ["spec"]


def test_cmd_coverage_screen_and_watch(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pc, "load_topics", lambda: {"version": 1, "topic": []})

    # Coverage with gaps -> exit 1
    monkeypatch.setattr(book, "read_rows", lambda: [])
    rc = scan.main(["coverage", "--since", "2026-11-01", "--to", "2026-11-02"])
    assert rc == 1 and "without complete coverage" in capsys.readouterr().out

    # Coverage complete -> exit 0
    full_rows = [
        {"source": s, "topics": "1", "scope": "all", "from": "2026-11-01", "to": "2026-11-02", "complete": "yes"}
        for s in scan.SOURCES
    ]
    monkeypatch.setattr(book, "read_rows", lambda: full_rows)
    rc2 = scan.main(["coverage", "--since", "2026-11-01", "--to", "2026-11-02"])
    assert rc2 == 0 and "complete 2026-11-01..2026-11-02" in capsys.readouterr().out

    # Screen valid and invalid --default
    cand = tmp_path / "cand.jsonl"
    cand.write_text(json.dumps({"id": "2611.00001", "date": "2026-11-01", "topics": ["a"]}) + "\n")
    dec = tmp_path / "dec.tsv"
    dec.write_text("2611.00001\tnote\trelevant\n")
    screened_path, drops_path, watch_path = tmp_path / "s.tsv", tmp_path / "d.tsv", tmp_path / "w.tsv"
    monkeypatch.setattr(scr, "add_screened", lambda rows: scr.add_screened.__defaults__ and 1)
    monkeypatch.setattr(scr, "add_screened", lambda rows, p=screened_path, d=drops_path: len(rows))
    monkeypatch.setattr(scr, "add_watch", lambda rows, p=watch_path: len(rows))
    assert scan.main(["screen", str(cand), "--decisions", str(dec), "--default", "drop:off-topic"]) == 0
    assert "screened: 1 new rows" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="--default is"):
        scan.main(["screen", str(cand), "--default", "bogus:reason"])

    # Watch with and without changes
    monkeypatch.setattr(scr, "refresh_watch", lambda: ["a/b#1: open -> merged"])
    assert scan.main(["watch"]) == 0 and "merged" in capsys.readouterr().out
    monkeypatch.setattr(scr, "refresh_watch", lambda: [])
    assert scan.main(["watch"]) == 0 and "no state changed" in capsys.readouterr().out
