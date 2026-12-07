# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import benchmarks
from conftest import write

HEADER = "# Benchmarks\n\n## Runs\n\n| Date | Question | Setup | Result | File |\n|---|---|---|---|---|\n"
FOOTER = "\nOlder runs: see research/measurements/.\n"


def write_benchmarks(repo, rows_text="", with_footer=True):
    write(repo, "BENCHMARKS.md", HEADER + rows_text + (FOOTER if with_footer else ""))


def write_row(repo, name, **overrides):
    row = {
        "date": "2026-12-02",
        "question": "Q?",
        "setup": "S",
        "result": "R",
        "file": "research/measurements/a.md",
    } | overrides
    text = "".join(f"{k}: {v}\n" for k, v in row.items())
    write(repo, f"research/measurements/{name}.row.md", text)


def run(*args):
    return benchmarks.main(list(args))


def test_generates_sorted_table_and_preserves_header_and_footer(repo):
    write(repo, "research/measurements/a.md", "log a\n")
    write(repo, "research/measurements/b.md", "log b\n")
    write(repo, "research/measurements/c.md", "log c\n")
    write_benchmarks(repo)
    write_row(repo, "2026-11-01-old", date="2026-11-01", question="Old", file="research/measurements/a.md")
    write_row(repo, "2026-12-02-b", date="2026-12-02", question="New B", file="research/measurements/b.md")
    write_row(repo, "2026-12-02-a", date="2026-12-02", question="New A", file="c.md")

    assert run("--check") == 1
    assert run() == 0
    assert run("--check") == 0

    text = (repo / "BENCHMARKS.md").read_text()
    assert text.startswith(HEADER)
    assert text.endswith(FOOTER)
    table_lines = [ln for ln in text.splitlines() if ln.startswith("| 2026-")]
    assert table_lines == [
        "| 2026-12-02 | New B | S | R | [b.md](research/measurements/b.md) |",
        "| 2026-12-02 | New A | S | R | [c.md](research/measurements/c.md) |",
        "| 2026-11-01 | Old | S | R | [a.md](research/measurements/a.md) |",
    ]


def test_check_does_not_modify_stale_benchmarks(repo, capsys):
    write(repo, "research/measurements/a.md", "log\n")
    write_benchmarks(repo, "| 2026-01-01 | stale | s | r | x |\n")
    write_row(repo, "2026-12-02-a", file="research/measurements/a.md")
    before = (repo / "BENCHMARKS.md").read_text()
    assert run("--check") == 1
    assert (repo / "BENCHMARKS.md").read_text() == before
    assert "out of date" in capsys.readouterr().err


def test_multi_link_and_bare_file_cells(repo):
    write(repo, "research/measurements/a.md", "a\n")
    write(repo, "research/measurements/b.md", "b\n")
    write_benchmarks(repo)
    write_row(repo, "2026-12-02-multi", file="[a](a.md), [b](b.md#sec), [ext](https://example.org)")
    write_row(repo, "2026-12-01-bare", date="2026-12-01", file="2026-10-27-ram-limit")
    assert run() == 0
    text = (repo / "BENCHMARKS.md").read_text()
    assert "[a](research/measurements/a.md), [b](research/measurements/b.md#sec), [ext](https://example.org)" in text
    assert "| 2026-10-27-ram-limit |" in text


def test_rejects_missing_target_file(repo, capsys):
    write_benchmarks(repo)
    write_row(repo, "2026-12-02-missing", file="research/measurements/does-not-exist.md")
    assert run("--check") == 1
    assert "does not exist" in capsys.readouterr().err


def test_rejects_bad_date_unescaped_pipe_and_missing_key(repo, capsys):
    write(repo, "research/measurements/a.md", "a\n")
    write_benchmarks(repo)
    write_row(repo, "2026-12-02-bad", date="2026/12/02", result="a | b", file="research/measurements/a.md")
    write(repo, "research/measurements/2026-12-02-incomplete.row.md", "date: 2026-12-02\nunknown: 1\n")
    assert run("--check") == 1
    err = capsys.readouterr().err
    assert "invalid date" in err
    assert "unescaped '|'" in err
    assert "unknown key 'unknown'" in err
    assert "missing or empty 'question'" in err


def test_allows_escaped_pipe(repo):
    write(repo, "research/measurements/a.md", "a\n")
    write_benchmarks(repo)
    write_row(repo, "2026-12-02-ok", result=r"mean \|d nll\| < 0.01", file="research/measurements/a.md")
    assert run() == 0
    assert run("--check") == 0
