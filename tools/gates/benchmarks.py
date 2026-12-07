# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Benchmark table generator and gate: one row file per measurement, BENCHMARKS.md generated.

Usage: benchmarks.py [--check]

Every measurement run puts one small row file under `research/measurements/<date>-<topic>.row.md` with five fields:
`date`, `question`, `setup`, `result`, `file`. This script sorts all row files newest first (date descending, filename
descending for ties) and rewrites the `## Runs` table in `BENCHMARKS.md`, keeping the header, hardware table, setups
table and footer untouched.

`--check` validates every row file and verifies that `BENCHMARKS.md` matches the generated output without modifying any
file (pre-commit hook, CI).
"""

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from common import repo_root, report

ROWS_DIR = Path("research/measurements")
ROW_SUFFIX = ".row.md"
TARGET = Path("BENCHMARKS.md")
TABLE_HEADER = "| Date | Question | Setup | Result | File |\n|---|---|---|---|---|"
REQUIRED_KEYS = ("date", "question", "setup", "result", "file")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")
MD_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
EXTERNAL = ("http://", "https://", "mailto:", "tel:")


@dataclass(frozen=True)
class Row:
    path: str
    date: str
    question: str
    setup: str
    result: str
    file_cell: str


def _parse_fields(rel: str, text: str) -> tuple[dict[str, str], list[str]]:
    fields: dict[str, str] = {}
    problems: list[str] = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if ":" not in line:
            problems.append(f"{rel}:{n}: expected 'key: value'")
            continue
        key, value = line.split(":", 1)
        key, value = key.strip(), value.strip()
        if key not in REQUIRED_KEYS:
            problems.append(f"{rel}:{n}: unknown key '{key}'")
            continue
        if key in fields:
            problems.append(f"{rel}:{n}: duplicate key '{key}'")
            continue
        fields[key] = value
    return fields, problems


def _render_file_cell(root: Path, rel: str, raw: str) -> tuple[str, list[str]]:
    if MD_LINK.search(raw):

        def rewrite(match: re.Match[str]) -> str:
            label, target = match.group(1), match.group(2)
            if target.startswith((*EXTERNAL, "research/", "../", "/")):
                return match.group(0)
            return f"[{label}]({ROWS_DIR.as_posix()}/{target})"

        return MD_LINK.sub(rewrite, raw), []

    if raw.startswith("research/"):
        if not (root / raw).exists():
            return raw, [f"{rel}: file target does not exist: {raw}"]
        return f"[{Path(raw).name}]({raw})", []

    candidate = ROWS_DIR / raw
    if raw.endswith(".md") and (root / candidate).exists():
        return f"[{Path(raw).name}]({candidate.as_posix()})", []

    return raw, []


def parse_row(root: Path, rel: str) -> tuple[Row | None, list[str]]:
    text = (root / rel).read_text(encoding="utf-8")
    fields, problems = _parse_fields(rel, text)
    for key in REQUIRED_KEYS:
        if not fields.get(key):
            problems.append(f"{rel}: missing or empty '{key}'")
    if fields.get("date") and not DATE_RE.fullmatch(fields["date"]):
        problems.append(f"{rel}: invalid date '{fields['date']}' (expected YYYY-MM-DD)")
    for key in REQUIRED_KEYS:
        val = fields.get(key, "")
        if UNESCAPED_PIPE.search(val):
            problems.append(f"{rel}: unescaped '|' in '{key}' (write '\\|')")
    if problems:
        return None, problems
    file_cell, file_problems = _render_file_cell(root, rel, fields["file"])
    if file_problems:
        return None, file_problems
    return Row(rel, fields["date"], fields["question"], fields["setup"], fields["result"], file_cell), []


def load_rows(root: Path) -> tuple[list[Row], list[str]]:
    rows_dir = root / ROWS_DIR
    if not rows_dir.is_dir():
        return [], [f"{ROWS_DIR.as_posix()}/: directory missing"]
    files = sorted(p.relative_to(root).as_posix() for p in rows_dir.glob(f"*{ROW_SUFFIX}"))
    rows: list[Row] = []
    problems: list[str] = []
    for rel in files:
        row, errs = parse_row(root, rel)
        problems.extend(errs)
        if row is not None:
            rows.append(row)
    rows.sort(key=lambda r: (r.date, r.path), reverse=True)
    return rows, problems


def render_benchmarks(existing: str, rows: list[Row]) -> str:
    idx = existing.find(TABLE_HEADER)
    if idx < 0:
        raise ValueError(f"{TARGET.as_posix()}: table header not found")
    head_end = idx + len(TABLE_HEADER)
    prefix = existing[:head_end]
    tail_lines = existing[head_end:].splitlines()
    footer_start = len(tail_lines)
    for i, line in enumerate(tail_lines):
        stripped = line.strip()
        if stripped and not stripped.startswith("|"):
            footer_start = i
            break
    table_lines = [f"| {r.date} | {r.question} | {r.setup} | {r.result} | {r.file_cell} |" for r in rows]
    footer = "\n".join(tail_lines[footer_start:])
    body = "\n".join(table_lines)
    if footer:
        return f"{prefix}\n{body}\n\n{footer}\n"
    return f"{prefix}\n{body}\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    check = "--check" in args
    root = repo_root()
    rows, problems = load_rows(root)
    target = root / TARGET
    if not target.is_file():
        problems.append(f"{TARGET.as_posix()}: missing")
        return report("benchmarks", problems, len(rows), "Run: python3 tools/gates/benchmarks.py")
    existing = target.read_text(encoding="utf-8")
    try:
        generated = render_benchmarks(existing, rows)
    except ValueError as exc:
        problems.append(str(exc))
        return report("benchmarks", problems, len(rows), "Restore the '## Runs' table header in BENCHMARKS.md.")
    if check:
        if existing != generated:
            problems.append(f"{TARGET.as_posix()}: out of date with {ROWS_DIR.as_posix()}/*{ROW_SUFFIX}")
        return report("benchmarks", problems, len(rows), "Run: python3 tools/gates/benchmarks.py")
    if problems:
        return report("benchmarks", problems, len(rows), "Fix the row files above and run again.")
    if existing != generated:
        target.write_text(generated, encoding="utf-8")
        print(f"benchmarks: updated {TARGET.as_posix()} ({len(rows)} rows)")
    else:
        print(f"benchmarks: ok ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
