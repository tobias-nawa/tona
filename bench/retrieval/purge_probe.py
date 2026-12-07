#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Does a deleted document leave bytes behind in a SQLite FTS5 index? (#66: purge at once)

    python3 bench/retrieval/purge_probe.py --dir work/retrieval/purge --rev origin/main

For each combination of tokenizer (trigram, unicode61), `secure_delete` (off, on, fast) and clean-up after the delete
(none, optimize, optimize plus checkpoint, optimize plus checkpoint plus VACUUM) it builds a contentless FTS5 index
(`content=''`, `contentless_delete=1`) over the text files of one commit, adds one document with a unique token,
deletes it and searches the database file, the WAL, the shm file and the journal for the token and its trigrams. Prints
one row per combination: the byte matches of the whole token, and the trigrams of the token that occur more often than
in a control run with another token (`excess`; 0 is the purge goal: no trace of the document is left). It reads
git only and writes into --dir.
"""

import argparse
import itertools
import sqlite3
import sys
from pathlib import Path

import rcorpus

PROBE_WORD = "zqxjvkwpl"
# no English or code word shares even the first trigram of PROBE_WORD; the control run deletes CONTROL, same shape
CONTROL = "hkgtbfyed"


def build(path: Path, tokenizer: str, secure: str, texts: list[str]) -> sqlite3.Connection:
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(str(path) + suffix).unlink(missing_ok=True)
    con = sqlite3.connect(path, isolation_level=None)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute(f"PRAGMA secure_delete={secure}")
    con.execute(f"CREATE VIRTUAL TABLE fts USING fts5(body, content='', contentless_delete=1, tokenize='{tokenizer}')")
    con.execute("BEGIN")
    con.executemany("INSERT INTO fts(rowid, body) VALUES (?, ?)", list(enumerate(texts, start=1)))
    con.execute("COMMIT")
    return con


def count(path: Path, needle: bytes) -> dict[str, int]:
    out = {}
    for suffix, label in (("", "db"), ("-wal", "wal"), ("-shm", "shm"), ("-journal", "journal")):
        file = Path(str(path) + suffix)
        out[label] = file.read_bytes().count(needle) if file.exists() else 0
    return out


def cleanup(con: sqlite3.Connection, steps: str) -> None:
    if "optimize" in steps:
        con.execute("INSERT INTO fts(fts) VALUES ('optimize')")
    if "checkpoint" in steps:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    if "vacuum" in steps:
        con.execute("VACUUM")
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def run(path: Path, tokenizer: str, secure: str, steps: str, texts: list[str], token: str) -> tuple[Path, int]:
    """Add a document holding `token`, delete it, clean up; returns (database path, MATCH hits for the token after)."""
    con = build(path, tokenizer, secure, texts)
    con.execute("INSERT INTO fts(rowid, body) VALUES (?, ?)", (10**6, f"unique record {token} end"))
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    con.execute("DELETE FROM fts WHERE rowid = ?", (10**6,))
    cleanup(con, steps)
    hit = con.execute("SELECT count(*) FROM fts WHERE fts MATCH ?", (f'"{token}"',)).fetchone()[0]
    con.close()
    return path, hit


def grams(path: Path, token: str) -> int:
    """Byte matches of the token's trigrams over db, wal and shm."""
    return sum(sum(count(path, token[i : i + 3].encode()).values()) for i in range(len(token) - 2))


def probe(path: Path, tokenizer: str, secure: str, steps: str, texts: list[str]) -> dict:
    """Excess trigram bytes of PROBE_WORD over a control run with the same steps and another token (chance level)."""
    _, hit = run(path, tokenizer, secure, steps, texts, PROBE_WORD)
    token_bytes = count(path, PROBE_WORD.encode())
    mine = grams(path, PROBE_WORD)
    run(path, tokenizer, secure, steps, texts, CONTROL)
    return {"token": token_bytes, "excess": mine - grams(path, PROBE_WORD), "match_after_delete": hit}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--rev", default="origin/main")
    ap.add_argument("--files", type=int, default=1500)
    args = ap.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    texts = [t for _, t in sorted(rcorpus.load_corpus(rcorpus.resolve(args.rev)).items()) if t.strip()][: args.files]
    print(f"sqlite {sqlite3.sqlite_version}, {len(texts)} documents, token {PROBE_WORD!r}")
    print(
        f"{'tokenizer':10s} {'secure':6s} {'after delete':28s} {'token db/wal/shm':>17s} {'excess':>6s} {'match':>5s}"
    )
    for tok, sec, steps in itertools.product(
        ("trigram", "unicode61"),
        ("off", "on", "fast"),
        ("none", "optimize", "optimize+checkpoint", "optimize+checkpoint+vacuum"),
    ):
        r = probe(args.dir / "p.db", tok, sec, steps, texts)
        t = r["token"]
        where = f"{t['db']}/{t['wal']}/{t['shm']}"
        print(f"{tok:10s} {sec:6s} {steps:28s} {where:>11} {r['excess']:>6} {r['match_after_delete']:>5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
