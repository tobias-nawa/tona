# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Lexical arms in plain Python: BM25 over chunks and two models of an agent that greps.

BM25 splits identifiers (`snake_case`, `camelCase`, digits) and also keeps the whole identifier, because code
queries name both parts and wholes. The grep arms are a model of agent behaviour, not of ripgrep: each query term is
looked up as a case-insensitive substring of the identifiers and words of every file, files are ranked by the number
of distinct terms they match, then by the number of matches.
"""

import math
import re
from collections import Counter, defaultdict

WORD = re.compile(r"[A-Za-z0-9_]+")
SPLIT = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
PUNCT = ".,;:!?()[]{}\"'`"
STOP_WORDS = (
    "a an and are as at be by can do does for from has have how in into is it its of on or that the this to was "
    "what when where which who why with without not no if then than so we you your our use used using"
)
STOP = frozenset(STOP_WORDS.split())


def terms(text: str) -> list[str]:
    """Lower-case parts of every identifier, plus the whole identifier when it has several parts."""
    out: list[str] = []
    for word in WORD.findall(text):
        parts = [p.lower() for p in SPLIT.findall(word)]
        out.extend(parts)
        if len(parts) > 1:
            out.append(word.lower())
    return out


def query_words(query: str) -> list[str]:
    """Words an agent would type into grep: letters, digits and underscores, three or more, no stop words."""
    seen: dict[str, None] = {}
    for word in WORD.findall(query.lower()):
        if len(word) >= 3 and word not in STOP:
            seen[word] = None
    return list(seen)


class Bm25:
    """Okapi BM25 over chunks; a file is as good as its best chunk."""

    def __init__(self, chunks: list[str], owners: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.owners, self.k1, self.b = owners, k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths: list[int] = []
        for i, chunk in enumerate(chunks):
            counts = Counter(terms(chunk))
            self.lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((i, tf))
        self.avg = sum(self.lengths) / max(1, len(self.lengths))
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def chunk_scores(self, query: str, top: int = 100) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(terms(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top]

    def rank_files(self, query: str, top: int = 100) -> list[str]:
        seen: dict[str, None] = {}
        for i, _ in self.chunk_scores(query, top):
            seen.setdefault(self.owners[i], None)
        return list(seen)


class Grep:
    """Agent grep model: substring lookup of query words in the words of each file."""

    def __init__(self, texts: dict[str, str]) -> None:
        self.paths = sorted(texts)
        self.by_word: dict[str, dict[int, int]] = defaultdict(dict)
        for i, path in enumerate(self.paths):
            for word, count in Counter(w.lower() for w in WORD.findall(texts[path])).items():
                self.by_word[word][i] = count
        self.vocab = list(self.by_word)
        self.cache: dict[str, dict[int, int]] = {}

    def files_with(self, word: str) -> dict[int, int]:
        """file index -> number of matches of `word` as a substring of a word (what `grep -i word` finds)."""
        if word not in self.cache:
            found: dict[int, int] = defaultdict(int)
            for token in self.vocab:
                if word in token:
                    for i, count in self.by_word[token].items():
                        found[i] += count
            self.cache[word] = dict(found)
        return self.cache[word]

    def rank_files(self, query: str, rare: int | None = None, top: int = 100) -> list[str]:
        words = query_words(query)
        hits = {w: self.files_with(w) for w in words}
        if rare is not None:  # an agent that picks its most distinctive words first
            words = sorted(words, key=lambda w: (len(hits[w]) or 10**9, w))[:rare]
        score: dict[int, tuple[int, int]] = defaultdict(lambda: (0, 0))
        for word in words:
            for i, count in hits[word].items():
                distinct, total = score[i]
                score[i] = (distinct + 1, total + count)
        order = sorted(score, key=lambda i: (-score[i][0], -score[i][1], self.paths[i]))
        return [self.paths[i] for i in order[:top]]


class Fts5:
    """SQLite FTS5 over chunks, contentless, as a local store runs it (stdlib `sqlite3`, a file, 64 MiB page cache).

    Every query word is one quoted phrase, so identifiers such as `RE-2026-0042` or `k_attn_wmma` stay whole and no
    query syntax can reach FTS5. `mode` is "or" (any word, bm25 decides: what a question needs) or "and" (every word:
    what a search box does while typing). Words are split at white space, only edge punctuation is removed, so an
    identifier such as `RE-2026-0042` stays one phrase. Words under three characters cannot match a trigram index and
    are dropped.
    """

    def __init__(self, path: str, chunks: list[str], owners: list[str], tokenizer: str) -> None:
        import sqlite3
        from pathlib import Path

        for suffix in ("", "-wal", "-shm"):
            Path(path + suffix).unlink(missing_ok=True)
        self.owners = owners
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA cache_size=-65536")
        self.db.execute(
            f"CREATE VIRTUAL TABLE t USING fts5(body, content='', contentless_delete=1, tokenize='{tokenizer}')"
        )
        self.db.execute("BEGIN")
        self.db.executemany("INSERT INTO t(rowid, body) VALUES (?, ?)", enumerate(chunks))
        self.db.execute("COMMIT")
        self.db.execute("INSERT INTO t(t) VALUES ('optimize')")
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.size = Path(path).stat().st_size

    def chunk_ids(self, query: str, mode: str, top: int = 100) -> list[int]:
        words = [w.strip(PUNCT).lower() for w in query.split()]
        words = [w for w in dict.fromkeys(words) if len(w) >= 3 and w not in STOP]
        if not words:
            return []
        phrases = ['"' + w.replace('"', '""') + '"' for w in words]
        match = (" OR " if mode == "or" else " ").join(phrases)
        rows = self.db.execute("SELECT rowid FROM t WHERE t MATCH ? ORDER BY rank LIMIT ?", (match, top)).fetchall()
        return [r[0] for r in rows]

    def rank_files(self, query: str, mode: str = "or", top: int = 100) -> list[str]:
        seen: dict[str, None] = {}
        for i in self.chunk_ids(query, mode, top):
            seen.setdefault(self.owners[i], None)
        return list(seen)
