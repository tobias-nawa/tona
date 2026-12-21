# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Scorer of the page-reading comparison of 2026-12-20 (research/measurements/2026-12-20-ocr-model-comparison.md).

The normalization and metrics are those of the comparison run, moved here unchanged so that a model installed in Tona
is scored exactly like the five models of that run: Unicode NFC, markup stripped, whitespace collapsed, then the
Levenshtein distance over the ground-truth length (CER); lenient CER; word-bag F1; table and invoice-field scores.
Only the edit distance is local: rapidfuzz (used by the run) when it is installed, the same distance in plain Python
otherwise, so CI needs no extra package.
"""

import html
import re
import unicodedata
from collections import Counter
from html.parser import HTMLParser

try:
    from rapidfuzz.distance import Levenshtein as _Lev
except ImportError:  # the plain version gives the same integers, only slower (pages have a few thousand characters)
    _Lev = None


def edit_distance(a, b):
    if _Lev is not None:
        return _Lev.distance(a, b)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def collapse(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def strip_markup(md):
    s = html.unescape(md)
    s = re.sub(r"<!--.*?-->", " ", s, flags=re.S)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", s)
    s = re.sub(r"</?(table|thead|tbody|tr|td|th|div|p|br|span|b|i|u|sub|sup|center|img)[^>]*>", " ", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    lines = []
    for ln in s.split("\n"):
        if re.fullmatch(r"\s*\|?[\s:\-|]+\|?\s*", ln) and "-" in ln:
            continue  # table separator rows
        ln = re.sub(r"^\s{0,3}#{1,6}\s+", "", ln)
        ln = re.sub(r"^\s*>\s?", "", ln)
        ln = re.sub(r"^\s*([-*+]|\d+\.)\s+(?=\S)", "", ln) if re.match(r"^\s*[-*+]\s", ln) else ln
        ln = ln.replace("|", " ")
        ln = re.sub(r"\*\*|__|`", "", ln)
        lines.append(ln)
    return collapse(" ".join(lines))


def lenient(s):
    """Second normalization: simple LaTeX math to plain Unicode (superscripts, degree sign, mathrm), fullwidth brackets,
    no space before % and currency, dash variants equal."""
    sup = {"2": "\u00b2", "3": "\u00b3"}

    def math(m):
        t = m.group(1)
        t = re.sub(r"\^\{?\\circ\}?", "\u00b0", t)
        t = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", t)
        t = re.sub(r"\^\{?(\d)\}?", lambda k: sup.get(k.group(1), k.group(0)), t)
        t = t.replace("~", "").replace("\\,", "")
        return t.replace(" ", "")

    s = re.sub(r"\\\((.*?)\\\)", math, s)
    s = re.sub(r"\$\s*([^$]*?)\s*\$", math, s)
    s = s.replace("\uff08", "(").replace("\uff09", ")")
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\)(?=\w)", ") ", s)
    s = re.sub(r"\s+(?=[\u20ac%$\u00a3\u00b0])", "", s)
    s = re.sub(r"[\u2013\u2014\u2212]", "-", s)
    return collapse(s)


def cer(gt, out):
    return edit_distance(gt, out) / max(1, len(gt))


def bag_f1(a, b):
    ca, cb = Counter(a), Counter(b)
    inter = sum((ca & cb).values())
    if not ca or not cb:
        return 0.0
    p, r = inter / sum(cb.values()), inter / sum(ca.values())
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


# ---- tables
class TP(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = []
        self.cur = None
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table":
            self.cur = []
        elif tag == "tr" and self.cur is not None:
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.cell = {
                "t": "",
                "cs": int(re.sub(r"\D", "", a.get("colspan", "1")) or 1),
                "rs": int(re.sub(r"\D", "", a.get("rowspan", "1")) or 1),
            }

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None and self.row is not None:
            self.row.append(self.cell)
            self.cell = None
        elif tag == "tr" and self.row is not None and self.cur is not None:
            self.cur.append(self.row)
            self.row = None
        elif tag == "table" and self.cur is not None:
            self.tables.append(self.cur)
            self.cur = None

    def handle_data(self, d):
        if self.cell is not None:
            self.cell["t"] += d


def expand(rows):
    grid, pend = [], {}
    for r in rows:
        line, c = [], 0
        for cell in r:
            while c in pend and pend[c][1] > 0:
                line.append(pend[c][0])
                pend[c][1] -= 1
                c += 1
            for _ in range(cell["cs"]):
                line.append(collapse(html.unescape(cell["t"])))
                if cell["rs"] > 1:
                    pend[c] = [collapse(html.unescape(cell["t"])), cell["rs"] - 1]
                c += 1
        while c in pend and pend[c][1] > 0:
            line.append(pend[c][0])
            pend[c][1] -= 1
            c += 1
        grid.append(line)
    return grid


def extract_tables(md):
    tabs = []
    p = TP()
    p.feed(md)
    for t in p.tables:
        tabs.append(expand(t))
    # pipe tables outside HTML
    block = []
    for ln in [*md.split("\n"), ""]:
        if ln.strip().startswith("|"):
            block.append(ln)
        else:
            if len(block) >= 2:
                rows = []
                for b in block:
                    cells = [collapse(c) for c in b.strip().strip("|").split("|")]
                    if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                        continue
                    rows.append(cells)
                tabs.append(rows)
            block = []
    return tabs


def _matched_cells(body, table):
    """Cells of the ground-truth body rows found at the same column of the best unused output row."""
    used, match = set(), 0
    for r in body:  # each ground-truth row takes the unused output row with most equal cells at the same column
        best, bi = 0, None
        for k, o in enumerate(table):
            if k in used:
                continue
            m = sum(1 for j, c in enumerate(r) if j < len(o) and o[j] == c)
            if m > best:
                best, bi = m, k
        if bi is not None:
            used.add(bi)
            match += best
    return match


def _header_found(header_rows, table):
    text = collapse(" ".join(c for r in table for c in r))
    hdr = {collapse(c) for r in header_rows for c in r}
    return sum(1 for h in hdr if h in text) / len(hdr)


def table_scores(gt, md):
    grid, hr = gt["grid"], gt["header_rows"]
    body = [[collapse(c) for c in r] for r in grid[hr:]]
    allgt = [collapse(c) for r in grid for c in r]
    tabs = extract_tables(md)
    if not tabs:
        return {"body_rec": 0.0, "bag_f1": 0.0, "header_found": 0.0, "found": 0}
    t = max(tabs, key=lambda x: sum(len(r) for r in x))
    body_rec = _matched_cells(body, t) / sum(len(r) for r in body)
    bag = bag_f1(allgt, [c for r in t for c in r])
    return {"body_rec": body_rec, "bag_f1": bag, "header_found": _header_found(grid[:hr], t), "found": 1}


def field_scores(fields, outtext):
    flat = re.sub(r"\s+", "", outtext)

    def lenient(v):
        return re.sub(r"[\s\u20ac$\u00a3]|EUR", "", v)

    flat_l = lenient(outtext)
    ex = [re.sub(r"\s+", "", v["value"]) in flat for v in fields]
    le = [lenient(v["value"]) in flat_l for v in fields]
    return {
        "field_exact": sum(ex) / len(ex),
        "field_lenient": sum(le) / len(le),
        "fields_missed": [v["key"] + "=" + v["value"] for v, e in zip(fields, ex, strict=True) if not e],
    }


def score_answer(gt, md):
    """Scores of one page: gt is the page record of pages.json, md the markdown field of the answer."""
    g, o = collapse(gt["text"]), strip_markup(md)
    r = {
        "id": gt["id"],
        "cat": gt["cat"],
        "lang": gt["lang"],
        "cer": cer(g, o),
        "cer_len": cer(lenient(g), lenient(o)),
        "word_f1": bag_f1(g.split(), o.split()),
        "out_chars": len(o),
        "gt_chars": len(g),
        "edits": edit_distance(g, o),
    }
    if "table" in gt:
        r.update(table_scores(gt["table"], md))
    if "fields" in gt:
        r.update(field_scores(gt["fields"], o))
    return r
