# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Arm B of the recall bench: other words for a query word taken from open dictionaries (no model involved).

`prepare` downloads WordNet 3.0, OpenThesaurus and the Open Multilingual Wordnet data (French, Spanish, Italian, and
German via OdeNet linked through the interlingual index) and writes one TSV per language pair (`word<TAB>alt1,alt2,...`,
lowercase, words of 3 or more letters). `alternatives` looks a query word up like a stemmer-first lookup (the word, then
suffix-stripped forms), one hop only. `add_alts` puts the result into the `alts` of every probe query, which the probe
reads together with the case-level `alt_weight` (default 0.6).

The downloaded data and the TSV files are never committed; they live under work/tmp/recall-dict/ (gitignored). Tables
derived from share-alike or copyleft sources are marked MEASUREMENT ONLY in LICENSES.txt.

Commands for the measurement run (the machine must be free; prepare needs network and about 80 MB of disk):
  python3 tools/compaction/recall_dict.py prepare --out work/tmp/recall-dict/tsv
  python3 tools/compaction/recall_dict.py stats --dicts work/tmp/recall-dict/tsv --cases CASES.json
  python3 tools/compaction/recall_dict.py expand --dicts work/tmp/recall-dict/tsv --cases CASES.json --out CASES.B.json
  tona-recall-probe CASES.B.json OUT.json <same probe options as the arm without alternatives>
"""

import argparse
import io
import json
import re
import sys
import tarfile
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

OMW = "https://raw.githubusercontent.com/omwn/omw-data/main/wns"
SOURCES = {
    "wordnet_tar": "https://wordnetcode.princeton.edu/3.0/WNdb-3.0.tar.gz",
    "wordnet_license": "https://wordnetcode.princeton.edu/3.0/LICENSE",
    "openthesaurus": "https://www.openthesaurus.de/export/OpenThesaurus-Textversion.zip",
    "odenet": "https://raw.githubusercontent.com/hdaSprachtechnologie/odenet/master/odenet_oneline.xml",
    "ili": "https://raw.githubusercontent.com/globalwordnet/cili/master/ili-map-pwn30.tab",
    "ili_license": "https://raw.githubusercontent.com/globalwordnet/cili/master/LICENSE",
    "fr": f"{OMW}/fra/wn-data-fra.tab",
    "es": f"{OMW}/mcr/wn-data-spa.tab",
    "it": f"{OMW}/ita/wn-data-ita.tab",
    "fr_license": f"{OMW}/fra/LICENSE",
    "es_license": f"{OMW}/mcr/LICENSE",
    "it_license": f"{OMW}/ita/LICENSE",
}
WORD = re.compile(r"[^\W\d_]+")
POS_DATA = {"noun": "n", "verb": "v", "adj": "a", "adv": "r"}
MAX_TSV_ALTS = 12
_STOP_TEXT = (
    "the and for are but not you all any can had her was one our out has have his how its may new now old see two way "
    "who did get let put say she too use that this with from they will what when where which while about into over "
    "than then them these those there their been were would could should your more some such only also just very "
    "does done each other"
)
STOP = frozenset(_STOP_TEXT.split())
# ASCII-only suffix rules (suffix, replacement), tried in this order after the word itself
RULES = (
    ("ies", "y"), ("ied", "y"), ("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"), ("es", ""), ("ungen", "ung"),
    ("en", ""), ("er", ""), ("aux", "al"), ("x", ""), ("s", ""), ("n", ""), ("e", ""), ("i", "o"), ("i", "e"),
    ("i", "a"), ("i", ""), ("e", "a"), ("e", "o"), ("o", ""), ("a", ""),
)  # fmt: skip
VOWELS = "aeiouy"


def fetch(url, dest):
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "tona-recall-bench"})
        with urllib.request.urlopen(req, timeout=120) as r:
            dest.write_bytes(r.read())
    return dest


def read_lines(path):
    with open(path, encoding="utf8") as f:
        return f.readlines()


def clean(word):
    if not word:
        return None
    w = re.sub(r"\(.*?\)", "", word).strip().lower()
    return w if re.fullmatch(r"[^\W\d_]{3,}", w) else None


def parse_wordnet(tar_path):
    """English synsets (id -> words), per-lemma sense order (lemma -> ids) and a global rank per synset."""
    syn, senses = {}, defaultdict(list)
    with tarfile.open(tar_path) as tf:
        for name, pos in POS_DATA.items():
            for line in io.TextIOWrapper(tf.extractfile(f"dict/data.{name}"), encoding="utf8"):
                if line.startswith(" "):
                    continue
                p = line.split()
                words = [clean(p[4 + 2 * i]) for i in range(int(p[3], 16))]
                syn[f"{p[0]}-{pos}"] = [w for w in words if w]
            for line in io.TextIOWrapper(tf.extractfile(f"dict/index.{name}"), encoding="utf8"):
                if line.startswith(" "):
                    continue
                p = line.split()
                w = clean(p[0])
                if w:
                    senses[w] += [f"{o}-{pos}" for o in p[-int(p[2]) :]]
    rank = {}
    for ids in senses.values():
        for i, sid in enumerate(ids):
            rank[sid] = min(rank.get(sid, i), i)
    return syn, senses, rank


TAB_CODE = {"fr": "fra", "es": "spa", "it": "ita"}  # codes inside the .tab files


def parse_tab(path, lang):
    syn = defaultdict(list)
    for line in read_lines(path):
        p = line.rstrip("\n").split("\t")
        if len(p) == 3 and p[1] == f"{TAB_CODE[lang]}:lemma" and (w := clean(p[2])):
            syn[p[0]].append(w)
    return syn


def parse_odenet(path, ili_path):
    """German synsets keyed by the WordNet 3.0 synset id, through the interlingual index."""
    ili = {}
    for line in read_lines(ili_path):
        p = line.rstrip("\n").split("\t")
        if len(p) == 2 and p[0].startswith("i"):
            ili[p[0]] = p[1]
    # The source file has a stray closing tag, so a strict XML parser stops; patterns read it as text instead.
    text = "\n".join(read_lines(path))
    to_pwn, syn = {}, defaultdict(list)
    for sid, ili_id in re.findall(r'<Synset id="([^"]+)" ili="([^"]*)"', text):
        if ili_id in ili:
            to_pwn[sid] = ili[ili_id]
    for entry in text.split("<LexicalEntry ")[1:]:
        m = re.search(r'writtenForm="([^"]*)"', entry)
        w = clean(m.group(1)) if m else None
        if w:
            for sid in re.findall(r'<Sense id="[^"]*" synset="([^"]+)"', entry):
                syn[sid].append(w)
    out = defaultdict(list)
    for sid, words in syn.items():
        if sid in to_pwn:
            out[to_pwn[sid]] += words
    return out


def sense_order(syn, rank):
    """Word -> synset ids, nearest sense (lowest English sense rank) first."""
    ids = defaultdict(list)
    for sid, words in syn.items():
        for w in words:
            ids[w].append(sid)
    return {w: sorted(v, key=lambda s: (rank.get(s, 99999), s)) for w, v in ids.items()}


def link(order, dst_syn):
    """Word -> alternatives from the synsets of `order` read in the other synset table, one hop."""
    out = {}
    for w, sids in order.items():
        alts = []
        for sid in sids:
            for a in dst_syn.get(sid, ()):
                if a != w and a not in alts:
                    alts.append(a)
        if alts:
            out[w] = alts[:MAX_TSV_ALTS]
    return out


def write_tsv(path, table):
    with open(path, "w", encoding="utf8") as f:
        for w in sorted(table):
            f.write(f"{w}\t{','.join(table[w])}\n")
    print(f"{path.name}: {len(table)} words, {path.stat().st_size / 1e6:.1f} MB")


def parse_openthesaurus(zip_path):
    table = defaultdict(list)
    with zipfile.ZipFile(zip_path) as z:
        for line in io.TextIOWrapper(z.open("openthesaurus.txt"), encoding="utf8"):
            if line.startswith("#"):
                continue
            words = [w for w in (clean(x) for x in line.split(";")) if w]
            for w in words:
                table[w] += [a for a in words if a != w and a not in table[w]]
    return {w: a[:MAX_TSV_ALTS] for w, a in table.items()}


def head(path, lines):
    with open(path, encoding="utf8", errors="replace") as f:
        return "".join(f.readlines()[:lines]).strip()


def write_licenses(out, raw):
    ccby = "https://github.com/omwn/omw-data/blob/main/wns"
    odenet_url = (
        "https://github.com/hdaSprachtechnologie/odenet (README, section License; odenet_oneline.xml attribute "
        "license=https://creativecommons.org/licenses/by-sa/4.0/); text below is the CILI license used for the link"
    )
    parts = [
        ("en-en.tsv and the English side of every pair", "Princeton WordNet 3.0 license (permissive)",
         SOURCES["wordnet_license"], head(raw / "wordnet_license.txt", 30), False),
        ("de-de.tsv", "OpenThesaurus: CC BY-SA 4.0 or LGPL 2.1 (your choice), share-alike",
         "https://www.openthesaurus.de/about/download and LICENSE.txt in the zip",
         head(raw / "ot-LICENSE.txt", 4), True),
        ("de-en.tsv, en-de.tsv", "OdeNet 1.3: CC BY-SA 4.0 (share-alike); CILI map: CC BY 4.0", odenet_url,
         head(raw / "ili_license.txt", 6), True),
        ("fr-*.tsv, *-fr.tsv", "WOLF (Wordnet Libre du Francais): CeCILL-C (copyleft)", f"{ccby}/fra/LICENSE",
         head(raw / "wn-data-fra.tab", 1), True),
        ("es-*.tsv, *-es.tsv", "Multilingual Central Repository 3.0 (Spanish): CC BY 3.0", f"{ccby}/mcr/LICENSE",
         head(raw / "es_license.txt", 20), False),
        ("it-*.tsv, *-it.tsv", "MultiWordNet (Italian): CC BY 3.0", f"{ccby}/ita/LICENSE",
         head(raw / "it_license.txt", 3), False),
    ]  # fmt: skip
    lines = ["Licenses of the dictionary tables, read at the URLs below on the day of download.", ""]
    for files, name, url, text, only in parts:
        tag = "MEASUREMENT ONLY (share-alike or copyleft, never ship or commit)" if only else "attribution only"
        lines += [f"== {files}", f"License: {name}", f"Status: {tag}", f"Read at: {url}", "Text:", text, ""]
    (out / "LICENSES.txt").write_text("\n".join(lines), encoding="utf8")


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    raw = out.parent / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    got = {k: fetch(u, raw / Path(u).name) for k, u in SOURCES.items()}
    for k in ("wordnet_license", "ili_license", "fr_license", "es_license", "it_license"):
        (raw / f"{k}.txt").write_bytes(got[k].read_bytes())
    (raw / "ot-LICENSE.txt").write_bytes(zipfile.ZipFile(got["openthesaurus"]).read("LICENSE.txt"))
    en, order_en, rank = parse_wordnet(got["wordnet_tar"])
    write_tsv(out / "en-en.tsv", link(order_en, en))
    write_tsv(out / "de-de.tsv", parse_openthesaurus(got["openthesaurus"]))
    langs = {lang: parse_tab(got[lang], lang) for lang in ("fr", "es", "it")}
    langs["de"] = parse_odenet(got["odenet"], got["ili"])
    for lang, syn in langs.items():
        order = sense_order(syn, rank)
        write_tsv(out / f"{lang}-en.tsv", link(order, en))
        write_tsv(out / f"en-{lang}.tsv", link(order_en, syn))
        if lang != "de":
            write_tsv(out / f"{lang}-{lang}.tsv", link(order, syn))
    write_licenses(out, raw)


def load_tables(dicts):
    tables = {}
    for p in sorted(Path(dicts).glob("*.tsv")):
        t = {}
        for line in read_lines(p):
            w, _, alts = line.rstrip("\n").partition("\t")
            t[w] = alts.split(",")
        tables[p.stem] = t
    return tables


def forms(word):
    """The word, then stripped forms in rule order (plural, -ing, -ed, German, French, Spanish, Italian endings)."""
    seen = [word]
    for suf, rep in RULES:
        if word.endswith(suf) and len(word) - len(suf) + len(rep) >= 3:
            f = word[: len(word) - len(suf)] + rep
            cands = [f]
            if len(f) > 3 and f[-1] == f[-2] and f[-1] not in VOWELS:
                cands.append(f[:-1])
            seen += [c for c in cands if c not in seen]
    return seen


def alternatives(word, tables, max_alts=6):
    """Alternatives for one query word: the first form with any entry wins, tables interleaved, nearest sense first."""
    word = word.lower()
    if len(word) < 3 or word in STOP:
        return []
    for form in forms(word):
        lists = [t[form] for t in tables.values() if form in t]
        out = []
        for rank in range(max(map(len, lists), default=0)):
            for lst in lists:
                a = lst[rank] if rank < len(lst) else None
                if a and a != word and a != form and a not in out:
                    out.append(a)
        if out:
            return out[:max_alts]
    return []


def add_alts(case, tables, max_alts=6):
    """Copy of the cases dict with `alts` on every query for the words of its text that have alternatives."""
    out = dict(case)
    out["queries"] = []
    for q in case["queries"]:
        alts = {}
        for w in WORD.findall(q["text"].lower()):
            if w not in alts and (a := alternatives(w, tables, max_alts)):
                alts[w] = a
        out["queries"].append({**q, "alts": alts} if alts else dict(q))
    return out


def query_kind(q):
    return q.get("kind") or q.get("id", "").split("-")[0]


def stats(case, tables):
    per = defaultdict(lambda: [0, 0, 0])  # words, words with alternatives, alternatives
    for q in case["queries"]:
        row = per[query_kind(q)]
        for w in dict.fromkeys(WORD.findall(q["text"].lower())):
            if len(w) < 3 or w in STOP:
                continue
            n = len(alternatives(w, tables))
            row[0] += 1
            row[1] += n > 0
            row[2] += n
    print(f"{'kind':<24}{'words':>7}{'with alts':>11}{'mean alts':>11}{'mean (with)':>13}")
    for kind, (w, h, a) in sorted(per.items()):
        print(f"{kind:<24}{w:>7}{h:>11}{a / max(w, 1):>11.2f}{a / max(h, 1):>13.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=Path, required=True)
    for name in ("expand", "stats"):
        p = sub.add_parser(name)
        p.add_argument("--dicts", type=Path, required=True)
        p.add_argument("--cases", type=Path, required=True)
        if name == "expand":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--max-alts", type=int, default=6)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        prepare(a.out)
        return 0
    tables, case = load_tables(a.dicts), json.loads(a.cases.read_text(encoding="utf8"))
    if a.cmd == "stats":
        stats(case, tables)
    else:
        a.out.write_text(json.dumps(add_alts(case, tables, a.max_alts), ensure_ascii=False), encoding="utf8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
