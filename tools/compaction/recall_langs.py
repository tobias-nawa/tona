# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Language classes of the recall bench: does the word search find an archived section in German, French, Spanish,
Italian, mixed German-English text, and does it break on Polish, Turkish, Russian, Japanese and Chinese?

Sessions come from the synthetic generator of the other bench files. Each holds 12 planted statements: two per
language of German, French, Spanish and Italian (facts 0 to 11 of fact set 1), two English statements of the same
facts, and two mixed sentences. Requests per statement: same words, other word form, other words (all in the language
of the statement), plus a question in each other language about an English statement (cross) and an English question
about a statement in another language (toen). The smoke sessions hold three statements of one language each.
All sentences are test data only; they never train anything. Data: bench/quality/recall-langs.json.

Usage: recall_langs.py --probe PROBE --out DIR --label L --probe-args "..." [--sessions N]
"""

import argparse
import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_bench as rb
import recall_facts as rf
import recall_scale as rs
import synth_session as ss

DATA = json.loads((Path(__file__).resolve().parents[2] / "bench" / "quality" / "recall-langs.json").read_text())
LANGS = ("de", "fr", "es", "it")
FIELDS = ("subj", "thing", "alt_subj", "alt_thing", "form_subj", "form_thing")


def lang_fact(lang, i):
    f = dict(zip(FIELDS, DATA["facts"][lang][i], strict=True))
    f["value"] = rf.fact(i)["value"]
    return f


def plant(g, text, placement):
    """The message index that holds `text`, planted as a user message or as a decision of the assistant."""
    module, noun = g.r.choice(ss.MODULES), g.r.choice(ss.NOUNS)
    if placement == "user":
        g.user(text)
        at = len(g.out) - 1
        rb.work_after(g, module, noun)
    else:
        g.user(f"Please {g.r.choice(ss.TASKS).format(n=noun, n2=g.r.choice(ss.NOUNS), m=module)}.")
        rb.work_after(g, module, noun)
        g.say(text)
        at = len(g.out) - 1
    g.say("Done, tests ran with the result above.")
    return at


def ask(lang, f, kind, style):
    tpl = DATA["templates"][lang][style]
    if kind == "same":
        return tpl.format(subj=f["subj"], thing=f["thing"], value="")
    if kind == "form":
        return tpl.format(subj=f["form_subj"], thing=f["form_thing"], value="")
    return tpl.format(subj=f["alt_subj"], thing=f["alt_thing"], value="")


def plant_foreign(g, lang, i, place):
    f = lang_fact(lang, i)
    at = plant(g, DATA["templates"][lang][place].format(**f), place)
    out = [
        (f"{cls}/{lang}", ask(lang, f, cls, style), at)
        for cls in ("same", "form", "other")
        for style in ("ask", "task")
    ]
    e = rf.fact(i)
    out += [(f"toen/{lang}", rf.EN[style].format(thing=e["thing"], subj=e["subj"]), at) for style in ("ask", "task")]
    return out


def plant_english(g, i, place):
    user, say, _ = rf.statement(rf.fact(i), place, "en")
    at = plant(g, user or say, place)
    return [
        (f"cross/{lang}", ask(lang, lang_fact(lang, i), "same", style), at)
        for lang in LANGS
        for style in ("ask", "task")
    ]


def plant_mixed(g, i, place):
    row = DATA["mixed"][i]
    at = plant(g, row[0], place)
    return [(f"{cls}/mixed", q, at) for cls, q in zip(("same", "form", "other"), row[1:], strict=True)]


def plan_session(r):
    """The twelve planted items: two per language, two English, two mixed, in random order."""
    ids = r.sample(range(12), 12)
    items = [("foreign", lang, ids[k]) for k, lang in enumerate(LANGS * 2)]
    items += [("english", None, ids[8 + k]) for k in range(2)]
    items += [("mixed", None, k) for k in r.sample(range(len(DATA["mixed"])), 2)]
    r.shuffle(items)
    return ids, items


def build(seed, turns=44):
    r = random.Random(f"langs-{seed}")
    g = ss.Gen(seed, 2000)
    g.user(ss.GOAL)
    g.say("Understood. I will work in small steps and keep the tests green.")
    ids, items = plan_session(r)
    plan = dict(zip(sorted(r.sample(range(2, turns - 4), len(items))), items, strict=True))
    queries = []
    for n in range(turns):
        if n not in plan:
            g.turn(n, [], set())
            continue
        kind, lang, i = plan[n]
        place = ("user", "decision")[n % 2]
        if kind == "foreign":
            queries += plant_foreign(g, lang, i, place)
        elif kind == "english":
            queries += plant_english(g, i, place)
        else:
            queries += plant_mixed(g, i, place)
    for k, lang in enumerate(LANGS):
        f = lang_fact(lang, ids[k])
        queries.append((f"none/general/{lang}", DATA["templates"][lang]["generic"].format(thing=f["thing"]), None))
        queries.append((f"none/new/{lang}", DATA["new_topic"][lang][k % 2], None))
    return g.out, [{"id": f"{c}-{k}", "kind": c, "text": t, "gold": a} for k, (c, t, a) in enumerate(queries)]


def build_smoke(lang, seed):
    g = ss.Gen(seed, 2000)
    g.user(ss.GOAL)
    g.say("Understood. I will work in small steps and keep the tests green.")
    queries = []
    for n, (statement, same, form) in enumerate(DATA["smoke"][lang]):
        for _ in range(3):
            g.turn(n, [], set())
        at = plant(g, statement, "user")
        queries += [(f"same/{lang}", same, at), (f"form/{lang}", form, at)]
    for _ in range(6):
        g.turn(9, [], set())
    return g.out, [{"id": f"{c}-{k}", "kind": c, "text": t, "gold": a} for k, (c, t, a) in enumerate(queries)]


def split_half(n):
    """The tuning half of the n mixed-language sessions (fixed seed); all other sessions and the smoke sessions are
    the held-out half, whose first run is the one that counts."""
    return {f"l{i}" for i in random.Random("langs-split").sample(range(n), n // 2)}


def sessions(n):
    """{key: (messages, queries)}: n mixed-language sessions l0.., and one smoke session per language."""
    out = {f"l{seed}": build(seed) for seed in range(n)}
    for lang in DATA["smoke"]:
        out[f"smoke-{lang}"] = build_smoke(lang, 100 + len(lang))
    return out


def run(probe, cases, session, out, extra):
    msgs, qs, words, scale = session
    case = {"messages": msgs, "queries": [{"id": q["id"], "text": q["text"]} for q in qs]}
    if words:
        case["extra_terms"] = words
    if scale:
        case["word_scale"] = scale
        case["word_scale_unseen"] = os.environ.get("SCALE_UNSEEN") == "1"
    cases.write_text(json.dumps(case))
    subprocess.run([str(probe), str(cases), str(out), *extra], check=True)
    res = {q["id"]: q for q in json.loads(out.read_text())["queries"]}
    rows = []
    for q in qs:
        taken = res[q["id"]]["taken"]
        row = {"kind": q["kind"], "tokens": res[q["id"]]["tokens"], "fired": bool(taken)}
        if q["gold"] is not None:
            row["hit3"] = any(rb.covers(s, q["gold"]) for s in taken)
        rows.append(row)
    return rows


def table(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    lines = ["| Class | n | hit at 3 [95% interval] / false alarms | tokens |", "|---|---|---|---|"]
    for kind in sorted(by):
        rs = by[kind]
        k = sum(r["fired"] for r in rs) if kind.startswith("none") else sum(r["hit3"] for r in rs)
        lo, hi = rb.wilson(k, len(rs))
        tok = sum(r["tokens"] for r in rs) / len(rs)
        lines.append(f"| {kind} | {len(rs)} | {100 * k / len(rs):.0f}% [{100 * lo:.0f}, {100 * hi:.0f}] | {tok:.0f} |")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--label", default="run")
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--probe-args", default="")
    ap.add_argument("--half", choices=("all", "tune", "held"), default="all", help="session half, see split_half")
    ap.add_argument("--scale-gguf", type=Path)
    ap.add_argument("--scale-alpha", type=float, default=0.0)
    ap.add_argument("--scale-by", choices=("id", "merges"), default="id")
    ap.add_argument(
        "--words", type=Path, help="JSON {session key: {section index: [search words]}}, recall_words_gen.py"
    )
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    extra = a.probe_args.split()
    rows = []
    words = json.loads(a.words.read_text()) if a.words else {}
    tok = Path(os.environ.get("TONA_BUILD_DIR", "work/build/cpu")) / "tona-tokenize"
    tune = split_half(a.sessions)
    for key, (msgs, qs) in sessions(a.sessions).items():
        if (a.half == "tune") != (key in tune) and a.half != "all":
            continue
        scale = (
            rs.scales([q["text"] for q in qs], a.scale_gguf, tok, a.scale_alpha, by=a.scale_by) if a.scale_gguf else {}
        )
        session = (msgs, qs, words.get(key), scale)
        rows += run(a.probe, a.out / f"{key}.json", session, a.out / f"{key}.{a.label}.json", extra)
    (a.out / f"rows.{a.label}.json").write_text(json.dumps(rows))
    print("\n".join(table(rows)))


if __name__ == "__main__":
    main()
