#!/usr/bin/env python3 -I
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Offline recall bench for Lookback (#1637): how often does the word search of recall_hits bring back the archived
section that a new request needs, and when does it miss? No model, CPU, seconds.

Sessions come from synth_session.Gen (background work: reading, editing, tests) with ten facts planted in user
messages, tool output and decisions (recall_facts.py). The last three sections stay the verbatim tail, all earlier
ones are archived. Per fact one request per kind:

  same      the words of the fact
  inflect   the same words in the plural
  other     other words for the same thing (synonyms)
  xlang_de  German request about an English fact;  xlang_en  English request about a German fact;  same_de  German
            request about a German fact
  role      reference by role ("the limit we set earlier for the invoice export")
  none      needs nothing old; counts recalls that fire anyway: task (same area as earlier work, so an earlier
            section may be useful but nothing is required), general (a general question that shares the words of a
            setting) and new (a topic that never came up)
Each kind comes as ask (a short focused question) and task (an instruction with filler words).

Hit at 1 / 3: the section with the fact is the first / among the first three that update_recall takes (same loop,
same budget, 10 % of a 92,928-token context). Tokens: what the recalled block adds (estimator of 4 characters).

    recall_bench.py --probe work/build/probe/tona-recall-probe --out work/tmp/recall --sessions 12
"""

import argparse
import json
import math
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall_facts as rf
import synth_session as ss

PLACEMENTS = ("user", "tool", "decision")
BASE = ("same", "inflect", "other", "xlang_de", "xlang_en", "same_de", "role")
KINDS = (*(f"{k}/{s}" for k in BASE for s in ("ask", "task")), "none/task", "none/general", "none/new")


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def work_after(g, module, noun):
    """The usual steps of a turn after its first message."""
    g.step(
        f"I will start by looking for {noun} in the code.",
        "Grep",
        {"pattern": noun, "path": "ledger"},
        "\n".join(f"ledger/{m}.py:{g.r.randint(1, 200)}: {g.name()}" for m in ss.MODULES[:4]),
    )
    g.read(module, f"Reading {module} to see how it handles {noun}.")
    g.edit(module, f"Changing {module} for the task.")
    g.run_tests(module)


def planted_turn(g, f, placement, lang):
    """One turn that carries the fact; returns the index of the message that holds it."""
    user, say, tool = rf.statement(f, placement, lang)
    module, noun = g.r.choice(ss.MODULES), g.r.choice(ss.NOUNS)
    if placement == "tool":
        g.user(user)
        g.step("Reading the file.", "Bash", {"command": f"cat {rf.tool_path(f)}"}, tool)
        at = len(g.out) - 1
        g.say("The file looks fine, nothing to change right now.")
        return at
    if placement == "user":
        g.user(user)
        at = len(g.out) - 1
        work_after(g, module, noun)
    else:
        g.user(f"Please {g.r.choice(ss.TASKS).format(n=noun, n2=g.r.choice(ss.NOUNS), m=module)}.")
        work_after(g, module, noun)
        g.say(say)
        at = len(g.out) - 1
    g.say("Done, tests ran with the result above.")
    return at


def build_session(seed, turns=40, n_facts=10, n_de=3):
    """(messages, facts): facts = [{fact, placement, lang, at}] with `at` the message index that carries the fact."""
    g = ss.Gen(seed, 2000)
    r = random.Random(f"recall-{seed}")
    g.user(ss.GOAL)
    g.say("Understood. I will work in small steps and keep the tests green.")
    chosen = r.sample(range(len(rf.FACTS)), n_facts)
    slots = sorted(r.sample(range(2, turns - 4), n_facts))  # the last four turns stay out of the archive
    langs = ["de"] * n_de + ["en"] * (n_facts - n_de)
    r.shuffle(langs)
    plan = {}
    for k, (i, slot) in enumerate(zip(chosen, slots, strict=True)):
        place = PLACEMENTS[k % 3] if langs[k] == "en" else ("user", "decision")[k % 2]
        plan[slot] = {"fact": i, "placement": place, "lang": langs[k]}
    facts = []
    for n in range(turns):
        if n in plan:
            p = plan[n]
            p["at"] = planted_turn(g, rf.fact(p["fact"]), p["placement"], p["lang"])
            facts.append(p)
        else:
            g.turn(n, [], set())
    return g.out, facts


def build_queries(seed, facts):
    r = random.Random(f"recall-q-{seed}")
    qs = []
    for p in facts:
        f = rf.fact(p["fact"])
        kinds = ["same", "inflect", "other", "xlang_de", "role"] if p["lang"] == "en" else ["same_de", "xlang_en"]
        for kind in kinds:
            for style in ("ask", "task"):
                qs.append(
                    {
                        "id": f"{kind}/{style}-{p['fact']}",
                        "kind": f"{kind}/{style}",
                        "text": rf.question(f, kind, style),
                        "gold": p["at"],
                    }
                )
    for k in range(5):
        module, noun = r.choice(ss.MODULES), r.choice(ss.NOUNS)
        task = r.choice(ss.TASKS).format(n=noun, n2=r.choice(ss.NOUNS), m=module)
        qs.append({"id": f"none-task-{k}", "kind": "none/task", "text": f"Please {task}.", "gold": None})
    for k, p in enumerate(r.sample(facts, 5)):
        text = rf.generic_question(rf.fact(p["fact"]))
        qs.append({"id": f"none-general-{k}", "kind": "none/general", "text": text, "gold": None})
    for k, text in enumerate(rf.NEW_TOPIC):
        qs.append({"id": f"none-new-{k}", "kind": "none/new", "text": text, "gold": None})
    return qs


def run_probe(probe, cases, out, extra):
    cases.write_text(cases.read_text())
    subprocess.run([probe, str(cases), str(out), *extra], check=True)
    return json.loads(out.read_text())


def covers(sec, gold):
    return sec["first"] <= gold < sec["last"]


def score_session(queries, result, relaxed):
    """One row per query: hits, tokens and, for a miss, why."""
    rows = []
    by_id = {q["id"]: q for q in result["queries"]}
    rel = {q["id"]: q for q in relaxed["queries"]}
    for q in queries:
        res, gold = by_id[q["id"]], q["gold"]
        taken = res["taken"]
        row = {"kind": q["kind"], "id": q["id"], "tokens": res["tokens"], "n_taken": len(taken)}
        if gold is None:
            row["false_alarm"] = bool(taken)
        else:
            row["hit1"] = bool(taken) and covers(taken[0], gold)
            row["hit3"] = any(covers(s, gold) for s in taken)
            row["wrong_only"] = bool(taken) and not row["hit3"]
            if not row["hit3"]:
                row["miss"] = why_missed(res, rel[q["id"]], gold)
        rows.append(row)
    return rows


def why_missed(res, relaxed, gold):
    inrel = [s for s in relaxed["ranked"] if covers(s, gold)]
    if not inrel:
        return "no shared word"
    if not any(covers(s, gold) for s in res["ranked"]):
        return "below threshold"  # cover under 0.50 or fewer than 2 matched words
    return "outranked or over budget"


def summarize(rows, sessions):
    out = []
    for kind in KINDS:
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        n = len(rs)
        tok = sum(r["tokens"] for r in rs) / n
        if kind.startswith("none"):
            k = sum(r["false_alarm"] for r in rs)
            lo, hi = wilson(k, n)
            out.append(
                f"{kind:<14} {n:>4}   false alarms {k:>3}/{n} {100 * k / n:5.1f}% [{100 * lo:4.1f},{100 * hi:5.1f}]"
                f"   tokens added per request {tok:6.0f}"
            )
            continue
        k1, k3 = sum(r["hit1"] for r in rs), sum(r["hit3"] for r in rs)
        w = sum(r["wrong_only"] for r in rs)
        l1, h1 = wilson(k1, n)
        l3, h3 = wilson(k3, n)
        by_s = defaultdict(list)
        for r in rs:
            by_s[r["session"]].append(r["hit3"])
        rates = [sum(v) / len(v) for v in by_s.values()]
        m = sum(rates) / len(rates)
        sd = math.sqrt(sum((x - m) ** 2 for x in rates) / max(len(rates) - 1, 1))
        out.append(
            f"{kind:<14} {n:>4}   hit@1 {k1:>3} {100 * k1 / n:5.1f}% [{100 * l1:4.1f},{100 * h1:5.1f}]   "
            f"hit@3 {k3:>3} {100 * k3 / n:5.1f}% [{100 * l3:4.1f},{100 * h3:5.1f}]   sd over {len(rates)} sessions "
            f"{100 * sd:4.1f}   wrong section only {w:>3}   tokens added {tok:6.0f}"
        )
    return out


def miss_table(rows):
    out = []
    for kind in KINDS[:-3]:
        miss = [r["miss"] for r in rows if r["kind"] == kind and "miss" in r]
        if miss:
            c = {m: miss.count(m) for m in sorted(set(miss))}
            out.append(f"{kind:<14} " + ", ".join(f"{m}: {n}" for m, n in c.items()))
    return out


def by_placement(rows, meta):
    out = []
    for place in PLACEMENTS:
        rs = [
            r
            for r in rows
            if r["kind"].split("/")[0] in ("same", "inflect", "other", "xlang_de", "role")
            and not r["kind"].startswith("none")
            and meta[(r["session"], r["id"])] == place
        ]
        if rs:
            k = sum(r["hit3"] for r in rs)
            lo, hi = wilson(k, len(rs))
            out.append(
                f"{place:<9} {len(rs):>4}   hit@3 {k:>3} {100 * k / len(rs):5.1f}% [{100 * lo:4.1f},{100 * hi:5.1f}]"
            )
    return out


def compare(out, labels):
    """hit@3 (false alarms for none) per kind, one column per run label."""
    rows = {lab: json.loads((out / f"rows.{lab}.json").read_text()) for lab in labels}
    print(f"{'kind':<14}" + "".join(f"{lab:>16}" for lab in labels))
    for kind in KINDS:
        cells = []
        for lab in labels:
            rs = [r for r in rows[lab] if r["kind"] == kind]
            if kind.startswith("none"):
                k = sum(r["false_alarm"] for r in rs)
                cells.append(f"{100 * k / len(rs):5.1f}% fa {sum(r['tokens'] for r in rs) / len(rs):5.0f}t")
            else:
                k = sum(r["hit3"] for r in rs)
                cells.append(f"{100 * k / len(rs):5.1f}% {sum(r['tokens'] for r in rs) / len(rs):9.0f}t")
        print(f"{kind:<14}" + "".join(f"{c:>16}" for c in cells))


def with_query_words(a, seed, qs, case, res, extra):
    """The second try of the product: a question that found nothing is asked again with the words the model wrote for
    it added to the text; the result of the second try replaces the empty one."""
    words = json.loads(a.query_words.read_text()).get(str(seed), {})
    empty = {q["id"] for q in res["queries"] if not q["taken"]}
    retry = [
        {"id": q["id"], "text": q["text"] + " " + " ".join(words.get(q["id"], []))} for q in qs if q["id"] in empty
    ]
    if not retry:
        return res
    second = a.out / f"s{seed}.{a.label}.retry.json"
    cases = a.out / f"s{seed}.retry.json"
    cases.write_text(json.dumps({**case, "queries": retry}))
    again = {q["id"]: q for q in run_probe(a.probe, cases, second, extra)["queries"]}
    res["queries"] = [again.get(q["id"], q) if q["id"] in empty else q for q in res["queries"]]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--turns", type=int, default=40)
    ap.add_argument("--probe-args", default="", help="extra arguments of the probe, one string")
    ap.add_argument("--words", type=Path, help="JSON {seed: {section index: [search words]}} from recall_words_gen.py")
    ap.add_argument("--query-words", type=Path, help="JSON {seed: {query id: [words]}} from recall_query_words.py")
    ap.add_argument("--label", default="baseline")
    ap.add_argument(
        "--facts",
        choices=("1", "2", "3", "4", "5"),
        default="1",
        help="fact set; 2 and 3 were written after the options were fixed",
    )
    ap.add_argument("--compare", nargs="+", help="labels of earlier runs: print their hit@3 side by side and stop")
    a = ap.parse_args(argv)
    if a.compare:
        return compare(a.out, a.compare)
    rf.select(a.facts)
    a.out.mkdir(parents=True, exist_ok=True)
    extra = a.probe_args.split()
    rows, meta = [], {}
    for seed in range(a.sessions):
        msgs, facts = build_session(seed, a.turns)
        qs = build_queries(seed, facts)
        place_of = {p["at"]: p["placement"] for p in facts}
        cases = a.out / f"s{seed}.json"
        case = {"messages": msgs, "queries": [{"id": q["id"], "text": q["text"]} for q in qs]}
        if a.words:
            case["extra_terms"] = json.loads(a.words.read_text()).get(str(seed), {})
        cases.write_text(json.dumps(case))
        res = run_probe(a.probe, cases, a.out / f"s{seed}.{a.label}.json", extra)
        if a.query_words:
            res = with_query_words(a, seed, qs, case, res, extra)
        rel = run_probe(a.probe, cases, a.out / f"s{seed}.relaxed.json", ["--cover", "0", "--min-terms", "1"])
        for r in score_session(qs, res, rel):
            r["session"] = seed
            rows.append(r)
            q = next(x for x in qs if x["id"] == r["id"])
            meta[(seed, r["id"])] = place_of.get(q["gold"])
    (a.out / f"rows.{a.label}.json").write_text(json.dumps(rows))
    print(f"{a.label}: {a.sessions} sessions of {a.turns} turns, 10 facts each\n")
    print("\n".join(summarize(rows, a.sessions)))
    print("\nwhy a request missed (gold not among the sections taken):")
    print("\n".join(miss_table(rows)))
    print("\nhit@3 by where the fact stands (same, other, xlang_de, role pooled):")
    print("\n".join(by_placement(rows, meta)))


if __name__ == "__main__":
    main()
