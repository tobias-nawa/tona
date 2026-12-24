#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""What the prompt carries of the ledger (#1637): a synthetic project with 200 decisions in six languages, questions
about single decisions, and the score of a model's answers. Wordings are in bench/quality/ledger-langs.json.

    ledger_bench.py gen --ctx 32768 --out cases.json          history, ledger diffs and a neutral question
    ledger_bench.py pick --cases cases.json --probe old.json --out final.json [--seed 1]
                                                               30 event questions (half inside what the old build
                                                               shows) and 10 later questions, 6 about changed decisions
    ledger_bench.py score --probe out.json --items final.json --server 127.0.0.1:8662 --out scored.json

tona-ledger-probe turns cases into prompts (--mode event for the event group, --mode later for the later group).
"""

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANGS = json.loads((HERE.parent.parent / "bench" / "quality" / "ledger-langs.json").read_text(encoding="utf-8"))
CODES = [k for k in LANGS if k != "note"]
ITEMS = 200
PER_SECTION = 5
CHANGED = 6
HISTORY_WINDOWS = 3  # the history is this many windows long, so most decisions are far outside the tail
CHARS_PER_TOKEN = 3.0  # as the probe counts


def key_of(i):
    return f"mod{i * 37 + 11}x"


def value_of(i, version):
    return f"v{i * 101 + 7}{'b' if version else 'a'}"


def make_items(seed):
    rng = random.Random(seed)
    order = list(range(ITEMS))
    rng.shuffle(order)
    items = []
    for i in range(ITEMS):
        lang = CODES[i % len(CODES)]
        thing = (i // len(CODES)) % len(LANGS[lang]["things"])
        items.append(
            {
                "i": i,
                "lang": lang,
                "thing": thing,
                "key": key_of(i),
                "old": value_of(i, 0),
                "new": value_of(i, 1),
                "changed": False,
            }
        )
    for i in order[:CHANGED]:
        items[i]["changed"] = True
    return items


def wording(item, form, version=0):
    spec = LANGS[item["lang"]]
    text = spec[form].format(
        thing=spec["things"][item["thing"]], key=item["key"], value=item["new" if version else "old"]
    )
    # A decision comes with its reason, as a real one does (about 35 tokens per decision, 200 of them: 7,000 tokens)
    return f"{text} {spec['why'][item['i'] % len(spec['why'])]}" if form != "question" else text


def diff_of(chunk, version):
    add = [
        {
            "kind": "decision",
            "text": wording(it, "change" if version else "decision", version),
            "subject": f"t{it['thing']} {it['key']}",
            "anchors": [it["key"], it["new" if version else "old"]],
        }
        for it in chunk
    ]
    return json.dumps({"add": add})


def gen(args):
    items = make_items(args.seed)
    sections = ITEMS // PER_SECTION
    filler_chars = int(HISTORY_WINDOWS * args.ctx * CHARS_PER_TOKEN / (sections + 1))
    line = "line {n} of neutral tool output text for the module work\n"
    messages, diffs = [], {}
    for s in range(sections):
        chunk = items[s * PER_SECTION : (s + 1) * PER_SECTION]
        said = " ".join(wording(it, "decision") for it in chunk)
        messages.append({"role": "user", "content": f"[S{s}] {said} Continue with the module work."})
        body = "".join(line.format(n=n) for n in range(max(1, filler_chars // len(line))))
        messages.append({"role": "assistant", "content": "Working on it.\n" + body})
        diffs[f"S{s}"] = diff_of(chunk, 0)
    changed = [it for it in items if it["changed"]]
    said = " ".join(wording(it, "change", 1) for it in changed)
    messages.append({"role": "user", "content": f"[S{sections}] {said} Please apply this."})
    messages.append({"role": "assistant", "content": "Applied. " + "ok " * 400})
    diffs[f"S{sections}"] = diff_of(changed, 1)
    cases = {
        "messages": messages,
        "diffs": diffs,
        "neutral": "Please continue with the module work.",
        "questions": [{"id": "neutral", "text": "Please continue with the module work."}],
        "items": items,
    }
    Path(args.out).write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")


def shown_in(probe_path):
    """Values that the prompt of the neutral question shows."""
    prompt = json.loads(Path(probe_path).read_text(encoding="utf-8"))[0]["messages"]
    return "\n".join(m["content"] for m in prompt)


def pick(args):
    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    items = cases["items"]
    text = shown_in(args.probe)
    final = lambda it: it["new"] if it["changed"] else it["old"]  # noqa: E731
    inside = [it for it in items if final(it) in text]
    beyond = [it for it in items if final(it) not in text]
    rng = random.Random(args.seed)
    rng.shuffle(inside)
    rng.shuffle(beyond)
    per_half = CHANGED // 2

    def chosen(pool, n):
        changed = [it for it in pool if it["changed"]][:per_half]
        rest = [it for it in pool if not it["changed"]][: n - len(changed)]
        return changed + rest

    event = chosen(inside, 15) + chosen(beyond, 15)
    taken = {it["i"] for it in event}
    later = [it for it in beyond if it["i"] not in taken][:10]
    for group, pool in (("event", event), ("later", later)):
        cases[group] = [
            {"id": f"{group}-{n}", "item": it["i"], "inside": it in inside, "text": wording(it, "question")}
            for n, it in enumerate(pool)
        ]
    cases["questions"] = cases["event"]
    Path(args.out).write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    later_path = Path(args.out).with_suffix(".later.json")
    later_path.write_text(json.dumps({**cases, "questions": cases["later"]}, ensure_ascii=False), encoding="utf-8")


def ask(server, messages):
    import urllib.request

    body = {
        "model": "tona",
        "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
        "max_tokens": 96,
        "temperature": 0,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://{server}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"].get("content") or ""


def score(args):
    cases = json.loads(Path(args.items).read_text(encoding="utf-8"))
    by_item = {it["i"]: it for it in cases["items"]}
    asked = {q["id"]: q for q in cases["event"] + cases["later"]}
    rows = []
    for entry in json.loads(Path(args.probe).read_text(encoding="utf-8")):
        q = asked[entry["id"]]
        it = by_item[q["item"]]
        answer = ask(args.server, entry["messages"])
        right = (it["new"] if it["changed"] else it["old"]) in answer
        stale = it["changed"] and it["old"] in answer
        rows.append(
            {
                "id": entry["id"],
                "inside": q["inside"],
                "changed": it["changed"],
                "right": right,
                "stale": stale,
                "notes": entry.get("notes", 0),
                "tokens": entry["tokens"],
                "answer": answer[:120],
            }
        )
    Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    for label, sel in (("inside", lambda r: r["inside"]), ("beyond", lambda r: not r["inside"])):
        part = [r for r in rows if sel(r)]
        print(
            f"{label}: {sum(r['right'] for r in part)} of {len(part)} right, {sum(r['stale'] for r in part)} old values"
        )


def visible(args):
    """Without a model: how many of the asked facts are in each prompt, and in how many the old value is shown."""
    base = Path(args.dir)
    for window in (8192, 32768, 131072):
        cases = json.loads((base / f"final-{window}.json").read_text(encoding="utf-8"))
        items = {it["i"]: it for it in cases["items"]}
        asked = {q["id"]: q for q in cases["event"] + cases["later"]}
        for mode in ("event", "later"):
            for arm in ("old", "arm2", "notes"):
                rows = json.loads((base / f"{args.prefix}-{arm}-{mode}-{window}.json").read_text(encoding="utf-8"))
                tally = {True: [0, 0], False: [0, 0]}
                for entry in rows:
                    q = asked[entry["id"]]
                    it = items[q["item"]]
                    text = "\n".join(m["content"] for m in entry["messages"])
                    want = it["new"] if it["changed"] else it["old"]
                    tally[q["inside"]][0] += want in text
                    tally[q["inside"]][1] += 1
                tokens = sorted(e["tokens"] for e in rows)
                print(
                    f"{window} {mode} {arm}: inside {tally[True][0]}/{tally[True][1]} "
                    f"beyond {tally[False][0]}/{tally[False][1]} tokens median {tokens[len(tokens) // 2]}"
                )


def grade(args):
    """Scores the answers of a run (jsonl with set, id, answer) by fixed strings."""
    base = Path(args.dir)
    cases = {w: json.loads((base / f"final-{w}.json").read_text(encoding="utf-8")) for w in (8192, 32768, 131072)}
    table = {}
    for line in Path(args.results).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        pre, arm, mode, window = row["set"].split("-")
        case = cases[int(window)]
        q = {x["id"]: x for x in case["event"] + case["later"]}[row["id"]]
        it = {i["i"]: i for i in case["items"]}[q["item"]]
        cut = row.get("finish") != "stop" or not row["answer"].strip()
        right = not cut and (it["new"] if it["changed"] else it["old"]) in row["answer"]
        stale = not cut and it["changed"] and it["old"] in row["answer"]
        key = (window, pre, mode, arm, "inside" if q["inside"] else "beyond")
        cell = table.setdefault(key, [0, 0, 0, 0])
        cell[0] += right
        cell[1] += 1
        cell[2] += stale
        cell[3] += cut
    for key in sorted(table):
        right, total, stale, cut = table[key]
        lost = total - right - cut
        print(
            f"{key[0]} {key[1]} {key[2]} {key[3]} {key[4]}: {right}/{total} right, {stale} old value shown, "
            f"{lost - stale if lost >= stale else 0} not found, {cut} cut"
        )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--ctx", type=int, required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=1)
    k = sub.add_parser("pick")
    k.add_argument("--cases", required=True)
    k.add_argument("--probe", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--seed", type=int, default=1)
    s = sub.add_parser("score")
    s.add_argument("--probe", required=True)
    s.add_argument("--items", required=True)
    s.add_argument("--server", required=True)
    s.add_argument("--out", required=True)
    v = sub.add_parser("visible")
    v.add_argument("--dir", required=True)
    v.add_argument("--prefix", default="p", help="p: recall on, q: recall off")
    g2 = sub.add_parser("grade")
    g2.add_argument("--dir", required=True)
    g2.add_argument("--results", required=True)
    args = ap.parse_args()
    {"gen": gen, "pick": pick, "score": score, "visible": visible, "grade": grade}[args.cmd](args)


if __name__ == "__main__":
    main()
