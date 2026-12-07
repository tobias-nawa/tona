#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Compare the needle verdicts with the labels of a blind judge (review_build.py makes the files).

    review_score.py REVIEW_DIR TAG [--cases 10] [--out FILE]

Prints Cohen's kappa per class between the needle verdict and the judge, the rates per arm and budget under both, and
writes the cases where they disagree (with the passages) to FILE under work/: it holds session text.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

CATS = ("present", "missing", "wrong")


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[c] * cb[c] for c in CATS) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def load(review_dir, tag):
    rows = []
    for key_file in sorted(Path(review_dir).glob(f"{tag}-*.key.json")):
        lab_file = key_file.with_name(key_file.name.replace(".key.", ".labels."))
        if not lab_file.is_file():
            continue
        labels = json.loads(lab_file.read_text(encoding="utf-8"))
        budget = key_file.name.split("-")[1].split(".")[0]
        for case in json.loads(key_file.read_text(encoding="utf-8")):
            got = labels.get(case["id"], {})
            for letter, arm in case["letters"].items():
                if letter in got:
                    needle = {"stale": "wrong"}.get(case["needle"][arm], case["needle"][arm])
                    rows.append((case, budget, arm, needle, got[letter]["label"], got[letter].get("why", ""), letter))
    return rows


def share(sel, index, cat):
    return sum(1 for r in sel if r[index] == cat) / len(sel)


def report(rows):
    print("kappa needle vs judge (three categories) per class:")
    for cls in ("keep", "superseded"):
        pairs = [(r[3], r[4]) for r in rows if r[0]["class"] == cls]
        k = kappa(pairs)
        agree = sum(a == b for a, b in pairs) / max(1, len(pairs))
        print(f"  {cls}: n={len(pairs)} agreement {agree:.2f} kappa {k if k is None else round(k, 2)}")
    print("rates per budget and arm (needle | judge):")
    for budget, arm, cls in sorted({(r[1], r[2], r[0]["class"]) for r in rows}):
        sel = [r for r in rows if (r[1], r[2], r[0]["class"]) == (budget, arm, cls)]
        print(
            f"  {budget:>6s} {arm:8s} {cls:10s} n={len(sel):3d} "
            f"present {share(sel, 3, 'present'):.2f}|{share(sel, 4, 'present'):.2f} "
            f"wrong/stale {share(sel, 3, 'wrong'):.2f}|{share(sel, 4, 'wrong'):.2f}"
        )


def write_disagreements(rows, out, count):
    bad = [r for r in rows if r[3] != r[4]]
    lines = [f"{len(bad)} of {len(rows)} arm verdicts differ\n"]
    for case, _budget, arm, needle, judge, why, letter in bad[:count]:
        lines.append(
            f"## {case['id']} arm {arm} ({case['class']}/{case['kind']}): needle {needle}, judge {judge} ({why})"
        )
        lines.append("truth: " + json.dumps(case["truth"], ensure_ascii=False))
        lines += ["  - " + p.replace("\n", " ") for p in case["passages"][letter]]
        lines.append("")
    Path(out).write_text("\n".join(lines), encoding="utf-8")


def join(first_dir, second_dir, tag):
    """Judge 1 and judge 2 on the same (budget, session, fact, arm): the files have different letters and order."""
    out = {}
    for d, slot in ((first_dir, 0), (second_dir, 1)):
        for r in load(d, tag):
            case, budget, arm = r[0], r[1], r[2]
            out.setdefault((budget, case["session"], case["fact"], arm), [case["class"], None, None])[slot + 1] = r[4]
    return {k: v for k, v in out.items() if v[1] and v[2]}


def agreed_rates(both):
    """Present and wrong shares per (budget, arm, class) over the cases on which both judges gave the same label."""
    out = []
    for budget, arm, cls in sorted({(k[0], k[3], v[0]) for k, v in both.items()}):
        sel = [v for k, v in both.items() if k[0] == budget and k[3] == arm and v[0] == cls]
        agreed = [v for v in sel if v[1] == v[2]]
        if agreed:
            pres = sum(1 for v in agreed if v[1] == "present") / len(agreed)
            wrong = sum(1 for v in agreed if v[1] == "wrong") / len(agreed)
            out.append(
                f"  {budget:>6s} {arm:8s} {cls:10s} agreed {len(agreed):2d} of {len(sel):2d} "
                f"present {pres:.2f} wrong {wrong:.2f}"
            )
    return out


def two_judges(first_dir, second_dir, tag):
    both = join(first_dir, second_dir, tag)
    print("judge 1 against judge 2:")
    for cls in ("keep", "superseded"):
        pairs = [(v[1], v[2]) for v in both.values() if v[0] == cls]
        k = kappa(pairs)
        agree = sum(a == b for a, b in pairs) / max(1, len(pairs))
        print(f"  {cls}: n={len(pairs)} agreement {agree:.2f} kappa {k if k is None else round(k, 2)}")
    print("rates where both judges agree (present share of the agreed cases, n agreed of n):")
    print("\n".join(agreed_rates(both)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("tag")
    ap.add_argument("--cases", type=int, default=10)
    ap.add_argument("--out")
    ap.add_argument("--second", help="directory of a second judge (different order and letters)")
    a = ap.parse_args()
    if a.second:
        two_judges(a.dir, a.second, a.tag)
        return
    rows = load(a.dir, a.tag)
    report(rows)
    if a.out:
        write_disagreements(rows, a.out, a.cases)


if __name__ == "__main__":
    main()
