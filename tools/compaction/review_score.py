#!/usr/bin/env python3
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
        budget = key_file.name.split("-")[1]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("tag")
    ap.add_argument("--cases", type=int, default=10)
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = load(a.dir, a.tag)
    report(rows)
    if a.out:
        write_disagreements(rows, a.out, a.cases)


if __name__ == "__main__":
    main()
