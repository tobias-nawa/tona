#!/usr/bin/env python3
"""Runs the replay rig over corpora and variants and writes one aggregate JSON (numbers only, no session text).

A corpus is NAME=MESSAGES.json[,LABELS.json]. For each corpus and variant the rig writes its events under
OUT/NAME/VARIANT and probes.py scores them; the result file holds, per corpus and variant, the event count, the mean
prompt tokens after compaction, the recall per probe and the labelled recall per class. It can be published; the
event directories hold session text and stay under OUT (work/).

    run_round.py --replay BIN --out DIR --variants digest,mask,none [--n-ctx N] [--stride K] CORPUS [CORPUS ...]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_variant(a, name, messages, labels, variant):
    out = Path(a.out) / name / (variant + a.tag)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [a.replay, "--messages", messages, "--out", str(out), "--variant", variant]
    cmd += ["--n-ctx", str(a.n_ctx), "--stride", str(a.stride), "--overhead", str(a.overhead)]
    cmd += ["--chars-per-token", str(a.chars_per_token)]
    if labels:
        cmd += ["--labels", labels]
    cmd += a.extra.split()
    subprocess.run(cmd, check=True, capture_output=True)
    probe = [sys.executable, str(HERE / "probes.py"), messages, str(out), "--json"]
    if labels:
        probe += ["--labels", labels]
    report = json.loads(subprocess.run(probe, check=True, capture_output=True, text=True).stdout)
    return next(iter(report.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpora", nargs="+")
    ap.add_argument("--replay", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="digest,mask,none")
    ap.add_argument("--n-ctx", type=int, default=131072)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--overhead", type=int, default=15000)
    ap.add_argument("--chars-per-token", type=float, default=3.6)
    ap.add_argument("--extra", default="", help="more flags of the replay rig, e.g. --summary-cache DIR --weights ...")
    ap.add_argument("--tag", default="", help="suffix of the event directory, to keep runs with other flags apart")
    ap.add_argument("--result", help="JSON file for the aggregate numbers (default OUT/result.json)")
    a = ap.parse_args()
    result = {}
    for c in a.corpora:
        name, _, files = c.partition("=")
        messages, _, labels = files.partition(",")
        result[name] = {v: run_variant(a, name, messages, labels or None, v) for v in a.variants.split(",")}
    path = Path(a.result or Path(a.out) / "result.json")
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
