#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Speed floor of a release (#1311): run tona-bench with one fixed model per platform, compare with the stored floor.

  release_speed_floor.py check PLATFORM --bench tona-bench --model MODEL.gguf   run it, then compare
  release_speed_floor.py check PLATFORM --output FILE                           compare a recorded tona-bench output
  release_speed_floor.py record PLATFORM --output FILE --source research/measurements/<file>.md
                                                                                store the measured values as the floor

The run is fixed in scripts/release_speed_floors.json ("run": model, prompt of 511 tokens, 128 decoded tokens in
passes of 1, 3 rounds, context 2048). Per platform the file holds the measured median of prefill and decode, the
measured range (highest minus lowest round) and the measurement file it came from. The floor is the median minus that
range, so a run inside the spread of the recorded one passes and a real slowdown does not. Decode and prefill are
compared apart.

Exit status: 0 both rates are at or above the floor; 1 one is below; 2 the platform has no recorded floor (nothing was
checked: this is not a pass); 3 the output is not the fixed run or cannot be read.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

FLOORS = Path(__file__).with_name("release_speed_floors.json")
HEADER = re.compile(r"^Backend (\S+), prefill (\d+), decode (\d+) in passes of (\d+), (\d+) rounds", re.M)
SUMMARY = re.compile(r"^(prefill|decode): median ([\d.]+) tok/s, range ([\d.]+) \.\.\. ([\d.]+) \((\d+) rounds\)", re.M)


class BadRun(Exception):
    pass


def parse_output(text: str, run: dict) -> dict:
    """Backend name and, per rate, median and range of a tona-bench output; BadRun if it is not the fixed run."""
    header = HEADER.search(text)
    if not header:
        raise BadRun("no 'Backend ..., prefill ..., decode ...' line: not the output of tona-bench")
    backend, prefill, decode, width, rounds = header.group(1), *map(int, header.groups()[1:])
    want = (run["prefill"], run["decode"], run["width"], run["rounds"])
    if (prefill, decode, width, rounds) != want:
        raise BadRun(f"run was prefill {prefill}, decode {decode}, width {width}, {rounds} rounds; expected {want}")
    rates = {}
    for kind, median, low, high, _ in SUMMARY.findall(text):
        rates[kind] = {"median": float(median), "spread": round(float(high) - float(low), 2)}
    if set(rates) != {"prefill", "decode"}:
        raise BadRun("the prefill and decode summary lines are missing")
    return {"backend": backend, "rates": rates}


def floor_of(entry: dict, kind: str) -> float:
    return entry["measured"][kind]["median"] - entry["measured"][kind]["spread"]


def compare(platform: str, parsed: dict, floors: dict) -> tuple[int, list[str]]:
    entry = floors["platforms"].get(platform)
    if entry is None:
        return 2, [f"{platform}: unknown platform (known: {', '.join(floors['platforms'])})"]
    if not entry.get("measured"):
        return 2, [f"{platform}: NO FLOOR recorded, nothing was checked (this is not a pass); record one with 'record'"]
    if not parsed["backend"].startswith(entry["backend"]):
        return 3, [f"{platform}: the run used backend {parsed['backend']}, the floor is for {entry['backend']}"]
    lines, status = [], 0
    for kind in ("decode", "prefill"):
        got, floor = parsed["rates"][kind]["median"], floor_of(entry, kind)
        ok = got >= floor
        status = status or (0 if ok else 1)
        lines.append(f"{platform} {kind}: {got:.2f} tok/s, floor {floor:.2f} ({'ok' if ok else 'BELOW THE FLOOR'})")
    return status, lines


def run_bench(bench: str, model: str, run: dict) -> str:
    if Path(model).name != run["model"]:
        raise BadRun(f"the fixed model is {run['model']}, not {Path(model).name}")
    cmd = [bench, model, "-p", str(run["prefill"]), "-d", str(run["decode"]), "-b", str(run["width"]),
           "-r", str(run["rounds"]), "--ctx", str(run["ctx"])]  # fmt: skip
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if done.returncode:
        raise BadRun(f"tona-bench failed ({done.returncode}): {done.stderr.strip()[-300:]}")
    return done.stdout


def record(platform: str, parsed: dict, source: str, floors: dict) -> None:
    if platform not in floors["platforms"]:
        raise BadRun(f"unknown platform {platform}")
    if not parsed["backend"].startswith(floors["platforms"][platform]["backend"]):
        raise BadRun(f"backend {parsed['backend']} does not match {platform}")
    floors["platforms"][platform] = {**floors["platforms"][platform], "measured": parsed["rates"], "source": source}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("check", "record"))
    ap.add_argument("platform")
    ap.add_argument("--output", help="recorded tona-bench output")
    ap.add_argument("--bench", help="tona-bench binary to run")
    ap.add_argument("--model")
    ap.add_argument("--source", help="measurement file of a record")
    ap.add_argument("--floors", default=str(FLOORS))
    args = ap.parse_args(argv)
    floors = json.loads(Path(args.floors).read_text(encoding="utf-8"))
    try:
        if args.output:
            text = Path(args.output).read_text(encoding="utf-8")
        elif args.bench and args.model:
            if not floors["platforms"].get(args.platform, {}).get("measured") and args.action == "check":
                status, lines = compare(args.platform, {}, floors)  # no floor: do not spend the run
                print("\n".join(lines), file=sys.stderr)
                return status
            text = run_bench(args.bench, args.model, floors["run"])
        else:
            ap.error("give --output FILE, or --bench and --model")
        parsed = parse_output(text, floors["run"])
        if args.action == "record":
            if not args.source or not Path(args.source).is_file():
                raise BadRun("record needs --source, the measurement file of this run (it must exist)")
            record(args.platform, parsed, args.source, floors)
            Path(args.floors).write_text(json.dumps(floors, indent=2) + "\n", encoding="utf-8", newline="\n")
            print(f"{args.platform}: floor recorded from {args.source}", file=sys.stderr)
            return 0
        status, lines = compare(args.platform, parsed, floors)
    except (BadRun, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    print("\n".join(lines), file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main())
