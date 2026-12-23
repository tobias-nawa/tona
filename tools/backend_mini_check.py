#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""A GPU backend against the CPU reference on the mini models (built from the committed headers, nothing is
downloaded): `tona-check --backend NAME` runs a greedy trace of the backend, compares every step's logits with the
reference, replays the trace in passes of random width with partial commits, a save point and a stash round trip, and
compares prefill with decode. The reference is the CPU oracle in f32, so the check does not depend on the KV format of
the backend and needs no recorded file.

Usage: tools/backend_mini_check.py --backend hip|cuda|metal [--build DIR] [--only coder,inkling]
           [--steps N] [--no-prefill] [--strict]
DIR holds tona-check of a build with that backend (default work/build/engine). Exit 1 on any failure, 2 when a
program or a model is missing or when no model was compared. Standard library only. A model of the list that a
backend does not support yet is reported as "not supported" (tona-check exits 2 with the backend's own message) and
does not fail the run unless --strict.

Rule per backend (the same on every model; `TONA_DETERMINISTIC=1` is set):
  top-1 equal in every step                     (tona-check exit code)
  worst relative deviation of the logits <= REL (the f32 oracle against the backend's own rounding)
  0 rows of the widths run not bit-identical    (the contract of TONA_DETERMINISTIC)
  max |d nll| of prefill against decode <= NLL  (0.01 nat, docs/backends/README.md)
"""

import argparse
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import make_mini_model
import mini_token_check

# Mini models have well-conditioned weights: the recorded HIP and CUDA runs on the mini Ornith and Bolt end at 4e-6 and
# 7e-7 (research/measurements). The bounds are two to three orders above that; tighten them to the first recorded run.
RULES = {"hip": {"rel": 1e-3, "nll": 0.01}, "cuda": {"rel": 1e-3, "nll": 0.01}, "metal": {"rel": 1e-3, "nll": 0.01}}
PROMPT = mini_token_check.PROMPTS[0]
STEPS = 192  # 25 prompt tokens plus 192 steps pass the 152 keys that the sparse layers of Bienenelfe always read
WIDTHS_SEED, PREFILL_SEED = 3, 5
CHECK = re.compile(r"^Check: (\d+) steps, top-1 equal in (\d+), worst relative deviation ([0-9.e+-]+)", re.M)
WIDTHS = re.compile(r"^Widths \(seed \d+, (\d+) slots\): \d+ passes, (\d+) rows, (\d+) not bit-identical", re.M)
NLL = re.compile(r"^Prefill against decode: \d+ tokens prefilled, max \|d nll\| ([0-9.e+-]+)", re.M)


def verdict(text: str, rule: dict, prefill: bool) -> list[str]:
    """The failures of one run; an empty list is a pass."""
    found = []
    m = CHECK.search(text)
    if not m:
        return ["no 'Check:' line in the output"]
    steps, same, rel = int(m[1]), int(m[2]), float(m[3])
    if same != steps:
        found.append(f"top-1 equal in {same} of {steps} steps")
    if rel > rule["rel"]:
        found.append(f"worst relative deviation {rel:.2e} > {rule['rel']:.0e}")
    w = WIDTHS.search(text)
    if not w or int(w[3]):
        found.append("widths run: " + (f"{w[3]} rows not bit-identical" if w else "missing"))
    n = NLL.search(text)
    if prefill and (not n or float(n[1]) > rule["nll"]):
        found.append("prefill against decode: " + (f"max |d nll| {n[1]} > {rule['nll']}" if n else "missing"))
    return found


def run_one(exe: str, backend: str, model: str, steps: int, prefill: bool) -> tuple[str, str]:
    cmd = [exe, model, PROMPT, "--backend", backend, "-n", str(steps), "--widths", str(WIDTHS_SEED)]
    if prefill:
        cmd += ["--prefill", str(PREFILL_SEED)]
    env = dict(os.environ, TONA_DETERMINISTIC="1", TONA_SEQS="2")
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    text = r.stdout + r.stderr
    if r.returncode == 2:
        return "unsupported", text.strip().splitlines()[-1] if text.strip() else "exit 2"
    return ("ok" if r.returncode == 0 else "failed"), text


def report(model_id: str, a: argparse.Namespace, status: str, text: str) -> int:
    """Prints the line of one model; 1 when it counts as a failure (a model that was not compared is not "ok")."""
    if status == "unsupported":
        print(f"{model_id}: not supported on {a.backend} ({text})")
        return int(a.strict)
    problems = verdict(text, RULES[a.backend], not a.no_prefill)
    if status == "failed" or problems:
        print(f"{model_id}: FAILED " + "; ".join(problems or ["tona-check exit code 1"]))
        return 1
    keep = [line for line in text.splitlines() if CHECK.match(line) or NLL.match(line)]
    print(f"{model_id}: ok " + " | ".join(keep))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", required=True, choices=sorted(RULES))
    ap.add_argument("--build", default=os.path.join(make_mini_model.ROOT, "work", "build", "engine"))
    ap.add_argument("--models", default=make_mini_model.MODELS)
    ap.add_argument("--only", default=",".join(mini_token_check.MODELS), help="mini models, comma separated")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--no-prefill", action="store_true", help="skip the prefill against decode part")
    ap.add_argument("--strict", action="store_true", help="a model the backend does not support fails the run")
    a = ap.parse_args()
    exe = os.path.join(a.build, "tona-check.exe" if os.name == "nt" else "tona-check")
    if not os.path.exists(exe):
        print(f"{exe} is missing: build the engine with this backend first", file=sys.stderr)
        return 2
    ids = [m for m in a.only.split(",") if m in mini_token_check.MODELS]
    if not ids:
        print(f"--only names no mini model (known: {', '.join(mini_token_check.MODELS)})", file=sys.stderr)
        return 2
    bad = compared = 0
    for model_id in ids:
        model = mini_token_check.build_model(model_id, a.models, reuse=True)
        status, text = run_one(exe, a.backend, model, a.steps, not a.no_prefill)
        compared += status != "unsupported"
        bad += report(model_id, a, status, text)
    return conclude(a.backend, bad, compared, len(ids))


def conclude(backend: str, bad: int, compared: int, total: int) -> int:
    """The last line and the exit code: 1 on a failure, 2 when no model was compared (nothing to call identical)."""
    if bad:
        print(f"backend mini check ({backend}): FAILED")
        return 1
    if not compared:
        print(f"backend mini check ({backend}): nothing compared, no model of the list runs on this backend")
        return 2
    print(f"backend mini check ({backend}): identical on {compared} of {total} models")
    return 0


if __name__ == "__main__":
    sys.exit(main())
