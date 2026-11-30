#!/usr/bin/env python3
"""The cpu backend against the CPU reference on the three mini models (built from the committed headers, nothing is
downloaded): tona-check compares every step's logits with cpu/ref (same top-1), then runs the same tokens in passes of
random width with partial commits, a save point and a stash round trip on two slots, and every row must equal the
width-1 run bitwise.

Usage: tools/cpu_backend_check.py [--build DIR] [--models DIR]   exit 1 on any difference. Standard library only.
"""

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import make_mini_model
import mini_token_check

PROMPT = "Write a function."
STEPS = 16
WIDTHS_SEED = 3


def check(tona_check: str, model: str, model_id: str) -> bool:
    # Four threads: a spinning OpenMP team of every thread of a busy machine takes minutes instead of seconds
    env = dict(os.environ, OMP_NUM_THREADS="4", TONA_SEQS="2")
    cmd = [tona_check, model, PROMPT, "--backend", "cpu", "-n", str(STEPS), "--widths", str(WIDTHS_SEED)]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    tail = r.stderr.strip().splitlines()[-2:] + r.stdout.strip().splitlines()[-1:]
    print(f"{model_id}: {'ok' if r.returncode == 0 else 'FAILED'}", *tail, sep="\n  ")
    return r.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", default=os.path.join(make_mini_model.ROOT, "work", "build", "cpu"))
    ap.add_argument("--models", default=make_mini_model.MODELS)
    a = ap.parse_args()
    exe = os.path.join(a.build, "tona-check.exe" if os.name == "nt" else "tona-check")
    results = [check(exe, mini_token_check.build_model(m, a.models), m) for m in mini_token_check.MODELS]
    print("cpu backend check:", "identical" if all(results) else "FAILED")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
