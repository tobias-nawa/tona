#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The cpu backend against the CPU reference on the three mini models (built from the committed headers, nothing is
downloaded): tona-check compares every step's logits with cpu/ref (same top-1), then runs the same tokens in passes of
random width with partial commits, a save point and a stash round trip on two slots, and every row must equal the
width-1 run bitwise.

Usage: tools/cpu_backend_check.py [--build DIR] [--models DIR] [--only coder,ornith,bolt] [--steps N]
exit 1 on any difference. Standard library only. The ctest `cpu_backend` runs two models and few steps: the coverage
build is unoptimized.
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


def check(tona_check: str, model: str, model_id: str, steps: int = STEPS, prompt: str = PROMPT) -> bool:
    # Four threads: a spinning OpenMP team of every thread of a busy machine takes minutes instead of seconds
    env = dict(os.environ, OMP_NUM_THREADS="4", TONA_SEQS="2")
    cmd = [tona_check, model, prompt, "--backend", "cpu", "-n", str(steps), "--widths", str(WIDTHS_SEED)]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    tail = r.stderr.strip().splitlines()[-2:] + r.stdout.strip().splitlines()[-1:]
    print(f"{model_id}: {'ok' if r.returncode == 0 else 'FAILED'}", *tail, sep="\n  ")
    return r.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", default=os.path.join(make_mini_model.ROOT, "work", "build", "cpu"))
    ap.add_argument("--models", default=make_mini_model.MODELS)
    ap.add_argument("--only", default=",".join(mini_token_check.MODELS), help="mini models to check, comma separated")
    ap.add_argument("--steps", type=int, default=STEPS, help="tokens of the greedy run")
    ap.add_argument("--prompt", default=PROMPT, help="text of the greedy run; the mini models read it byte by byte")
    a = ap.parse_args()
    exe = os.path.join(a.build, "tona-check.exe" if os.name == "nt" else "tona-check")
    ids = [m for m in a.only.split(",") if m in mini_token_check.MODELS]
    if not ids:
        raise SystemExit(f"--only names no mini model (known: {', '.join(mini_token_check.MODELS)})")
    results = [check(exe, mini_token_check.build_model(m, a.models, reuse=True), m, a.steps, a.prompt) for m in ids]
    print("cpu backend check:", "identical" if all(results) else "FAILED")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
