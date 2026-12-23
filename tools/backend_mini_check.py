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
import dataclasses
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
# Models whose bounds come from the measured noise of the int8 activation rounding instead of a fixed number: the
# reference rounds the activations like the GPU decode kernels (TONA_REF_Q8ACT=1), the KV cache is F16 and the FP8
# matrix path is off, so what remains between the card and the reference is the order of the f32 sums and the F16
# stores.
# `tona-check --noise 1` runs the rounded oracle against the exact one; the relative bound is NOISE_FACTOR times its
# worst relative deviation, and a top-1 flip counts only where the reference's margin exceeds NOISE_FACTOR times its
# worst absolute deviation (a flip moves the gap of two logits by at most twice the noise of one logit).
NOISE_MODELS = {"ministral": {"TONA_MINISTRAL_KV": "f16", "TONA_M3_FP8": "0", "TONA_REF_Q8ACT": "1"}}
NOISE_FACTOR = 2
# Residual of a backend against the rounded reference, recorded from `--calibrate` on a healthy build (largest over the
# calibration prompts, relative and absolute); the bound is NOISE_FACTOR times it. It is data, not measured at run time:
# a faulty build would otherwise raise its own bound. Without an entry the noise of the rounding itself is the bound.
RESIDUAL: dict[tuple[str, str], tuple[float, float]] = {("hip", "ministral"): (5.360e-02, 3.819e00)}
CALIBRATION_PROMPTS = (
    *mini_token_check.PROMPTS,
    "Explain in three sentences why the sky is blue.",
    "Translate to German: The quick brown fox jumps over the lazy dog.",
    "def fib(n):",
)
# The mini Inkling cannot carry a logits bound through the int8 activation rounding of the fast decode path: the
# rounding alone moves its logits by 0.3 to 0.4 relative on the same experts (research/measurements). Its HIP check runs
# the decode path without int8 inputs (TONA_INKLING_FAST=0), with the oracle running the experts the GPU picked
# (test_gpu_inkling_forward, TONA_TAP_FAST=1): a router near-tie that flips is fine only below twice the key shift of
# the rounding, a flip at a larger margin fails, and the logits stay within NOISE_FACTOR times the recorded residual.
INKLING_FORCED_ENV = {"TONA_INKLING_FAST": "0", "TONA_TAP_FAST": "1", "TONA_DETERMINISTIC": "1"}
# backend -> largest relative logits residual over CALIBRATION_PROMPTS (slow path, forced experts)
INKLING_RESIDUAL: dict[str, float] = {"hip": 1.764e-02}
INKLING_TOKENS = 24
FORCED = re.compile(
    r"^fast path: (\d+) visits, (\d+) flips, (\d+) at a margin .*worst logits relative ([0-9.e+-]+);", re.M
)
PROMPT = mini_token_check.PROMPTS[0]
STEPS = 192  # 25 prompt tokens plus 192 steps pass the 152 keys that the sparse layers of Bienenelfe always read
WIDTHS_SEED, PREFILL_SEED = 3, 5
CHECK = re.compile(r"^Check: (\d+) steps, top-1 equal in (\d+), worst relative deviation ([0-9.e+-]+)", re.M)
WIDTHS = re.compile(r"^Widths \(seed \d+, (\d+) slots\): \d+ passes, (\d+) rows, (\d+) not bit-identical", re.M)
FLIPS = re.compile(r"^Flips: (\d+) of (\d+) are decisive", re.M)
NOISE = re.compile(
    r"^Noise: \d+ steps, top-1 equal in \d+, worst relative deviation ([0-9.e+-]+), worst \|d\| ([0-9.e+-]+)", re.M
)
RESIDUAL_ABS = re.compile(r"^Check: .*worst \|d\| ([0-9.e+-]+)", re.M)
NLL = re.compile(r"^Prefill against decode: \d+ tokens prefilled, max \|d nll\| ([0-9.e+-]+)", re.M)


def verdict(text: str, rule: dict, prefill: bool) -> list[str]:
    """The failures of one run; an empty list is a pass."""
    found = []
    m = CHECK.search(text)
    if not m:
        return ["no 'Check:' line in the output"]
    steps, same, rel = int(m[1]), int(m[2]), float(m[3])
    flips = FLIPS.search(text)
    if flips:
        if int(flips[1]):
            found.append(f"{flips[1]} of {flips[2]} top-1 flips are decisive")
    elif same != steps:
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


def measure_noise(exe: str, model: str, steps: int, extra: dict) -> tuple[float, float]:
    """The worst relative and absolute deviation of the rounded oracle against the exact one (CPU only)."""
    env = dict(os.environ, TONA_DETERMINISTIC="1", **extra)
    r = subprocess.run(
        [exe, model, PROMPT, "--noise", "1", "-n", str(steps)], capture_output=True, text=True, env=env, check=False
    )
    m = NOISE.search(r.stdout + r.stderr)
    if r.returncode or not m:
        raise RuntimeError("tona-check --noise failed: " + (r.stdout + r.stderr).strip()[-300:])
    return float(m[1]), float(m[2])


def limits_for(exe: str, backend: str, model_id: str, model: str, steps: int):
    """(env, relative bound, flip margin) of a model of NOISE_MODELS, else None. The recorded residual of the backend
    sets the bound; without one the noise of the activation rounding does (too loose to catch a fault)."""
    extra = NOISE_MODELS.get(model_id)
    if not extra:
        return None
    rel, absolute = RESIDUAL.get((backend, model_id)) or measure_noise(exe, model, steps, extra)
    print(f"{model_id}: residual used for the bound: relative {rel:.3e}, absolute {absolute:.3e}", file=sys.stderr)
    return extra, NOISE_FACTOR * rel, absolute  # tona-check applies the factor 2 of the flip arithmetic itself


@dataclasses.dataclass
class RunSpec:
    exe: str
    backend: str
    model: str
    steps: int
    prefill: bool
    limits: tuple | None = None  # (env, relative bound, flip margin) of limits_for
    ref_steps: int | None = None  # steps compared with the CPU oracle (None: all)


def run_one(spec: RunSpec):
    """(status, text, relative bound or None)"""
    cmd = [spec.exe, spec.model, PROMPT, "--backend", spec.backend, "-n", str(spec.steps), "--widths", str(WIDTHS_SEED)]
    if spec.prefill:
        cmd += ["--prefill", str(PREFILL_SEED)]
    if spec.ref_steps is not None:
        cmd += ["--ref", str(spec.ref_steps)]
    env = dict(os.environ, TONA_DETERMINISTIC="1", TONA_SEQS="2")
    bound = None
    if spec.limits:
        extra, bound, absolute = spec.limits
        env.update(extra)
        cmd += ["--flip-margin", repr(absolute)]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    text = r.stdout + r.stderr
    if r.returncode == 2:
        return "unsupported", text.strip().splitlines()[-1] if text.strip() else "exit 2", bound
    return ("ok" if r.returncode == 0 else "failed"), text, bound


def calibrate(exe: str, backend: str, model_id: str, model: str, steps: int) -> int:
    """Prints the residual of a healthy build against the rounded reference over CALIBRATION_PROMPTS and the line to
    record in RESIDUAL (largest relative and largest absolute residual)."""
    extra = NOISE_MODELS.get(model_id)
    if not extra:
        print(f"{model_id}: no noise-based bound, nothing to calibrate")
        return 0
    env = dict(os.environ, TONA_DETERMINISTIC="1", TONA_SEQS="2", **extra)
    rels, abss = [], []
    for prompt in CALIBRATION_PROMPTS:
        r = subprocess.run(
            [exe, model, prompt, "--backend", backend, "-n", str(steps)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        m = CHECK.search(r.stdout + r.stderr)
        d = RESIDUAL_ABS.search(r.stdout + r.stderr)
        if not m or not d:
            print(f"{model_id}: calibration run failed: {(r.stdout + r.stderr).strip()[-200:]}")
            return 1
        rels.append(float(m[3]))
        abss.append(float(d[1]))
        print(f"{model_id}: {prompt[:40]!r}: relative {rels[-1]:.3e}, absolute {abss[-1]:.3e}")
    print(f'RESIDUAL[("{backend}", "{model_id}")] = ({max(rels):.3e}, {max(abss):.3e})')
    return 0


def inkling_forced(build: str, model: str, prompts: tuple[str, ...]) -> list[tuple[str, int, int, float]]:
    """(prompt, flips, flips at a large margin, worst relative logits) per prompt; empty without the program."""
    exe = os.path.join(build, "test_gpu_inkling_forward")
    if not os.path.exists(exe):
        return []
    found = []
    for prompt in prompts:
        env = dict(os.environ, TONA_TAP_PROMPT=prompt, **INKLING_FORCED_ENV)
        r = subprocess.run([exe, model, str(INKLING_TOKENS)], capture_output=True, text=True, env=env, check=False)
        m = FORCED.search(r.stdout + r.stderr)
        if not m:
            raise RuntimeError("test_gpu_inkling_forward gave no result: " + (r.stdout + r.stderr).strip()[-300:])
        found.append((prompt, int(m[2]), int(m[3]), float(m[4])))
    return found


def check_inkling(a: argparse.Namespace, model: str) -> int:
    """The forced-routing check of the mini Inkling on HIP; 1 on a failure. With --calibrate it prints the residual."""
    runs = inkling_forced(a.build, model, CALIBRATION_PROMPTS if a.calibrate else (PROMPT,))
    if not runs:
        print("inkling: test_gpu_inkling_forward is not built, forced-routing check skipped")
        return 0
    worst = max(r[3] for r in runs)
    if a.calibrate:
        print(f'INKLING_RESIDUAL["{a.backend}"] = {worst:.3e}')
        return 0
    bound = NOISE_FACTOR * INKLING_RESIDUAL[a.backend] if a.backend in INKLING_RESIDUAL else None
    problems = [f"{r[2]} flips at a large margin" for r in runs if r[2]]
    if bound is not None and worst > bound:
        problems.append(f"logits relative {worst:.2e} > {bound:.2e}")
    verdict_text = "FAILED " + "; ".join(problems) if problems else "ok"
    print(
        f"inkling (forced routing, no int8 inputs): {verdict_text} | flips {sum(r[1] for r in runs)}, worst {worst:.2e}"
    )
    return int(bool(problems))


def report(model_id: str, a: argparse.Namespace, status: str, text: str, bound: float | None = None) -> int:
    """Prints the line of one model; 1 when it counts as a failure (a model that was not compared is not "ok")."""
    if status == "unsupported":
        print(f"{model_id}: not supported on {a.backend} ({text})")
        return int(a.strict)
    rule = dict(RULES[a.backend], rel=bound) if bound is not None else RULES[a.backend]
    problems = verdict(text, rule, not a.no_prefill)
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
    ap.add_argument("--calibrate", action="store_true", help="print the residual to record in RESIDUAL and stop")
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
        if a.calibrate:
            bad += calibrate(exe, a.backend, model_id, model, a.steps)
            continue
        limits = limits_for(exe, a.backend, model_id, model, a.steps)
        forced = a.backend == "hip" and model_id == "inkling"  # compared by check_inkling, not against the exact oracle
        spec = RunSpec(exe, a.backend, model, a.steps, not a.no_prefill, limits, 0 if forced else None)
        status, text, bound = run_one(spec)
        compared += status != "unsupported"
        bad += report(model_id, a, status, text, bound)
    if a.backend == "hip" and "inkling" in ids:
        bad += check_inkling(a, mini_token_check.build_model("inkling", a.models, reuse=True))
    return int(bool(bad)) if a.calibrate else conclude(a.backend, bad, compared, len(ids))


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
