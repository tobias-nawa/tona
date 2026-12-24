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

Verdicts (the same on every model; `TONA_DETERMINISTIC=1` is set):
  0 rows of the widths run not bit-identical    (the contract of TONA_DETERMINISTIC)
  prefill against decode: the 95% interval of the mean nll difference (blocks of 64 tokens) within 1% of the mean nll
  of the model (the accepted 0.01 nat on text of about 1 nat per token; Ministral is checked with FP8 matrices off); for
  a model with a prefill layer check (TAP_MODELS) the interval is printed and the layer check is the verdict
  a layer check, where the model has one on this backend: each layer of the oracle runs on the card's own input of that
  layer and an injected 1% error must fail (Ministral on HIP: test_gpu_ministral3_layers; Inkling on HIP: the forced
  routing check)
The free-running comparison with the CPU oracle (top-1 and relative deviation of the logits, the line "Check:") is
printed without a verdict: the mini models amplify the rounding of the activations to 0.04 to 1.1 relative on the CPU
alone (research/measurements/2026-12-23-mini-check-bounds.md), so no bound separates a defect from the noise. A model
without a layer check on the backend says so in its line.
"""

import argparse
import dataclasses
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gguf_info
import make_mini_model
import mini_token_check

KV_STEP_INIT = "8"
RULES = {"hip": {"nll": 0.01}, "cuda": {"nll": 0.01}, "metal": {"nll": 0.01}}
# Models whose prefill runs 8-bit float matrices (FP8) are checked with them off: the rounding of the FP8 rows is 3% of
# the nll per token on the real Ministral and 3% on its mini, with a bias that the mini inflates (random weights); the
# FP8 path is judged on the real model (research/measurements/2026-12-23-mini-check-bounds.md)
PREFILL_ENV = {"ministral": {"TONA_M3_FP8": "0"}}
# The layer checks: backend -> model -> test program of the build directory that takes the model file
LAYER_PROGRAMS = {"hip": {"ministral": "test_gpu_ministral3_layers"}}
# Models whose mega program writes a tap (TONA_TAP_OUT): tona-check --layers compares each layer on the card's own
# input.
# The prefill layer check is their verdict for prefill against decode: the mini has random weights, which amplify the
# 8-bit prefill rounding in the free-running mean nll (printed, no verdict), while one layer of the oracle on the card's
# own input finds a 1% fault in a single layer
TAP_MODELS = ("coder", "ornith", "bolt", "qwen4", "coder-ties", "qwen4-ties")
TAP_LAYERS = {"hip": TAP_MODELS, "cuda": TAP_MODELS}
# The layer check of one decode token at a time (backend -> models): only where the linear layers are exact up to float
# rounding. Qwen4 has no hyper-connection weights to take in bf16: its decode rounds the activations to int8 in every
# layer (1e-2 relative on the mini, linear layers too), so no bound separates a fault there
TAP_DECODE = {"hip": ("coder", "ornith", "bolt", "coder-ties")}
# What covers the decode pass of a tap model without a decode layer check
COVERED = "the widths run and the likelihood interval of the real model cover it, not this check"
LAYER_LINE = re.compile(r"^Layer (\d+): median ([0-9.e+-]+)", re.M)
LAYER_WIDTH = re.compile(r"^Layers: width (\d+)", re.M)
NOISE_FACTOR = 2
# A fault must show at this multiple of the float rounding bound (the 1% faults seen are 10^4 times above it)
FAULT_FACTOR = 100
# The prefill layer check: the test fault of the prefill attention scale; the layers of a clean run stay within
# PREFILL_EVEN times the floor (Ornith mini: 0.94 to 1.05 of it), the layers a 1.1 scale moves rise by PREFILL_LIFT
# (1.6 and 1.5 on the Ornith mini)
PREFILL_ATTN_FAULT = 1.1
PREFILL_EVEN = 1.25
PREFILL_LIFT = 1.3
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
ATTN = re.compile(r"\(attention ([0-9.e+-]+),")
STEPS = 192  # 25 prompt tokens plus 192 steps pass the 152 keys that the sparse layers of Bienenelfe always read
WIDTHS_SEED, PREFILL_SEED = 3, 5
CHECK = re.compile(r"^Check: (\d+) steps, top-1 equal in (\d+), worst relative deviation ([0-9.e+-]+)", re.M)
WIDTHS = re.compile(r"^Widths \(seed \d+, (\d+) slots\): \d+ passes, (\d+) rows, (\d+) not bit-identical", re.M)
NLL = re.compile(r"^Prefill against decode: \d+ tokens prefilled, max \|d nll\| ([0-9.e+-]+)", re.M)
NOISE = re.compile(
    r"Noise nll: rounded minus exact mean (\S+), 95% interval over \d+ blocks of 64 tokens \[(\S+), (\S+)\], "
    r"mean nll of the exact oracle (\S+)"
)
INTERVAL = re.compile(
    r"^Prefill minus decode nll: mean [0-9.+-]+, 95% interval over \d+ blocks of 64 tokens "
    r"\[([0-9.+-]+), ([0-9.+-]+)\]",
    re.M,
)
MEAN_NLL = re.compile(r"^Prefill -log p per token: mean [0-9.]+ \(prefill\) against ([0-9.]+) \(decode\)", re.M)


def oracle_noise(exe: str, model: str) -> tuple[float, float]:
    """(largest end of the 95% interval of the mean nll change from int8 rounding in the CPU oracle alone, mean nll)."""
    cmd = [exe, model, PROMPT, "-n", str(STEPS), "--noise", "1"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, TONA_DETERMINISTIC="1"), check=False)
    m = NOISE.search(r.stdout + r.stderr)
    if not m:
        raise RuntimeError("tona-check --noise 1 gave no nll line: " + (r.stdout + r.stderr).strip()[-300:])
    return max(abs(float(m[2])), abs(float(m[3]))), float(m[4])


def verdict(text: str, rule: dict, prefill: bool, noise=None, notes: list[str] | None = None) -> list[str]:
    """The failures of one run; an empty list is a pass. The comparison with the oracle has no verdict. A prefill
    interval over the limit fails unless the oracle alone moves the mean nll by more than the limit (`noise()`: the
    mini amplifies rounding, then it is only reported in `notes`)."""
    if not CHECK.search(text):
        return ["no 'Check:' line in the output"]
    found = []
    w = WIDTHS.search(text)
    if not w or int(w[3]):
        found.append("widths run: " + (f"{w[3]} rows not bit-identical" if w else "missing"))
    iv, mean = INTERVAL.search(text), MEAN_NLL.search(text)
    if prefill and not (iv and mean):
        found.append("prefill against decode: no interval in the output")
    elif prefill:
        worst, limit = max(abs(float(iv[1])), abs(float(iv[2]))), rule["nll"] * float(mean[1])
        noisy = noise() if worst > limit and noise else None
        if noisy and noisy[0] > rule["nll"] * noisy[1]:
            notes.append(
                f"prefill against decode has no verdict: int8 rounding alone moves this mini's mean nll by up to "
                f"{noisy[0]:.3f} nat, more than the limit {rule['nll'] * noisy[1]:.3f}"
            )
        elif worst > limit:
            found.append(
                f"prefill against decode: limit {worst:.4f} > {limit:.4f} nat ({rule['nll']:.0%} of the mean nll)"
            )
    return found


@dataclasses.dataclass
class RunSpec:
    model_id: str
    exe: str
    backend: str
    model: str
    steps: int
    prefill: bool
    ref_steps: int | None = None  # steps compared with the CPU oracle (None: all)


def run_one(spec: RunSpec):
    """(status, text)"""
    cmd = [spec.exe, spec.model, PROMPT, "--backend", spec.backend, "-n", str(spec.steps), "--widths", str(WIDTHS_SEED)]
    if spec.prefill:
        cmd += ["--prefill", str(PREFILL_SEED)]
    if spec.ref_steps is not None:
        cmd += ["--ref", str(spec.ref_steps)]
    # The KV grows in steps of a first size far above a mini prompt, so the growth would never run: a first step of 8
    # cells makes the trunk and the MTP head grow several times in every pass of the check
    env = dict(
        os.environ,
        TONA_DETERMINISTIC="1",
        TONA_SEQS="2",
        TONA_KV_STEP_INIT=KV_STEP_INIT,
        **PREFILL_ENV.get(spec.model_id, {}),
    )
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    text = r.stdout + r.stderr
    if r.returncode == 2:
        return "unsupported", text.strip().splitlines()[-1] if text.strip() else "exit 2"
    return ("ok" if r.returncode == 0 else "failed"), text


def tap_layers(exe: str, model: str, fault_layer: int | None, tmp: str) -> tuple[dict[int, float], int]:
    """(median deviation per layer, tap width) of tona-check --layers, the oracle with a 1% fault in `fault_layer`."""
    tap = os.path.join(tmp, "tap.bin")
    env = dict(os.environ, TONA_TAP_OUT=tap, TONA_MEGA_HC_BF16="1", TONA_DETERMINISTIC="1")
    if fault_layer is not None:
        env.update(TONA_REF_FAULT_LAYER=str(fault_layer), TONA_REF_FAULT_SCALE="1.01")
    cmd = [exe, model, PROMPT, "--backend", "hip", "-n", "8", "--layers", "fault" if fault_layer is not None else "1"]
    if os.path.exists(tap):
        os.remove(tap)
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    text = r.stdout + r.stderr
    if r.returncode or not (w := LAYER_WIDTH.search(text)):
        raise RuntimeError("tona-check --layers failed: " + text.strip()[-300:])
    return {int(m[1]): float(m[2]) for m in LAYER_LINE.finditer(text)}, int(w[1])


def linear_layers(kv: dict) -> list[int]:
    """The layers (1 and up) whose mixer is linear: not an attention layer and, in a model with expert blocks of their
    own, not such a block (Bolt: a Mamba block has neither KV heads nor a feed-forward width)."""
    arch = kv["general.architecture"]
    n = int(kv[f"{arch}.block_count"])
    if f"{arch}.full_attention_interval" in kv:
        interval = int(kv[f"{arch}.full_attention_interval"])
        return [k for k in range(1, n) if (k + 1) % interval]
    heads, ff = kv[f"{arch}.attention.head_count_kv"], kv[f"{arch}.feed_forward_length"]
    return [k for k in range(1, n) if not heads[k] and not ff[k]]


def check_tap_layers(a: argparse.Namespace, model: str) -> tuple[int, str]:
    """Layers of the Coder, Ornith and Bolt on HIP, the Coder with the hyper-connection weights in bf16
    (TONA_MEGA_HC_BF16=1): the layers with a linear mixer are exact up to float rounding, the attention and expert
    layers have no bound yet and are printed. A 1% fault in the mixer of one linear layer must be far above it."""
    kv = gguf_info.read_gguf(model)["kv"]
    linear = linear_layers(kv)
    fault_layer = linear[len(linear) // 2]
    with tempfile.TemporaryDirectory(dir=a.build) as tmp:
        exe = os.path.join(a.build, "tona-check")
        clean, width = tap_layers(exe, model, None, tmp)
        faulty, _ = tap_layers(exe, model, fault_layer, tmp)
    # float32 sums in another order differ by about sqrt(n) units of 2^-24
    bound = math.sqrt(width) * 2.0**-24
    linear = [k for k in linear if k in clean]  # an MTP layer in the file is not a trunk layer the tap reports
    over = [k for k in linear if clean[k] > bound]
    caught = faulty[fault_layer] > FAULT_FACTOR * bound
    qsa = ", ".join(f"{clean[k]:.1e}" for k in clean if k not in linear)
    ok = not over and caught
    worst = max(clean[k] for k in linear)
    text = (
        f"layer check ({'ok' if ok else 'FAILED'}): {len(linear)} linear-mixer layers within {bound:.1e} "
        f"(worst {worst:.1e}), a 1% fault in layer {fault_layer} gives {faulty[fault_layer]:.1e}; "
        f"other layers {qsa} have no bound yet; the default int8 hyper-connection path is covered by the "
        "NLL measurement, not by this check"
    )
    return (0 if not over and caught else 1), text


def prefill_layers(exe: str, model: str, backend: str, attn_scale: float | None, tmp: str) -> dict[int, float]:
    """Median deviation per layer of tona-check --layers prefill: the prompt goes through the card's prefill, the oracle
    takes the card's residual of each token as the input of every layer. `attn_scale` is the test fault of the card's
    prefill attention (TONA_TAP_FAULT_ATTN_SCALE, honored only with the tap file)."""
    tap = os.path.join(tmp, "tap-prefill.bin")
    env = dict(os.environ, TONA_TAP_OUT=tap, TONA_MEGA_HC_BF16="1", TONA_DETERMINISTIC="1")
    env["TONA_CUDA_PREFILL_MIN"] = "1"  # the CUDA prefill of a short prompt runs pass by pass, which has no tap
    if attn_scale is not None:
        env["TONA_TAP_FAULT_ATTN_SCALE"] = str(attn_scale)
    if os.path.exists(tap):
        os.remove(tap)
    cmd = [exe, model, PROMPT, "--backend", backend, "-n", "0", "--layers", "prefill"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    text = r.stdout + r.stderr
    if r.returncode or not LAYER_WIDTH.search(text):
        raise RuntimeError("tona-check --layers prefill failed: " + text.strip()[-300:])
    return {int(m[1]): float(m[2]) for m in LAYER_LINE.finditer(text)}


def prefill_verdict(clean: dict[int, float], faulty: dict[int, float], linear: list[int]) -> tuple[bool, str]:
    """(ok, text): a clean run is even over the layers, and the fault lifts layers that have no linear mixer only."""
    floor = statistics.median(clean[k] for k in linear if k in clean)
    uneven = [k for k in clean if clean[k] > PREFILL_EVEN * floor]
    moved = [k for k in clean if k in faulty and faulty[k] > PREFILL_LIFT * clean[k]]
    wrong = [k for k in moved if k in linear]
    ok = not uneven and not wrong and bool(moved)
    text = (
        f"prefill layer check ({'ok' if ok else 'FAILED'}): floor {floor:.1e}, "
        f"worst layer {max(clean.values()) / floor:.2f} times it"
        f"{', layers ' + str(uneven) + ' above ' + str(PREFILL_EVEN) if uneven else ''}; "
        f"an attention scale of {PREFILL_ATTN_FAULT} lifts layers {moved} by more than {PREFILL_LIFT}"
        f"{', among them linear layers ' + str(wrong) if wrong else ''}"
    )
    return ok, text


def check_prefill_layers(a: argparse.Namespace, model: str) -> tuple[int, str]:
    """The layers of the prompt through the prefill against the oracle. The 8-bit prefill matrices put the same relative
    deviation on every layer of a mini (the floor, the median over the layers with a linear mixer); a prefill attention
    scale of 1.1 must lift at least one layer above the floor by PREFILL_LIFT and no layer with a linear mixer."""
    linear = linear_layers(gguf_info.read_gguf(model)["kv"])
    with tempfile.TemporaryDirectory(dir=a.build) as tmp:
        exe = os.path.join(a.build, "tona-check")
        clean = prefill_layers(exe, model, a.backend, None, tmp)
        faulty = prefill_layers(exe, model, a.backend, PREFILL_ATTN_FAULT, tmp)
    ok, text = prefill_verdict(clean, faulty, linear)
    return (0 if ok else 1), text


def layer_check(a: argparse.Namespace, model_id: str, model: str) -> tuple[int, str]:
    """(failures, text) of the layer check of a model on the backend; a model without one says so."""
    if model_id in TAP_LAYERS.get(a.backend, ()):
        failed_pf, line_pf = check_prefill_layers(a, model)
        if model_id not in TAP_DECODE.get(a.backend, ()):
            return (
                failed_pf,
                line_pf + f"; no layer verdict for the decode pass of {model_id} on {a.backend}: " + COVERED,
            )
        failed, line = check_tap_layers(a, model)
        return failed + failed_pf, line + "; " + line_pf
    if a.backend == "hip" and model_id == "inkling":
        return check_inkling(a, model)
    program = LAYER_PROGRAMS.get(a.backend, {}).get(model_id)
    if not program:
        return 0, f"no layer check for {model_id} on {a.backend}: the comparison with the oracle has no verdict"
    exe = os.path.join(a.build, program)
    if not os.path.exists(exe):
        return 1, f"layer check {program} is not built in {a.build}"
    r = subprocess.run([exe, model], capture_output=True, text=True, check=False)
    lines = [ln for ln in (r.stdout + r.stderr).splitlines() if ln.startswith("layer ")]
    worst = max((float(m[1]) for ln in lines if (m := ATTN.search(ln))), default=None)
    if r.returncode:
        return 1, f"layer check FAILED ({program}): " + (r.stdout + r.stderr).strip().splitlines()[-1]
    what = "1% fault caught with FP8 off, doubled or skipped FP8 rows caught with FP8 on"
    return 0, f"layer check ok ({program}, {len(lines)} layers, {what}; clean attention {worst:.2e})"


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


def check_inkling(a: argparse.Namespace, model: str) -> tuple[int, str]:
    """(failures, text) of the forced-routing check of the mini Inkling on HIP; --calibrate prints the residual."""
    runs = inkling_forced(a.build, model, CALIBRATION_PROMPTS if a.calibrate else (PROMPT,))
    if not runs:
        return 1, "layer check test_gpu_inkling_forward is not built (the forced-routing check did not run)"
    worst = max(r[3] for r in runs)
    if a.calibrate:
        return 0, f'INKLING_RESIDUAL["{a.backend}"] = {worst:.3e}'
    bound = NOISE_FACTOR * INKLING_RESIDUAL[a.backend] if a.backend in INKLING_RESIDUAL else None
    problems = [f"{r[2]} flips at a large margin" for r in runs if r[2]]
    if bound is not None and worst > bound:
        problems.append(f"logits relative {worst:.2e} > {bound:.2e}")
    if bound is None:
        problems.append(f"no recorded residual for {a.backend} (run --calibrate)")
    state = "FAILED " + "; ".join(problems) if problems else "ok"
    return int(bool(problems)), (
        f"layer check (forced routing, no int8 inputs) {state} | flips {sum(r[1] for r in runs)}, worst {worst:.2e}"
        + (f", bound {bound:.2e}" if bound is not None else "")
    )


def report(model_id: str, a: argparse.Namespace, status: str, text: str, exe: str, model: str) -> int:
    """Prints the line of one model; 1 when it counts as a failure (a model that was not compared is not "ok")."""
    if status == "unsupported":
        print(f"{model_id}: not supported on {a.backend} ({text})")
        return int(a.strict)
    notes: list[str] = []
    # a model with a prefill layer check takes its verdict from that; the interval is printed below
    judged = not a.no_prefill and model_id not in TAP_LAYERS.get(a.backend, ())
    problems = verdict(text, RULES[a.backend], judged, lambda: oracle_noise(exe, model), notes)
    if problems:
        print(f"{model_id}: FAILED " + "; ".join(problems))
        return 1
    keep = [line for line in text.splitlines() if CHECK.match(line) or INTERVAL.match(line)]
    keep += notes
    print(f"{model_id}: widths and prefill ok | oracle comparison, no verdict: " + " | ".join(keep))
    return 0


# The models whose mini file carries an MTP head, and how tona-check is given it: "embedded" in the model file, or the
# file next to it
# (the mini Qwen 4 target has no head: its fixture is written without one)
_MTP_MINIS = {"ornith": "embedded", "coder": "mini-mtp.gguf"}
MTP_SWITCH = {"cuda": _MTP_MINIS, "hip": _MTP_MINIS, "metal": _MTP_MINIS}


def mtp_switch(a: argparse.Namespace, exe: str, model_id: str, model: str) -> tuple[int, str] | None:
    """(failures, line) of the stash and restore check of the MTP head (tona-check --mtp-prompt switch): a chat that
    leaves its slot and comes back continues like one that stayed. None where the model has no head to check."""
    head = MTP_SWITCH.get(a.backend, {}).get(model_id)
    if head is None:
        return None
    if head != "embedded":
        head = os.path.join(os.path.dirname(model), head)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [exe, model, PROMPT, "--backend", a.backend, "-n", "24", "--mtp", head, "--dump", os.path.join(tmp, "x")]
        cmd += ["--mtp-prompt", "switch"]
        # The rows of the truncated head that follow the context are shared by all chats: the other chat's words would
        # change what this head may propose
        env = dict(os.environ, TONA_DETERMINISTIC="1", TONA_SEQS="2", TONA_KV_STEP_INIT=KV_STEP_INIT, TONA_MTP_DYN="0")
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    text = r.stdout + r.stderr
    line = next((x for x in text.splitlines() if x.startswith("MTP switch:")), text.strip()[-200:])
    if r.returncode != 0 and "has no MTP layer" in text:
        return 0, "MTP switch: the mini file has no MTP layer, not checked"
    return int(r.returncode != 0), line


def check_model(a: argparse.Namespace, exe: str, model_id: str, model: str) -> tuple[int, int]:
    """(1 if the model was compared else 0, failures) of one mini model."""
    # The inkling HIP run does not compare the fast path with the oracle step by step (--ref 0): its forced-routing
    # layer check does
    ref_steps = 0 if a.backend == "hip" and model_id == "inkling" else None
    status, text = run_one(RunSpec(model_id, exe, a.backend, model, a.steps, not a.no_prefill, ref_steps))
    has_layers = model_id in TAP_LAYERS.get(a.backend, ())
    done = int(status != "unsupported" or has_layers)
    bad = report(model_id, a, status, text, exe, model)
    if done:
        failed, line = layer_check(a, model_id, model)
        print(f"{model_id}: {line}")
        bad += failed
        if (switched := mtp_switch(a, exe, model_id, model)) is not None:
            print(f"{model_id}: {switched[1]}")
            bad += switched[0]
    return done, bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", required=True, choices=sorted(RULES))
    ap.add_argument("--build", default=os.path.join(make_mini_model.ROOT, "work", "build", "engine"))
    ap.add_argument("--models", default=make_mini_model.MODELS)
    ap.add_argument("--only", default=",".join(mini_token_check.MODELS), help="mini models, comma separated")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--no-prefill", action="store_true", help="skip the prefill against decode part")
    ap.add_argument("--calibrate", action="store_true", help="print the Inkling residual to record and stop")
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
            if a.backend == "hip" and model_id == "inkling":
                print(check_inkling(a, model)[1])
            continue
        done, failed = check_model(a, exe, model_id, model)
        compared += done
        bad += failed
    return 0 if a.calibrate else conclude(a.backend, bad, compared, len(ids))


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
