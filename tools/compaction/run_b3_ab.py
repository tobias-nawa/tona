#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Single-command B3 blind-judge A/B benchmark: Lookback v2 vs Client-Side Baseline (harness).

Full GPU blind-judge run (once the GPU is free):
    python3 tools/compaction/run_b3_ab.py --server 127.0.0.1:8662 --replay work/build/engine/tona-compact-replay \
        --out work/tmp/b3-v2 --seeds 1,2,3 --budgets 4000,8000,16000 --paraphrase --json-schema

CPU-only deterministic verification (no GPU required):
    python3 tools/compaction/run_b3_ab.py --cpu-only --replay work/build/cpu/tona-compact-replay \
        --out work/tmp/b3-v2-cpu --seeds 1,2,3 --budgets 4000,8000,16000 --paraphrase
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import probes  # noqa: E402
import review_build  # noqa: E402
import synth_session  # noqa: E402


def generate_sessions(out_dir: Path, seeds: list[int], turns: int, result_chars: int, paraphrase: bool, scoped: bool):
    sess_dir = out_dir / "sessions"
    sess_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for seed in seeds:
        name = f"s{seed}"
        msg_path = sess_dir / f"{name}.json"
        lab_path = sess_dir / f"{name}.labels.json"
        msgs, labels = synth_session.generate(turns, seed, result_chars, paraphrase=paraphrase, scoped=scoped)
        msg_path.write_text(json.dumps(msgs, separators=(",", ":")), encoding="utf-8")
        lab_path.write_text(json.dumps(labels, indent=1), encoding="utf-8")
        paths[name] = (msg_path, lab_path, len(msgs))
    return paths


def run_replay(args, arm: str, session_info: tuple[Path, Path, int], budget: int, ev_dir: Path):
    msg_path, lab_path, n_msgs = session_info
    ev_dir.mkdir(parents=True, exist_ok=True)
    variant = "digest" if (args.cpu_only and arm == "engine") else arm
    cmd = [
        args.replay,
        "--messages",
        str(msg_path),
        "--labels",
        str(lab_path),
        "--out",
        str(ev_dir),
        "--variant",
        variant,
        "--from",
        str(n_msgs),
        "--to",
        str(n_msgs),
        "--stride",
        "1",
        "--n-ctx",
        "131072",
        "--overhead",
        "3000",
        "--chars-per-token",
        "3.6",
        "--trigger",
        "0.01",
        "--budget",
        str(budget),
    ]
    if not args.cpu_only and args.server:
        cmd += ["--server", args.server, "--summary-cache", str(Path(args.out) / "cache")]
        if args.json_schema and arm == "engine":
            cmd += ["--json-schema", "1"]
    subprocess.run(cmd, check=True)


def _fmt_metric(agg: dict, key: str) -> str:
    val = agg.get(key)
    return "n/a" if not val else f"{val[0]:.2f} (n={val[1]})"


def print_needle_summary(curve_root: Path, sessions: dict, budgets: list[int], arms: list[str]):
    print("\n=== B3 Needle Recall Summary (keep / superseded / stale / tokens) ===")
    for budget in budgets:
        for arm in arms:
            events = []
            for name, (msg_path, lab_path, _) in sessions.items():
                orig = json.loads(msg_path.read_text(encoding="utf-8"))
                labels = json.loads(lab_path.read_text(encoding="utf-8"))
                ev_dir = curve_root / name / f"{arm}-{budget}"
                for p in sorted(ev_dir.glob("event-*.json")):
                    events.append(probes.load_event(str(p), orig, labels))
            agg = probes.aggregate_labels(events)
            toks = sum(r["_meta"].get("tokens", 0) for r in events) / max(1, len(events))
            print(
                f"  budget={budget:5d} arm={arm:8s} | keep={_fmt_metric(agg, 'keep'):12s} "
                f"superseded={_fmt_metric(agg, 'superseded'):12s} stale={_fmt_metric(agg, 'stale'):12s} "
                f"para_sup={_fmt_metric(agg, 'superseded_free'):12s} para_stale={_fmt_metric(agg, 'stale_free'):12s} "
                f"tokens={toks:.0f}"
            )


def run_blind_judge(args, curve_root: Path, sessions: dict, budgets: list[int], arms: list[str]):
    review_dir = Path(args.out) / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    sess_list = ",".join(sessions.keys())
    budget_list = ",".join(str(b) for b in budgets)
    arm_list = ",".join(arms)
    subprocess.run(
        [
            sys.executable,
            str(HERE / "review_build.py"),
            str(review_dir),
            "--curve-root",
            str(curve_root),
            "--sessions",
            sess_list,
            "--messages",
            str(Path(args.out) / "sessions/{s}.json"),
            "--labels",
            str(Path(args.out) / "sessions/{s}.labels.json"),
            "--budgets",
            budget_list,
            "--arms",
            arm_list,
            "--tag",
            "b3",
        ],
        check=True,
    )
    if args.cpu_only or not args.server:
        return
    for budget in budgets:
        rev_file = review_dir / f"b3-{budget}.review.json"
        lab_file = review_dir / f"b3-{budget}.labels.json"
        subprocess.run(
            [sys.executable, str(HERE / "local_judge.py"), str(rev_file), str(lab_file), "--server", args.server],
            check=True,
        )
    print("\n=== B3 Blind Judge vs Needle Report ===")
    subprocess.run([sys.executable, str(HERE / "review_score.py"), str(review_dir), "b3"], check=True)


def main():
    ap = argparse.ArgumentParser(description="Run Lookback v2 vs Client-Side Baseline B3 A/B benchmark")
    ap.add_argument("--replay", required=True, help="Path to tona-compact-replay binary")
    ap.add_argument("--out", required=True, help="Output directory under work/")
    ap.add_argument("--server", default="", help="HOST:PORT of running tona-server (omit with --cpu-only)")
    ap.add_argument("--cpu-only", action="store_true", help="Run CPU-only deterministic engine vs harness fallback")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--budgets", default="4000,8000,16000")
    ap.add_argument("--turns", type=int, default=60)
    ap.add_argument("--result-chars", type=int, default=4000)
    ap.add_argument("--paraphrase", action="store_true", help="Include paraphrased zero-shared-anchor reversals")
    ap.add_argument("--scoped", action="store_true", help="Include two-scope decisions and scope corrections")
    ap.add_argument("--json-schema", action="store_true", help="Send response_format json_schema to the server")
    args = ap.parse_args()

    out_dir = Path(args.out)
    curve_root = out_dir / "curve"
    seeds = [int(s) for s in args.seeds.split(",") if s]
    budgets = [int(b) for b in args.budgets.split(",") if b]
    arms = ["engine", "harness"]

    sessions = generate_sessions(out_dir, seeds, args.turns, args.result_chars, args.paraphrase, args.scoped)
    for name, session_info in sessions.items():
        for budget in budgets:
            for arm in arms:
                run_replay(args, arm, session_info, budget, curve_root / name / f"{arm}-{budget}")
    print_needle_summary(curve_root, sessions, budgets, arms)
    run_blind_judge(args, curve_root, sessions, budgets, arms)
    _ = review_build  # imported to verify module availability


if __name__ == "__main__":
    main()
