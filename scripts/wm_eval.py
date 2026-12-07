#!/usr/bin/python3 -I
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Measurements of the text mark (research/88-text-watermark.md): detection by length and after edits, the
false-positive rate on text without the mark, and the quality check on the model's own probabilities.

    wm_eval.py gen URL OUT.jsonl [--n 200] [--max-tokens 500] [--seed 1000] [--temperature T]
        one prose answer per prompt from a running server (own port, never 8662), non-thinking, one request at a time
    wm_eval.py detect TONA MODEL.gguf TEXTS.jsonl [--first 100,200,500] [--edit 0.1,0.3] [--human FILE...]
        marked share per length and per edit share, with `tona detect`; --human: windows of public-domain text
    wm_eval.py stats LOG
        the lines `wm_stats` of a server log (TONA_WM_STATS=1): mean of -log p - entropy over responses (0 for a sampler
        that draws from the model's distribution) with a 95 % interval (bootstrap over responses)
    wm_eval.py stats A.log B.log
        the lines `wm_stats` of two server logs (TONA_WM_STATS=1): mean -log p and entropy per response,
        difference B - A with a 95 % interval (bootstrap over responses)

Standard library only. Texts and logs go where you point them; nothing is written next to this script.
"""

import argparse
import json
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

TOPICS = [
    "the history of the printing press",
    "how vaccines train the immune system",
    "the causes of the French Revolution",
    "life in a medieval town",
    "why the sky changes colour at sunset",
    "the economics of renewable energy",
    "the migration of Arctic terns",
    "how a bill becomes law",
    "the invention of the telephone",
    "coral reef ecosystems",
    "the rise and fall of the Roman Republic",
    "how memory works in the human brain",
    "the Silk Road",
    "the role of bees in agriculture",
    "a lighthouse keeper on a stormy night",
    "the discovery of penicillin",
    "plate tectonics and earthquakes",
    "the philosophy of Stoicism",
    "urban gardening in a crowded city",
    "the history of chess",
    "how glaciers shape valleys",
    "the Industrial Revolution in Britain",
    "why people procrastinate",
    "the life cycle of stars",
    "a village that loses its only bridge",
    "the origins of jazz",
    "how the internet routes a message",
    "the Dust Bowl of the 1930s",
    "the art of bread baking",
    "ocean tides and the moon",
    "the Apollo programme",
    "the decline of the cod fisheries",
    "how languages change over centuries",
    "the ethics of animal testing",
    "a lonely robot in an empty museum",
    "the Black Death and its aftermath",
    "how airplanes stay in the air",
    "the history of the bicycle",
    "microbes in the human gut",
    "the Treaty of Westphalia",
    "why forests matter for the climate",
    "the work of a country doctor",
    "the history of the Olympic Games",
    "how the stock market works",
    "the water cycle",
    "a child's first day at a new school",
    "the printing of money and inflation",
    "the Renaissance in Florence",
    "how bridges carry load",
    "the future of public transport",
]
FORMS = [
    "Write an essay of about 400 words about {t}.",
    "Explain {t} to a curious teenager in several paragraphs.",
    "Write a short story of about 400 words that involves {t}.",
    "Give a balanced overview of {t}: background, current debates and what may come next.",
]
DEFAULT_SAMPLING = {}  # the server's own defaults for a request without a temperature: what a user gets


def prompts(n: int) -> list[str]:
    all_prompts = [f.format(t=t) for t in TOPICS for f in FORMS]
    random.Random(7).shuffle(all_prompts)
    return all_prompts[:n]


def ask(url: str, text: str, max_tokens: int, seed: int, temperature: float | None) -> dict:
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "seed": seed,
    }
    if temperature is not None:
        body["temperature"] = temperature
    req = urllib.request.Request(
        url + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    return {"answer": d["choices"][0]["message"].get("content") or "", "tokens": d["usage"]["completion_tokens"]}


def cmd_gen(a: argparse.Namespace) -> None:
    out = Path(a.out)
    done = len(out.read_text().splitlines()) if out.exists() else 0
    for i, p in enumerate(prompts(a.n)):
        if i < done:
            continue
        t0 = time.perf_counter()
        row = {"id": i, "prompt": p, **ask(a.url, p, a.max_tokens, a.seed + i, a.temperature)}
        row["seconds"] = time.perf_counter() - t0
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(i, row["tokens"], f"{row['tokens'] / row['seconds']:.1f} tok/s", flush=True)


def edit(text: str, share: float, rng: random.Random, pool: list[str]) -> str:
    """Each word is replaced, deleted, or followed by an inserted word with probability `share` (thirds)."""
    out = []
    for w in text.split(" "):
        if rng.random() >= share:
            out.append(w)
            continue
        op = rng.randrange(3)
        if op == 0:
            out.append(rng.choice(pool))
        elif op == 2:
            out.extend([w, rng.choice(pool)])
    return " ".join(out)


def run_detect(tona: str, model: str, texts: list[str], first: int) -> list[dict]:
    with tempfile.TemporaryDirectory(dir="/var/tmp") as d:
        files = []
        for i, t in enumerate(texts):
            f = Path(d) / f"{i:05d}.txt"
            f.write_text(t)
            files.append(str(f))
        cmd = [tona, "detect", "--json", "--model", model] + (["--first", str(first)] if first else []) + files
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return [json.loads(line) for line in res.stdout.splitlines()]


def summarize(rows: list[dict]) -> str:
    marked = sum(r["verdict"] == "likely marked by Tona" for r in rows)
    short = sum(r["verdict"] == "too short to tell" for r in rows)
    p = sorted(r["p_value"] for r in rows)
    return (
        f"{marked}/{len(rows)} marked ({100 * marked / len(rows):.1f} %), too short {short}, "
        f"mean bit {statistics.mean(r['score'] for r in rows):.3f}, median counted "
        f"{statistics.median(r['counted'] for r in rows):.0f}, median p {p[len(p) // 2]:.1e}"
    )


def human_windows(files: list[str], words: int, per_file: int) -> list[str]:
    rng = random.Random(11)
    out = []
    for f in files:
        ws = re.sub(r"\s+", " ", Path(f).read_text(errors="replace")).split(" ")
        for _ in range(per_file):
            at = rng.randrange(2000, max(2001, len(ws) - words))
            out.append(" ".join(ws[at : at + words]))
    return out


def report_edits(a: argparse.Namespace, texts: list[str]) -> None:
    pool = sorted({w for t in texts for w in t.split() if w.isalpha()})
    for share in [float(x) for x in a.edit.split(",") if x]:
        rng = random.Random(3)
        edited = [edit(t, share, rng, pool) for t in texts]
        print(f"edited {share:.0%} of the words, all tokens: {summarize(run_detect(a.tona, a.model, edited, 0))}")


def report_human(a: argparse.Namespace) -> None:
    for words in (150, 400):
        w = human_windows(a.human, words, 150)
        print(f"human text, windows of {words} words: {summarize(run_detect(a.tona, a.model, w, 0))}")


def cmd_detect(a: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in Path(a.texts).read_text().splitlines()]
    texts = [r["answer"] for r in rows if r["answer"].strip()]
    print(f"texts: {len(texts)}, mean tokens {statistics.mean(r['tokens'] for r in rows):.0f}")
    for k in [int(x) for x in a.first.split(",")] + [0]:
        print(f"first {k or 'all'} tokens: {summarize(run_detect(a.tona, a.model, texts, k))}")
    report_edits(a, texts)
    if a.human:
        report_human(a)


def load_stats(log: str) -> list[tuple[float, float, int]]:
    rows = []
    for line in Path(log).read_text(errors="replace").splitlines():
        m = re.search(r"wm_stats mark=\d n=(\d+) marked=(\d+) nll=([\d.]+) entropy=([\d.]+)", line)
        if m:
            rows.append((float(m[3]), float(m[4]), int(m[1])))
    return rows


def boot_diff(a: list[float], b: list[float]) -> tuple[float, float, float]:
    rng = random.Random(5)
    ds = sorted(
        statistics.mean(rng.choices(b, k=len(b))) - statistics.mean(rng.choices(a, k=len(a))) for _ in range(4000)
    )
    return statistics.mean(b) - statistics.mean(a), ds[100], ds[3899]


def cmd_stats(a: argparse.Namespace) -> None:
    sa = load_stats(a.a)
    if not a.b:
        d, lo, hi = boot_diff([0.0] * len(sa), [r[0] - r[1] for r in sa])
        print(f"responses: {len(sa)}; mean(-log p - entropy) = {d:+.4f} nats (95 % interval {lo:+.4f} .. {hi:+.4f})")
        return
    sb = load_stats(a.b)
    print(f"responses: A {len(sa)}, B {len(sb)}; tokens: A {sum(r[2] for r in sa)}, B {sum(r[2] for r in sb)}")
    for name, i in (("-log p of the drawn token (nats)", 0), ("entropy of the model (nats)", 1)):
        d, lo, hi = boot_diff([r[i] for r in sa], [r[i] for r in sb])
        print(
            f"{name}: A {statistics.mean(r[i] for r in sa):.4f}, B {statistics.mean(r[i] for r in sb):.4f}, "
            f"B - A = {d:+.4f} (95 % interval {lo:+.4f} .. {hi:+.4f})"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("url"), g.add_argument("out")
    g.add_argument("--n", type=int, default=200), g.add_argument("--max-tokens", type=int, default=500)
    g.add_argument("--seed", type=int, default=1000), g.add_argument("--temperature", type=float)
    d = sub.add_parser("detect")
    d.add_argument("tona"), d.add_argument("model"), d.add_argument("texts")
    d.add_argument("--first", default="100,200,500"), d.add_argument("--edit", default="0.1,0.3")
    d.add_argument("--human", nargs="*", default=[])
    s = sub.add_parser("stats")
    s.add_argument("a"), s.add_argument("b", nargs="?")
    args = ap.parse_args()
    {"gen": cmd_gen, "detect": cmd_detect, "stats": cmd_stats}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
