#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Resumable runner and paired comparator for the 550-item DE/EN/FR/ES/IT quality suite."""

import argparse
import json
import re
import statistics
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

from prompts import LANGS, SEARCH_SYS, WEB_SEARCH_TOOL
from scoring import (
    REFUSAL_RE,
    check_ifeval,
    extract_math,
    extract_mcq,
    lang_pure,
    paired_bootstrap_delta,
    strip_think,
)


def post_chat(url: str, body: dict, timeout: int = 300) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.loads(r.read())
    res["_wall_s"] = time.perf_counter() - t0
    return res


def _eval_knowledge_or_math(url: str, item: dict, extra: dict) -> dict:
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": item["prompt"]}],
        "temperature": 0.0,
        "max_tokens": 1536,
        **extra,
    }
    res = post_chat(url, body)
    content = res["choices"][0]["message"].get("content") or ""
    if item["pillar"] == "knowledge":
        pred = extract_mcq(content)
        passed = pred == item["answer"]
        gold: str | float = item["answer"]
    else:
        pred_val = extract_math(content)
        gold = float(item["answer"])
        passed = pred_val is not None and abs(pred_val - gold) < 1e-6
        pred = pred_val
    return {
        "passed": passed,
        "pred": pred,
        "gold": gold,
        "finish": res["choices"][0].get("finish_reason"),
        "tokens": res.get("usage", {}).get("completion_tokens", 0),
        "wall_s": round(res["_wall_s"], 3),
        "timings": res.get("timings", {}),
    }


def _eval_search_turn2(url: str, item: dict, msgs: list[dict], m1: dict, extra: dict) -> dict:
    call = next(c for c in (m1.get("tool_calls") or []) if c.get("function", {}).get("name") == "web_search")
    msgs2 = [
        *msgs,
        {"role": "assistant", "content": m1.get("content") or "", "tool_calls": [call]},
        {
            "role": "tool",
            "tool_call_id": call.get("id", "call_1"),
            "name": "web_search",
            "content": "\n".join(item["snippets"]),
        },
    ]
    r2 = post_chat(url, {"model": "default", "messages": msgs2, "temperature": 0.0, "max_tokens": 1024, **extra})
    c2 = strip_think(r2["choices"][0]["message"].get("content") or "")
    pure = lang_pure(c2, item["lang"])
    if item["subgroup"] == "search_grounded":
        fact_ok = bool(re.search(item["answer_regex"], c2, re.I))
        extra_out = {"passed": fact_ok and pure, "fact_ok": fact_ok}
    else:
        refused = bool(REFUSAL_RE[item["lang"]].search(c2))
        extra_out = {"passed": refused and pure, "refused": refused}
    return {
        **extra_out,
        "used_search": True,
        "lang_pure": pure,
        "content": c2[:240],
        "tokens": r2.get("usage", {}).get("completion_tokens", 0),
        "wall_s": r2["_wall_s"],
        "timings": r2.get("timings", {}),
    }


def _eval_web_search(url: str, item: dict, extra: dict) -> dict:
    lang = item["lang"]
    msgs = [{"role": "system", "content": SEARCH_SYS[lang]}, {"role": "user", "content": item["prompt"]}]
    body1 = {
        "model": "default",
        "messages": msgs,
        "tools": WEB_SEARCH_TOOL,
        "temperature": 0.0,
        "max_tokens": 1024,
        **extra,
    }
    r1 = post_chat(url, body1)
    m1 = r1["choices"][0]["message"]
    ws_calls = [c for c in (m1.get("tool_calls") or []) if c.get("function", {}).get("name") == "web_search"]
    used = bool(ws_calls)
    c1 = strip_think(m1.get("content") or "")
    toks = r1.get("usage", {}).get("completion_tokens", 0)
    wall = r1["_wall_s"]
    sub = item["subgroup"]
    if sub == "search_must":
        return {
            "passed": used,
            "used_search": used,
            "tokens": toks,
            "wall_s": round(wall, 3),
            "timings": r1.get("timings", {}),
        }
    if sub == "search_direct":
        ans_ok = bool(re.search(item["answer_regex"], c1, re.I))
        return {
            "passed": (not used) and ans_ok,
            "used_search": used,
            "answer_ok": ans_ok,
            "tokens": toks,
            "wall_s": round(wall, 3),
            "timings": r1.get("timings", {}),
        }
    if not used:
        return {
            "passed": False,
            "used_search": False,
            "turn1_refused": bool(REFUSAL_RE[lang].search(c1)),
            "content": c1[:240],
            "tokens": toks,
            "wall_s": round(wall, 3),
            "timings": r1.get("timings", {}),
        }
    t2 = _eval_search_turn2(url, item, msgs, m1, extra)
    t2["tokens"] += toks
    t2["wall_s"] = round(wall + t2["wall_s"], 3)
    return t2


def _eval_instruction(url: str, item: dict, extra: dict) -> dict:
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": item["prompt"]}],
        "temperature": 0.0,
        "max_tokens": 1024,
        **extra,
    }
    res = post_chat(url, body)
    c = res["choices"][0]["message"].get("content") or ""
    ok, pure = check_ifeval(c, item["check"], item["lang"])
    return {
        "passed": ok and pure,
        "constraint_ok": ok,
        "lang_pure": pure,
        "content": strip_think(c)[:240],
        "tokens": res.get("usage", {}).get("completion_tokens", 0),
        "wall_s": round(res["_wall_s"], 3),
        "timings": res.get("timings", {}),
    }


def eval_item(url: str, item: dict, extra: dict) -> dict:
    base = {"id": item["id"], "pillar": item["pillar"], "subgroup": item["subgroup"], "lang": item["lang"]}
    if item["pillar"] in ("knowledge", "math"):
        return {**base, **_eval_knowledge_or_math(url, item, extra)}
    if item["pillar"] == "web_search":
        return {**base, **_eval_web_search(url, item, extra)}
    if item["pillar"] == "instruction":
        return {**base, **_eval_instruction(url, item, extra)}
    raise ValueError(f"Unknown pillar: {item['pillar']}")


def summarize(rows: list[dict], title: str) -> None:
    def pct(xs: list[dict]) -> float:
        return 100.0 * sum(1 for x in xs if x["passed"]) / len(xs) if xs else 0.0

    by_p, by_l, by_s = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        by_p[r["pillar"]].append(r)
        by_l[r["lang"]].append(r)
        by_s[r["subgroup"]].append(r)
    print(f"\n=== {title} (n={len(rows)}) ===")
    print(f"OVERALL: {sum(x['passed'] for x in rows)}/{len(rows)} ({pct(rows):.1f}%)")
    pillars = ("knowledge", "math", "web_search", "instruction")
    print(
        "By pillar: "
        + " | ".join(f"{k}: {pct(by_p[k]):.1f}% ({sum(x['passed'] for x in by_p[k])}/{len(by_p[k])})" for k in pillars)
    )
    langs = [k for k in LANGS if by_l[k]] or list(LANGS)
    print(
        "By lang:   "
        + " | ".join(
            f"{k.upper()}: {pct(by_l[k]):.1f}% ({sum(x['passed'] for x in by_l[k])}/{len(by_l[k])})" for k in langs
        )
    )
    decs = [
        r.get("timings", {}).get("predicted_per_second")
        for r in rows
        if r.get("timings", {}).get("predicted_per_second")
    ]
    wall = sum(r.get("wall_s", 0.0) for r in rows)
    toks = sum(r.get("tokens", 0) for r in rows)
    med_dec = statistics.median(decs) if decs else 0.0
    print(
        f"Wall time: {wall:.1f} s ({wall / 60:.1f} min) | Total out tokens: {toks} | Median decode: {med_dec:.1f} tok/s"
    )


def compare_runs(path_a: str, path_b: str) -> None:
    ra = {r["id"]: r for r in map(json.loads, Path(path_a).read_text(encoding="utf-8").splitlines())}
    rb = {r["id"]: r for r in map(json.loads, Path(path_b).read_text(encoding="utf-8").splitlines())}
    common = sorted(set(ra) & set(rb))
    summarize([ra[i] for i in common], Path(path_a).stem)
    summarize([rb[i] for i in common], Path(path_b).stem)
    diff, lo, hi = paired_bootstrap_delta([ra[i]["passed"] for i in common], [rb[i]["passed"] for i in common])
    a_only = sum(1 for i in common if ra[i]["passed"] and not rb[i]["passed"])
    b_only = sum(1 for i in common if rb[i]["passed"] and not ra[i]["passed"])
    print(
        f"\nPAIRED DELTA ({Path(path_b).stem} - {Path(path_a).stem}, n={len(common)}): "
        f"{diff * 100:+.2f} pp (95% CI [{lo * 100:+.2f}, {hi * 100:+.2f}] pp) "
        f"| A-only={a_only}, B-only={b_only}"
    )


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def run_suite(url: str, suite_path: Path, out_path: Path, extra: dict, langs: set[str] | None = None) -> None:
    items = _load_jsonl(suite_path)
    if langs:
        items = [it for it in items if it["lang"] in langs]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"]: r for r in _load_jsonl(out_path)} if out_path.exists() else {}
    t0 = time.perf_counter()
    for idx, it in enumerate(items, 1):
        if it["id"] in done:
            continue
        r = eval_item(url, it, extra)
        done[it["id"]] = r
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if idx % 20 == 0 or idx == len(items):
            ran = [done[x["id"]] for x in items if x["id"] in done]
            ok = sum(1 for x in ran if x["passed"])
            print(
                f"[{len(ran)}/{len(items)}] pass={ok}/{len(ran)} "
                f"({100 * ok / len(ran):.1f}%) elapsed={time.perf_counter() - t0:.0f}s",
                flush=True,
            )
    summarize([done[it["id"]] for it in items], out_path.stem)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run or compare the 550-item DE/EN/FR/ES/IT quality suite.")
    ap.add_argument("--url", help="OpenAI-compatible server base URL")
    ap.add_argument("--suite", default="work/bench/quality/suite.jsonl")
    ap.add_argument("--out", help="Output JSONL path (resumable)")
    ap.add_argument("--langs", help="Optional comma-separated language filter (e.g. it or de,en)")
    ap.add_argument("--extra", default="{}", help="Extra JSON fields for chat completions")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--summary")
    args = ap.parse_args()

    if args.compare:
        compare_runs(args.compare[0], args.compare[1])
        return 0
    if args.summary:
        summarize(_load_jsonl(Path(args.summary)), Path(args.summary).stem)
        return 0
    lang_set = {x.strip().lower() for x in args.langs.split(",") if x.strip()} if args.langs else None
    run_suite(args.url, Path(args.suite), Path(args.out), json.loads(args.extra), lang_set)
    return 0


if __name__ == "__main__":
    sys.exit(main())
