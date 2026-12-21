#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Natural-language tool-calling and approval evaluation harness for tona-app."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app_tools_cases import (
    CASES,
    CHAT_TOOLS,
    DEFAULT_DATE,
    DEFAULT_TZ,
    EMPTY_CHAT_TOOLS,
    NOTES_TOOLS,
    EvalCase,
    TurnSpec,
    chat_system,
    notes_system,
)
from app_tools_grade import (
    OUTCOMES,
    PASS_OUTCOMES,
    StageResult,
    check_language_retention,
    classify_case,
    grade_turn,
    parse_tool_calls,
)
from app_tools_mock import MockBackend
from app_tools_schemas import AGENT_MIN_TOKENS, agent_system

BackendFn = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None, int], dict[str, Any]]


@dataclass(frozen=True)
class EvalConfig:
    model: str = "default"
    date: str = DEFAULT_DATE
    tz: str = DEFAULT_TZ
    max_tokens: int = 512
    timeout_s: int = 300


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    category: str
    lang: str
    profile: str
    outcome: str
    visual_choice: str
    lang_retained: bool | None
    stages: list[StageResult]
    prompt_tokens: int
    completion_tokens: int


class OpenAIBackend:
    """OpenAI-compatible /v1/chat/completions HTTP client using Python stdlib only."""

    def __init__(self, url: str, model: str = "default", timeout_s: int = 300) -> None:
        self.endpoint = url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.timeout_s = timeout_s

    def __call__(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, max_tokens: int
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        if tools is not None:
            payload["tools"] = tools
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))


def server_ctx(url: str, timeout_s: int = 30) -> int:
    """Return the context the loaded model has (`n_ctx` of GET /health, the field clients size themselves by)."""
    with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout_s) as resp:
        return int(json.loads(resp.read().decode("utf-8")).get("n_ctx") or 0)


def ctx_error(have: int, want: int) -> str:
    """Return the failure text when the server planned less context than the run asked for, else an empty string."""
    if have >= want:
        return ""
    return f"server planned a context of {have} tokens, the run asked for {want} (the card could not hold more)"


def agent_size_error(report: dict[str, Any]) -> str:
    """Return the failure text when an agent-sized case reached the server shorter than AGENT_MIN_TOKENS."""
    sized = {c.case_id for c in CASES if c.agent_sized}
    short = [r["case_id"] for r in report["cases"] if r["case_id"] in sized and r["prompt_tokens"] < AGENT_MIN_TOKENS]
    return f"agent-sized case under {AGENT_MIN_TOKENS} prompt tokens: {', '.join(short)}" if short else ""


def measure_schema_tokens(backend: BackendFn, date: str = DEFAULT_DATE, tz: str = DEFAULT_TZ) -> dict[str, int]:
    """Measure exact prompt tokens consumed by system prompts and tool definitions."""
    chat_msgs = [{"role": "system", "content": chat_system(date, tz)}, {"role": "user", "content": "Hi"}]
    notes_msgs = [{"role": "system", "content": notes_system("Kunden/Acme")}, {"role": "user", "content": "Hi"}]

    def probe(msgs: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> int:
        resp = backend(msgs, tools, 1)
        return int((resp.get("usage") or {}).get("prompt_tokens") or 0)

    chat_with, chat_base = probe(chat_msgs, CHAT_TOOLS), probe(chat_msgs, None)
    empty_with = probe(chat_msgs, EMPTY_CHAT_TOOLS)
    notes_with, notes_base = probe(notes_msgs, NOTES_TOOLS), probe(notes_msgs, None)
    return {
        "chat_system_plus_tools": chat_with,
        "chat_system_only": chat_base,
        "chat_tools_overhead": max(0, chat_with - chat_base),
        "chat_tool_count": len(CHAT_TOOLS),
        "chat_empty_system_plus_tools": empty_with,
        "chat_empty_tools_overhead": max(0, empty_with - chat_base),
        "chat_empty_tool_count": len(EMPTY_CHAT_TOOLS),
        "notes_system_plus_tools": notes_with,
        "notes_system_only": notes_base,
        "notes_tools_overhead": max(0, notes_with - notes_base),
        "notes_tool_count": len(NOTES_TOOLS),
    }


def _append_assistant(messages: list[dict[str, Any]], msg: dict[str, Any]) -> None:
    entry: dict[str, Any] = {"role": "assistant", "content": str(msg.get("content") or "")}
    if msg.get("tool_calls"):
        entry["tool_calls"] = msg["tool_calls"]
    messages.append(entry)


def _append_tool_outputs(messages: list[dict[str, Any]], msg: dict[str, Any], outputs: dict[str, str]) -> None:
    for call in parse_tool_calls(msg):
        if call.name in outputs:
            messages.append(
                {"role": "tool", "tool_call_id": call.call_id, "name": call.name, "content": outputs[call.name]}
            )


def _maybe_run_bridge(
    spec: TurnSpec,
    msg: dict[str, Any],
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    backend: BackendFn,
    max_tokens: int,
) -> tuple[dict[str, Any], int, int, bool]:
    if not spec.optional_bridge_tool:
        return msg, 0, 0, False
    calls = parse_tool_calls(msg)
    if not calls or not all(c.name == spec.optional_bridge_tool for c in calls):
        return msg, 0, 0, False
    _append_tool_outputs(messages, msg, {spec.optional_bridge_tool: spec.bridge_output})
    resp = backend(messages, tools, max_tokens)
    msg2 = (resp.get("choices") or [{}])[0].get("message") or {}
    usage = resp.get("usage") or {}
    _append_assistant(messages, msg2)
    return msg2, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0), True


def _run_turn(
    case: EvalCase,
    spec: TurnSpec,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    backend: BackendFn,
    max_tokens: int,
) -> tuple[StageResult, dict[str, Any]]:
    if spec.user_message is not None:
        messages.append({"role": "user", "content": spec.user_message})
    resp = backend(messages, tools, max_tokens)
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    usage = resp.get("usage") or {}
    p_tok, c_tok = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
    _append_assistant(messages, msg)
    msg, b_p, b_c, bridge_used = _maybe_run_bridge(spec, msg, messages, tools, backend, max_tokens)
    graded = grade_turn(spec, msg)
    stage = StageResult(
        stage=graded.stage,
        outcome=graded.outcome,
        tool_name=graded.tool_name,
        detail=graded.detail,
        prompt_tokens=p_tok + b_p,
        completion_tokens=c_tok + b_c,
        bridge_used=bridge_used,
        visual_choice=graded.visual_choice,
        lang_retained=check_language_retention(case.lang, msg),
    )
    return stage, msg


def _aggregate_lang_retention(stages: list[StageResult]) -> bool | None:
    checked = [s.lang_retained for s in stages if s.lang_retained is not None]
    if not checked:
        return None
    return all(checked)


def run_case(case: EvalCase, backend: BackendFn, config: EvalConfig) -> CaseResult:
    """Execute one single-turn or multi-turn evaluation case against a backend."""
    if case.profile == "notes":
        sys_prompt, tools = notes_system(case.open_page), NOTES_TOOLS
    else:
        sys_prompt = (agent_system if case.agent_sized else chat_system)(config.date, config.tz)
        tools = EMPTY_CHAT_TOOLS if case.workspace == "empty" else CHAT_TOOLS
    messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    stages: list[StageResult] = []
    for spec in case.turns:
        try:
            stage, msg = _run_turn(case, spec, messages, tools, backend, config.max_tokens)
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
            stages.append(StageResult(spec.stage, "bad_args", "", f"request_error:{exc}"))
            break
        stages.append(stage)
        if stage.outcome != "direct_pass":
            break
        if spec.tool_outputs:
            _append_tool_outputs(messages, msg, spec.tool_outputs)

    visual = next((s.visual_choice for s in reversed(stages) if s.visual_choice), "")
    return CaseResult(
        case_id=case.case_id,
        category=case.category,
        lang=case.lang,
        profile=case.profile,
        outcome=classify_case(case, stages),
        visual_choice=visual,
        lang_retained=_aggregate_lang_retention(stages),
        stages=stages,
        prompt_tokens=sum(s.prompt_tokens for s in stages),
        completion_tokens=sum(s.completion_tokens for s in stages),
    )


def _group_stats(results: list[CaseResult], key_fn: Callable[[CaseResult], str]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[CaseResult]] = {}
    for res in results:
        groups.setdefault(key_fn(res), []).append(res)
    summary: dict[str, dict[str, Any]] = {}
    for key, items in groups.items():
        passed = sum(1 for r in items if r.outcome in PASS_OUTCOMES)
        checked = [r.lang_retained for r in items if r.lang_retained is not None]
        retained = sum(1 for ok in checked if ok)
        entry: dict[str, Any] = {"pass": passed, "total": len(items), "rate": round(100.0 * passed / len(items), 1)}
        if checked:
            entry["lang_retained"] = retained
            entry["lang_checked"] = len(checked)
            entry["lang_retention_rate"] = round(100.0 * retained / len(checked), 1)
        summary[key] = entry
    return summary


def run_suite(
    backend: BackendFn,
    cases: tuple[EvalCase, ...] | list[EvalCase] = CASES,
    config: EvalConfig | None = None,
    url: str = "mock",
) -> dict[str, Any]:
    """Run the full benchmark suite and return the machine-readable JSON report."""
    cfg = config or EvalConfig()
    schema_tokens = measure_schema_tokens(backend, cfg.date, cfg.tz)
    results = [run_case(case, backend, cfg) for case in cases]
    counts = {name: sum(1 for r in results if r.outcome == name) for name in OUTCOMES}
    passed = counts["direct_pass"] + counts["followup_pass"]
    total = len(results)
    weather_choices = {r.case_id: r.visual_choice for r in results if r.category == "weather_e2e"}
    return {
        "model": cfg.model,
        "url": url,
        "date": cfg.date,
        "tz": cfg.tz,
        "schema_tokens": schema_tokens,
        "summary": {
            "pass": passed,
            "total": total,
            "pass_rate": round(100.0 * passed / total, 1) if total else 0.0,
            "outcomes": counts,
        },
        "by_category": _group_stats(results, lambda r: r.category),
        "by_language": _group_stats(results, lambda r: r.lang),
        "weather_visual_choices": weather_choices,
        "cases": [asdict(r) for r in results],
    }


def _lang_retention_cell(stats: dict[str, Any]) -> str:
    if "lang_checked" not in stats:
        return "-"
    return f"{stats['lang_retained']}/{stats['lang_checked']} ({stats['lang_retention_rate']:.1f}%)"


def format_markdown(report: dict[str, Any]) -> str:
    """Format a crisp Markdown summary table from a run_suite report."""
    s, st = report["summary"], report["schema_tokens"]
    lines = [
        f"# tona-app Tool-Calling Eval ({report['model']})",
        "",
        f"Pass: {s['pass']}/{s['total']} ({s['pass_rate']:.1f}%), fixed date {report['date']} ({report['tz']}).",
        "",
        "## Schema token overhead",
        "",
        "| Profile | Tools | System + tools tokens | System only | Tool schema overhead |",
        "|---|---:|---:|---:|---:|",
        (
            f"| chat | {st['chat_tool_count']} | {st['chat_system_plus_tools']} "
            f"| {st['chat_system_only']} | {st['chat_tools_overhead']} |"
        ),
        (
            f"| chat, empty workspace | {st['chat_empty_tool_count']} | {st['chat_empty_system_plus_tools']} "
            f"| {st['chat_system_only']} | {st['chat_empty_tools_overhead']} |"
        ),
        (
            f"| notes | {st['notes_tool_count']} | {st['notes_system_plus_tools']} "
            f"| {st['notes_system_only']} | {st['notes_tools_overhead']} |"
        ),
        "",
        "## Outcomes",
        "",
        "| Outcome | Count |",
        "|---|---:|",
        *[f"| {name} | {s['outcomes'][name]} |" for name in OUTCOMES],
        "",
        "## By language",
        "",
        "| Lang | Pass | Total | Rate | Lang retention |",
        "|---|---:|---:|---:|---|",
        *[
            f"| {lang} | {v['pass']} | {v['total']} | {v['rate']:.1f}% | {_lang_retention_cell(v)} |"
            for lang, v in report["by_language"].items()
        ],
        "",
        "## By category",
        "",
        "| Category | Pass | Total | Rate |",
        "|---|---:|---:|---:|",
        *[f"| {cat} | {v['pass']} | {v['total']} | {v['rate']:.1f}% |" for cat, v in report["by_category"].items()],
    ]
    if report.get("weather_visual_choices"):
        lines.extend(["", "## Weather E2E visual choices", "", "| Case | Visual choice |", "|---|---|"])
        lines.extend(f"| {cid} | {choice or '-'} |" for cid, choice in report["weather_visual_choices"].items())
    lines.extend(
        [
            "",
            "## Cases",
            "",
            "| Case | Lang | Category | Outcome | Visual choice | Lang retained | Stages |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for case in report["cases"]:
        stage_str = ", ".join(f"{x['stage']}:{x['outcome']}" for x in case["stages"])
        vis = case["visual_choice"] or "-"
        ret = "-" if case["lang_retained"] is None else ("yes" if case["lang_retained"] else "no")
        row = (
            f"| {case['case_id']} | {case['lang']} | {case['category']} "
            f"| {case['outcome']} | {vis} | {ret} | {stage_str} |"
        )
        lines.append(row)
    return "\n".join(lines) + "\n"


def select_cases(raw_filter: str = "", raw_lang: str = "") -> list[EvalCase]:
    """Filter CASES by optional comma-separated case_id/category and lang filters."""
    selected = list(CASES)
    if raw_filter.strip():
        wanted = {part.strip() for part in raw_filter.split(",") if part.strip()}
        selected = [c for c in selected if c.case_id in wanted or c.category in wanted]
    if raw_lang.strip():
        langs = {part.strip().lower() for part in raw_lang.split(",") if part.strip()}
        selected = [c for c in selected if c.lang.lower() in langs]
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate natural-language tool calling for tona-app.")
    parser.add_argument("--url", default="", help="OpenAI-compatible server base URL (e.g. http://127.0.0.1:8080).")
    parser.add_argument("--mock", action="store_true", help="Run the built-in deterministic offline mock backend.")
    parser.add_argument("--model", default="default", help="Model name sent to /v1/chat/completions.")
    parser.add_argument("--cases", default="", help="Comma-separated case IDs or categories to run.")
    parser.add_argument("--lang", default="", help="Optional comma-separated language filter (e.g. de, en).")
    parser.add_argument("--max-tokens", type=int, default=512, help="Maximum completion tokens per turn.")
    parser.add_argument("--timeout", type=int, default=300, help="HTTP timeout per request in seconds.")
    parser.add_argument("--expect-ctx", type=int, default=0, help="Fail when the server's /health n_ctx is below this.")
    parser.add_argument("--out", default="", help="Optional path to write machine-readable JSON results.")
    parser.add_argument("--md-out", default="", help="Optional path to write the Markdown summary.")
    args = parser.parse_args(argv)
    if not args.mock and not args.url:
        parser.error("Provide --url or --mock.")
    selected = select_cases(args.cases, args.lang)
    if not selected:
        parser.error(f"No cases matched --cases={args.cases!r} --lang={args.lang!r}.")
    if args.expect_ctx and not args.mock:
        error = ctx_error(server_ctx(args.url), args.expect_ctx)
        if error:
            print(f"app-tools: {error}", file=sys.stderr)
            return 1
    cfg = EvalConfig(model=args.model, max_tokens=args.max_tokens, timeout_s=args.timeout)
    backend: BackendFn = MockBackend() if args.mock else OpenAIBackend(args.url, args.model, args.timeout)
    report = run_suite(backend, selected, cfg, url="mock" if args.mock else args.url)
    size_error = agent_size_error(report)
    md = format_markdown(report)
    print(md, end="")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")
    if size_error:
        print(f"app-tools: {size_error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
