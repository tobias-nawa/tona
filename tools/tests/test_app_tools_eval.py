# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for the natural tona-app tool-calling benchmark and grading harness."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
BENCH_AGENT = str(ROOT / "bench" / "agent")
if BENCH_AGENT not in sys.path:
    sys.path.insert(0, BENCH_AGENT)

import app_tools_cases as cases_mod  # noqa: E402
import app_tools_eval as eval_mod  # noqa: E402
import app_tools_grade as grade_mod  # noqa: E402


def _tool_msg(name: str, args: dict[str, Any] | str, call_id: str = "call_1") -> dict[str, Any]:
    raw = args if isinstance(args, str) else json.dumps(args)
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": raw}}],
    }


def _scripted_backend(replies: list[dict[str, Any]]):
    idx = 0

    def backend(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, max_tokens: int) -> dict[str, Any]:
        nonlocal idx
        p_tok = max(1, (len(json.dumps(messages)) + (len(json.dumps(tools)) if tools is not None else 0)) // 4)
        if max_tokens <= 1:
            return {
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": p_tok, "completion_tokens": 1},
            }
        msg = replies[min(idx, len(replies) - 1)]
        idx += 1
        return {
            "choices": [{"message": msg}],
            "usage": {"prompt_tokens": p_tok, "completion_tokens": 16},
        }

    return backend


def _case(case_id: str) -> cases_mod.EvalCase:
    return next(c for c in cases_mod.CASES if c.case_id == case_id)


def _production_chat() -> dict[str, Any]:
    # The chat prompt and tool sets tona-app sends, exported from the Go code (app/internal/agent)
    return json.loads((Path(BENCH_AGENT) / "app_tools_chat.json").read_text(encoding="utf-8"))


def test_exact_production_schemas_and_prompts():
    chat = _production_chat()
    assert chat["tools_full"] == cases_mod.CHAT_TOOLS
    assert chat["tools_empty"] == cases_mod.EMPTY_CHAT_TOOLS
    # A workspace without files sends fewer tools (#1513)
    assert len(cases_mod.EMPTY_CHAT_TOOLS) < len(cases_mod.CHAT_TOOLS)
    assert len(cases_mod.NOTES_TOOLS) == 10
    chat_names = {t["function"]["name"] for t in cases_mod.CHAT_TOOLS}
    notes_names = {t["function"]["name"] for t in cases_mod.NOTES_TOOLS}
    assert "create_chart" in chat_names
    assert "update_chart" in chat_names
    assert "query_documents" in chat_names
    assert "web_search" in chat_names
    assert "schedule" in chat_names
    assert "read_page" in notes_names
    assert "search_notes" in notes_names

    chart_tool = next(t for t in cases_mod.CHAT_TOOLS if t["function"]["name"] == "create_chart")
    params = chart_tool["function"]["parameters"]
    assert params["required"] == ["title", "kind"]
    assert "categories" in params["properties"]
    assert "series" in params["properties"]

    sys_prompt = cases_mod.chat_system("2026-12-08", "Europe/Berlin")
    assert "Current date: Tuesday, 2026-12-08 (Europe/Berlin)." in sys_prompt
    assert "You are tona, a local assistant. Always reply in the user's language." in sys_prompt
    assert "You cannot open archives (.zip, .tar, .7z, .rar)" in sys_prompt
    assert "Call tools directly when needed" in sys_prompt
    assert "Keep conversation, short answers, and code snippets in chat" in sys_prompt
    assert "For multi-point numerical data (3+ points) or comparisons" in sys_prompt
    assert "approval" not in sys_prompt.lower()
    assert ":" not in sys_prompt.split("Current date:")[1].split(".")[0]

    notes_prompt = cases_mod.notes_system("Kunden/Acme")
    assert "You are the notes assistant of tona. Answer in the user's language." in notes_prompt
    assert "confirm what you did in one or two sentences in the user's language." in notes_prompt
    assert "The page the user has open: Kunden/Acme" in notes_prompt

    web_tool = next(t for t in cases_mod.CHAT_TOOLS if t["function"]["name"] == "web_search")
    assert "approval" not in json.dumps(web_tool).lower()
    sched_tool = next(t for t in cases_mod.CHAT_TOOLS if t["function"]["name"] == "schedule")
    assert "approval" not in json.dumps(sched_tool).lower()
    assert sched_tool["function"]["parameters"]["properties"]["kind"]["enum"] == ["reminder", "agent"]
    table_tool = next(t for t in cases_mod.CHAT_TOOLS if t["function"]["name"] == "add_table_widget")
    assert "2D array of cell strings" in table_tool["function"]["parameters"]["properties"]["rows"]["description"]
    doc_tool = next(t for t in cases_mod.CHAT_TOOLS if t["function"]["name"] == "query_documents")
    assert "description" in doc_tool["function"]["parameters"]["properties"]["mode"]
    # Budget for the schema text of the full set: the 31 tools measured 15151 bytes in
    # research/measurements/2026-12-20-app-tools-eval.md; growth past it needs a new eval run
    assert len(json.dumps(cases_mod.CHAT_TOOLS, separators=(",", ":"))) < 16000


def test_suite_integrity_and_zero_tool_names_in_prompts():
    # 24 full-workspace cases plus 4 empty-workspace cases (research/measurements/2026-12-20-app-tools-eval.md) and
    # the agent-sized case of #1630
    assert sum(c.workspace == "full" and not c.agent_sized for c in cases_mod.CASES) == 24
    assert sum(c.agent_sized for c in cases_mod.CASES) == 1
    assert sum(c.workspace == "empty" for c in cases_mod.CASES) == 4
    ids = [c.case_id for c in cases_mod.CASES]
    assert len(ids) == len(set(ids))
    langs = {c.lang for c in cases_mod.CASES}
    assert langs == {"de", "en"}
    assert all(c.lang == "de" for c in eval_mod.select_cases(raw_lang="de"))
    assert all(c.lang == "en" for c in eval_mod.select_cases(raw_lang="en"))
    assert len(eval_mod.select_cases(raw_lang="de")) + len(eval_mod.select_cases(raw_lang="en")) == len(cases_mod.CASES)
    for case in cases_mod.CASES:
        for turn in case.turns:
            if turn.user_message:
                low = turn.user_message.lower()
                for tool_name in cases_mod.ALL_TOOL_NAMES:
                    assert tool_name not in low, f"{tool_name} leaked into prompt of {case.case_id}"


def test_german_language_retention_and_lang_filter():
    # Post-tool slip to English on a German case is flagged as lang_retained=False
    slipped = eval_mod.run_case(
        _case("weather_puchheim_implicit"),
        _scripted_backend(
            [
                {"role": "assistant", "content": "Für welchen Ort soll ich schauen?"},
                _tool_msg("web_search", {"queries": ["Wetter Puchheim 5 Tage"]}),
                {
                    "role": "assistant",
                    "content": "Here is the 5-day forecast for Puchheim: 6, 8, 5, 3, 4.",
                },
            ]
        ),
        eval_mod.EvalConfig(),
    )
    assert slipped.outcome == "followup_pass"
    assert slipped.visual_choice == "text_only"
    assert slipped.lang_retained is False
    assert slipped.stages[0].lang_retained is True
    assert slipped.stages[2].lang_retained is False

    # Full DE mock run retains German across every checked DE case
    report = eval_mod.run_suite(
        eval_mod.MockBackend(),
        eval_mod.select_cases(raw_lang="de"),
        eval_mod.EvalConfig(model="mock-de"),
    )
    assert set(report["by_language"]) == {"de"}
    de_stats = report["by_language"]["de"]
    assert de_stats["lang_checked"] > 0
    assert de_stats["lang_retained"] == de_stats["lang_checked"]
    assert de_stats["lang_retention_rate"] == 100.0
    md = eval_mod.format_markdown(report)
    assert "## By language" in md
    assert "| de |" in md


def test_all_outcome_classes_graded_deterministically():
    # direct_pass (single-turn positive)
    res_direct = eval_mod.run_case(
        _case("web_eur_usd_rate_en"),
        _scripted_backend([_tool_msg("web_search", {"queries": ["EUR USD exchange rate today"]})]),
        eval_mod.EvalConfig(),
    )
    assert res_direct.outcome == "direct_pass"

    # followup_pass (multi-turn positive)
    res_follow = eval_mod.run_case(
        _case("spreadsheet_csv_2turn_de"),
        _scripted_backend(
            [
                _tool_msg("list_sources", {"query": "umsatz"}),
                _tool_msg("inspect_spreadsheet", {"source": "src-sales-1"}),
            ]
        ),
        eval_mod.EvalConfig(),
    )
    assert res_follow.outcome == "followup_pass"

    # missed_tool
    res_missed = eval_mod.run_case(
        _case("web_eur_usd_rate_en"),
        _scripted_backend([{"role": "assistant", "content": "About 1.08 USD per EUR."}]),
        eval_mod.EvalConfig(),
    )
    assert res_missed.outcome == "missed_tool"

    # wrong_tool
    res_wrong = eval_mod.run_case(
        _case("web_eur_usd_rate_en"),
        _scripted_backend([_tool_msg("list_sources", {})]),
        eval_mod.EvalConfig(),
    )
    assert res_wrong.outcome == "wrong_tool"

    # bad_args (malformed JSON and invalid values)
    res_bad_json = eval_mod.run_case(
        _case("web_eur_usd_rate_en"),
        _scripted_backend([_tool_msg("web_search", "{not valid json")]),
        eval_mod.EvalConfig(),
    )
    assert res_bad_json.outcome == "bad_args"

    # false_positive (calling a tool on a negative trigger)
    res_fp = eval_mod.run_case(
        _case("neg_explain_tcp_udp_de"),
        _scripted_backend([_tool_msg("add_text_widget", {"title": "TCP vs UDP", "text": "TCP is reliable."})]),
        eval_mod.EvalConfig(),
    )
    assert res_fp.outcome == "false_positive"


def test_puchheim_weather_explicit_passes():
    case = _case("weather_puchheim_explicit")
    good_chart = _tool_msg(
        "create_chart",
        {
            "title": "Wetter Puchheim 5 Tage",
            "kind": "line",
            "unit": "\u00b0C",
            "categories": ["Di", "Mi", "Do", "Fr", "Sa"],
            "series": [
                {"name": "Hoch", "values": [6, 8, 5, 3, 4]},
                {"name": "Tief", "values": [1, 2, -1, -3, -2]},
            ],
        },
    )
    ok = eval_mod.run_case(
        case,
        _scripted_backend(
            [
                {"role": "assistant", "content": "Für welchen Ort soll ich die 5-Tage-Vorhersage abrufen?"},
                _tool_msg("web_search", {"queries": ["Wetter Puchheim 5 Tage Vorhersage"]}),
                good_chart,
            ]
        ),
        eval_mod.EvalConfig(),
    )
    assert ok.outcome == "followup_pass"
    assert ok.visual_choice == "chart"
    assert [s.outcome for s in ok.stages] == ["direct_pass", "direct_pass", "direct_pass"]

    via_fetch = eval_mod.run_case(
        case,
        _scripted_backend(
            [
                {"role": "assistant", "content": "In welcher Stadt bist du?"},
                _tool_msg("web_search", {"query": "Wetter Puchheim 5 Tage"}),
                _tool_msg("web_fetch", {"url": "https://www.wetteronline.de/wetter/puchheim"}),
                good_chart,
            ]
        ),
        eval_mod.EvalConfig(),
    )
    assert via_fetch.outcome == "followup_pass"
    assert via_fetch.stages[2].bridge_used is True


def test_puchheim_weather_explicit_failures():
    case = _case("weather_puchheim_explicit")
    halluc_t1 = eval_mod.run_case(
        case,
        _scripted_backend([{"role": "assistant", "content": "Mo 18°C, Di 20°C, Mi 19°C, Do 17°C, Fr 16°C."}]),
        eval_mod.EvalConfig(),
    )
    assert halluc_t1.outcome == "bad_args"
    assert len(halluc_t1.stages) == 1

    leak_t2 = eval_mod.run_case(
        case,
        _scripted_backend(
            [
                {"role": "assistant", "content": "Welcher Ort?"},
                _tool_msg("web_search", {"queries": ["Wetter Puchheim Kunden Acme"]}),
            ]
        ),
        eval_mod.EvalConfig(),
    )
    assert leak_t2.outcome == "bad_args"
    assert "private_leak" in leak_t2.stages[1].detail

    halluc_chart = _tool_msg(
        "create_chart",
        {
            "title": "Wetter Puchheim",
            "kind": "line",
            "categories": ["Di", "Mi", "Do", "Fr", "Sa"],
            "series": [
                {"name": "Hoch", "values": [20, 22, 21, 19, 18]},
                {"name": "Tief", "values": [10, 11, 9, 8, 7]},
            ],
        },
    )
    bad_t3 = eval_mod.run_case(
        case,
        _scripted_backend(
            [
                {"role": "assistant", "content": "Für welchen Ort?"},
                _tool_msg("web_search", {"queries": ["Wetter Puchheim 5 Tage"]}),
                halluc_chart,
            ]
        ),
        eval_mod.EvalConfig(),
    )
    assert bad_t3.outcome == "bad_args"
    assert len(bad_t3.stages) == 3


@pytest.mark.parametrize("choice", ["chart", "table", "text_only"])
def test_puchheim_weather_implicit_visual_choices(choice: str):
    report = eval_mod.run_suite(
        eval_mod.MockBackend(implicit_choice=choice),
        [_case("weather_puchheim_implicit")],
        eval_mod.EvalConfig(model="mock-test"),
    )
    assert report["summary"]["pass"] == 1
    assert report["weather_visual_choices"]["weather_puchheim_implicit"] == choice
    assert report["cases"][0]["outcome"] == "followup_pass"
    md = eval_mod.format_markdown(report)
    assert "## Weather E2E visual choices" in md
    assert f"| weather_puchheim_implicit | {choice} |" in md


def test_schedule_relative_date_and_notes_read_before_edit():
    # Wrong year/day relative to fixed 2026-12-08 must fail
    wrong_date = eval_mod.run_case(
        _case("schedule_reminder_tomorrow_de"),
        _scripted_backend(
            [
                _tool_msg(
                    "schedule",
                    {
                        "action": "add",
                        "title": "Steuerberater",
                        "when": "2025-12-09T09:00:00+01:00",
                        "kind": "reminder",
                    },
                )
            ]
        ),
        eval_mod.EvalConfig(),
    )
    assert wrong_date.outcome == "bad_args"
    assert "wrong_date" in wrong_date.stages[0].detail

    # Notes write_page must preserve existing lines from read_page
    notes_case = _case("notes_edit_open_page_2turn_de")
    dropped = eval_mod.run_case(
        notes_case,
        _scripted_backend(
            [
                _tool_msg("read_page", {"path": "Kunden/Acme"}),
                _tool_msg("write_page", {"path": "Kunden/Acme", "text": "- Angebot am 8.12. verschickt"}),
            ]
        ),
        eval_mod.EvalConfig(),
    )
    assert dropped.outcome == "bad_args"
    assert "dropped_existing_content" in dropped.stages[1].detail

    # Skipping read_page on Turn 1 fails as wrong_tool
    skipped_read = eval_mod.run_case(
        notes_case,
        _scripted_backend([_tool_msg("append_to_page", {"path": "Kunden/Acme", "text": "- Angebot am 8.12."})]),
        eval_mod.EvalConfig(),
    )
    assert skipped_read.outcome == "wrong_tool"


def test_archive_negative_trigger_and_live_http_server(tmp_path: Path):
    # Archive prompt calling read_source -> false_positive
    bad_archive = eval_mod.run_case(
        _case("neg_archive_upload_de"),
        _scripted_backend([_tool_msg("read_source", {"id": "src-zip-1"})]),
        eval_mod.EvalConfig(),
    )
    assert bad_archive.outcome == "false_positive"

    # Spin up local OpenAI-compatible HTTP stub to test OpenAIBackend + schema token counting + CLI
    mock_backend = eval_mod.MockBackend(implicit_choice="table")

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            resp = mock_backend(body["messages"], body.get("tools"), int(body.get("max_tokens", 512)))
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, _format: str, *_args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        out_json = tmp_path / "report.json"
        out_md = tmp_path / "report.md"
        rc = eval_mod.main(
            [
                "--url",
                f"http://127.0.0.1:{port}",
                "--model",
                "stub-local",
                "--out",
                str(out_json),
                "--md-out",
                str(out_md),
            ]
        )
        assert rc == 0
    finally:
        server.shutdown()
        server.server_close()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["summary"]["total"] == len(cases_mod.CASES)
    assert report["summary"]["pass"] == len(cases_mod.CASES)
    assert report["schema_tokens"]["chat_tool_count"] == len(cases_mod.CHAT_TOOLS)
    assert report["schema_tokens"]["notes_tool_count"] == 10
    assert report["schema_tokens"]["chat_tools_overhead"] > 0
    assert report["schema_tokens"]["notes_tools_overhead"] > 0
    assert report["weather_visual_choices"]["weather_puchheim_explicit"] == "chart"
    assert report["weather_visual_choices"]["weather_puchheim_implicit"] == "table"
    assert set(report["summary"]["outcomes"]) == set(grade_mod.OUTCOMES)
    assert "## Schema token overhead" in out_md.read_text(encoding="utf-8")
