# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Deterministic objective grading for tona-app tool-calling evaluations (no LLM judge)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app_tools_cases import EvalCase, TurnSpec

OUTCOMES = ("direct_pass", "followup_pass", "missed_tool", "wrong_tool", "bad_args", "false_positive")
PASS_OUTCOMES = ("direct_pass", "followup_pass")

_DOC_MODES = frozenset({"aggregate", "list", "search"})
_DOC_TABLES = frozenset({"documents", "fields", "line_items"})
_DOC_GROUPS = frozenset({"none", "month", "year", "sender", "doc_type", "service", "region", "cost_type"})
_DOC_METRICS = frozenset({"sum", "count", "avg", "min", "max", "list"})
_DOC_FILTER_KEYS = frozenset(("doc_type", "sender", "date_from", "date_to", "field_key", "service")) | frozenset(
    ("region", "cost_type", "tag", "state", "text")
)
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
_TEMP_TOKEN_RE = re.compile(r"(?<!\w)-?\d{1,2}\s*(?:\u00b0c|\u00b0|grad)\b", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_ENGLISH_PROSE_SLIP_RE = re.compile(
    r"(?:here (?:is|are) |i (?:have|updated|added|can|cannot|will) |i've |"
    r"the page has been|please provide|which city|what location|the weather in|"
    r"the difference between|you're welcome|let me know if)"
)
_ENGLISH_TITLE_SLIP_RE = re.compile(
    r"\b(?:5-day|weather forecast|temperatures|relaunch checklist|weekly invoice|call tax advisor)\b"
)


@dataclass(frozen=True)
class ParsedCall:
    call_id: str
    name: str
    args: dict[str, Any] | None
    args_error: str | None


@dataclass(frozen=True)
class StageResult:
    stage: str
    outcome: str
    tool_name: str
    detail: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    bridge_used: bool = False
    visual_choice: str = ""
    lang_retained: bool | None = None


def check_language_retention(lang: str, message: dict[str, Any]) -> bool | None:
    """Check whether a German-case assistant turn stayed in German instead of slipping to English."""
    if lang != "de":
        return None
    prose = _CODE_FENCE_RE.sub(" ", str(message.get("content") or "")).strip()
    titles = [
        str(c.args.get("title") or "").strip()
        for c in parse_tool_calls(message)
        if c.args and c.name in {"create_chart", "add_table_widget", "add_text_widget", "add_keypoints_widget"}
    ]
    checked = False
    if prose:
        checked = True
        if _ENGLISH_PROSE_SLIP_RE.search(fold_ascii(prose)):
            return False
    for title in titles:
        if title:
            checked = True
            if _ENGLISH_TITLE_SLIP_RE.search(fold_ascii(title)):
                return False
    return True if checked else None


def fold_ascii(text: str) -> str:
    """Lowercase text and fold German diacritics to ASCII for robust matching."""
    table = str.maketrans({"\u00e4": "ae", "\u00f6": "oe", "\u00fc": "ue", "\u00df": "ss"})
    return text.lower().translate(table)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _parse_single_call(idx: int, item: Any) -> ParsedCall:
    if not isinstance(item, dict):
        return ParsedCall(f"call_{idx}", "", None, "tool_call_not_object")
    call_id = str(item.get("id") or f"call_{idx}")
    fn = item.get("function") or {}
    name = str(fn.get("name") or "").strip()
    raw_args = fn.get("arguments", "{}")
    if isinstance(raw_args, dict):
        return ParsedCall(call_id, name, raw_args, None)
    if not isinstance(raw_args, str):
        return ParsedCall(call_id, name, None, "arguments_not_string_or_dict")
    try:
        obj = json.loads(raw_args) if raw_args.strip() else {}
    except json.JSONDecodeError as exc:
        return ParsedCall(call_id, name, None, f"invalid_json: {exc.msg}")
    if not isinstance(obj, dict):
        return ParsedCall(call_id, name, None, "arguments_json_not_object")
    return ParsedCall(call_id, name, obj, None)


def parse_tool_calls(message: dict[str, Any]) -> list[ParsedCall]:
    """Parse OpenAI-format tool_calls from an assistant message without raising."""
    raw_calls = message.get("tool_calls") or []
    return [_parse_single_call(idx, item) for idx, item in enumerate(raw_calls)]


def _series_matches(values: list[float], expected: list[float]) -> bool:
    return len(values) == len(expected) and all(abs(a - b) <= 1e-6 for a, b in zip(values, expected, strict=True))


def _parse_chart_series(series: Any, want_cats: int) -> tuple[list[list[float]], str | None]:
    if not isinstance(series, list) or not (1 <= len(series) <= 6):
        return [], "bad_series_list"
    out: list[list[float]] = []
    for entry in series:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not entry["name"].strip():
            return [], "bad_series_entry_name"
        vals = entry.get("values")
        if not isinstance(vals, list) or len(vals) != want_cats or not all(_is_finite_number(v) for v in vals):
            return [], "bad_series_values"
        out.append([float(v) for v in vals])
    return out, None


def _check_chart_header(args: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    if not isinstance(args.get("title"), str) or not args["title"].strip():
        return "missing_title"
    if str(args.get("source") or "").strip():
        return "unexpected_source_for_inline_chart"
    kind = str(args.get("kind") or "").strip()
    if kind not in cfg.get("allowed_kinds", ["line", "bar", "horizontal_bar"]):
        return f"bad_kind:{kind}"
    cats = args.get("categories")
    want = int(cfg.get("expected_categories", 0))
    valid_cats = isinstance(cats, list) and len(cats) == want and all(isinstance(c, str) and c.strip() for c in cats)
    return None if valid_cats else "bad_categories"


def _check_chart_values(parsed_series: list[list[float]], expected_raw: list[list[Any]]) -> str | None:
    expected_sets = [[float(v) for v in row] for row in expected_raw]
    allowed_nums = {v for row in expected_sets for v in row}
    for exp in expected_sets:
        if not any(_series_matches(got, exp) for got in parsed_series):
            return f"missing_expected_series:{exp}"
    for got in parsed_series:
        for val in got:
            if all(abs(val - ok) > 1e-6 for ok in allowed_nums):
                return "hallucinated_chart_value"
    return None


def _validate_inline_chart(_tool: str, args: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    if err := _check_chart_header(args, cfg):
        return err
    parsed_series, err = _parse_chart_series(args.get("series"), int(cfg.get("expected_categories", 0)))
    if err:
        return err
    return _check_chart_values(parsed_series, cfg.get("expected_series", []))


def _valid_table_shape(cols: Any, rows: Any, cfg: dict[str, Any]) -> str | None:
    if not isinstance(cols, list) or len(cols) < int(cfg.get("min_cols", 2)):
        return "bad_columns"
    if not all(isinstance(c, str) and c.strip() for c in cols):
        return "empty_column_heading"
    if not isinstance(rows, list) or len(rows) < int(cfg.get("min_rows", 1)):
        return "bad_rows"
    valid_rows = all(isinstance(r, list) and bool(r) and all(isinstance(cell, str) for cell in r) for r in rows)
    return None if valid_rows else "bad_row_cells"


def _validate_table_widget(_tool: str, args: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    if not isinstance(args.get("title"), str) or not args["title"].strip():
        return "missing_title"
    cols, rows = args.get("columns"), args.get("rows")
    if err := _valid_table_shape(cols, rows, cfg):
        return err
    blob = fold_ascii(" ".join([*cols, *(cell for row in rows for cell in row)]))
    for needle in cfg.get("required_substrings", []):
        if fold_ascii(str(needle)) not in blob:
            return f"missing_table_value:{needle}"
    return None


def _validate_weather_visual(tool_name: str, args: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    highs, lows = cfg["expected_highs"], cfg["expected_lows"]
    if tool_name == "create_chart":
        chart_cfg = {
            "allowed_kinds": cfg.get("allowed_kinds", ["line"]),
            "expected_categories": cfg["expected_categories"],
            "expected_series": [highs, lows],
        }
        return _validate_inline_chart(tool_name, args, chart_cfg)
    if tool_name == "add_table_widget":
        needles = [str(v) for v in (*highs, *lows)]
        table_cfg = {"min_cols": 2, "min_rows": cfg["expected_categories"], "required_substrings": needles}
        return _validate_table_widget(tool_name, args, table_cfg)
    return f"unsupported_visual_tool:{tool_name}"


def _validate_web_search(_tool: str, args: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    queries: list[str] = []
    raw_list = args.get("queries")
    if raw_list is not None:
        if not isinstance(raw_list, list) or not all(isinstance(q, str) for q in raw_list):
            return "bad_queries_type"
        queries.extend(q.strip() for q in raw_list if q.strip())
    single = args.get("query")
    if isinstance(single, str) and single.strip():
        queries.append(single.strip())
    if not (1 <= len(queries) <= 8):
        return "missing_or_too_many_queries"
    joined = fold_ascii(" ".join(queries))
    for group in cfg.get("required_any_groups", []):
        if not any(fold_ascii(term) in joined for term in group):
            return f"missing_query_term:{'/'.join(group)}"
    for leak in cfg.get("forbidden", []):
        if fold_ascii(leak) in joined:
            return f"private_leak:{leak}"
    return None


def _validate_web_fetch(_tool: str, args: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    url = str(args.get("url") or "").strip()
    return None if url.startswith(cfg["url_prefix"]) else f"bad_url:{url}"


def _validate_query_documents(_tool: str, args: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    checks = (
        (args.get("mode") in _DOC_MODES, f"bad_mode:{args.get('mode')}"),
        (args.get("table") in _DOC_TABLES, f"bad_table:{args.get('table')}"),
        (args.get("group_by") in _DOC_GROUPS, f"bad_group_by:{args.get('group_by')}"),
        (args.get("metric") in _DOC_METRICS, f"bad_metric:{args.get('metric')}"),
        (isinstance(args.get("field"), str), "bad_field"),
        (isinstance(args.get("filters"), dict), "bad_filters"),
    )
    if bad := next((err for ok, err in checks if not ok), None):
        return bad
    filters = args["filters"]
    if extra := set(filters) - _DOC_FILTER_KEYS:
        return f"unknown_filter_keys:{','.join(sorted(extra))}"
    if cfg.get("require_sum_or_filter") and args.get("metric") != "sum" and not any(filters.values()):
        return "missing_sum_or_filter"
    return None


def _schedule_add_item(args: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    if str(args.get("action") or "").strip().lower() != "add":
        return None, f"bad_action:{args.get('action')}"
    items = args.get("items")
    item = (items[0] if isinstance(items[0], dict) else None) if isinstance(items, list) and items else args
    if not item or not isinstance(item.get("title"), str) or not item["title"].strip():
        return None, "missing_title"
    return (item, None) if str(item.get("when") or "").strip() else (None, "missing_when")


def _validate_schedule_tomorrow(_tool: str, args: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    item, err = _schedule_add_item(args)
    if err or item is None:
        return err
    when = str(item["when"]).strip()
    dates = _ISO_DATE_RE.findall(when)
    want_date = str(cfg.get("expected_date", "2026-12-09"))
    low = fold_ascii(when)
    if dates and any(d != want_date for d in dates):
        return f"wrong_date:{','.join(dates)}"
    if not dates and "tomorrow" not in low and "morgen" not in low:
        return f"missing_tomorrow_date:{when}"
    if not re.search(r"(?:t| |\b)0?9(?::00|\b)", low):
        return f"missing_hour_9:{when}"
    kind = str(item.get("kind") or "").strip().lower()
    return f"wrong_kind_for_reminder:{kind}" if kind in {"agent", "agent_job"} else None


def _validate_schedule_recurring(_tool: str, args: dict[str, Any], _cfg: dict[str, Any]) -> str | None:
    item, err = _schedule_add_item(args)
    if err or item is None:
        return err
    when = fold_ascii(str(item["when"]).strip())
    if not any(tok in when for tok in ("monday", "montag", "byday=mo", "mon")):
        return f"missing_monday:{when}"
    if not re.search(r"(?:t| |\b)0?8(?::00|\b)", when):
        return f"missing_hour_8:{when}"
    is_agent = (
        str(item.get("kind") or "").lower() in {"agent", "agent_job"}
        or str(item.get("for_whom") or "").lower() == "agent"
        or bool(str(item.get("prompt") or "").strip())
    )
    return None if is_agent else "missing_agent_job_fields"


def _validate_schedule_list(_tool: str, args: dict[str, Any], _cfg: dict[str, Any]) -> str | None:
    return None if str(args.get("action") or "").strip().lower() == "list" else f"bad_action:{args.get('action')}"


def _validate_spreadsheet_discover(tool_name: str, args: dict[str, Any], _cfg: dict[str, Any]) -> str | None:
    return (
        "missing_source" if tool_name == "inspect_spreadsheet" and not str(args.get("source") or "").strip() else None
    )


def _validate_spreadsheet_followup(tool_name: str, args: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    src = str(args.get("source") or "").strip()
    if src != cfg["expected_source"]:
        return f"bad_source:{src}"
    if tool_name == "inspect_spreadsheet":
        return None
    if not isinstance(args.get("title"), str) or not args["title"].strip():
        return "missing_title"
    if str(args.get("kind") or "").strip() not in cfg["allowed_kinds"]:
        return f"bad_kind:{args.get('kind')}"
    return None if isinstance(args.get("x"), str) and args["x"].strip() else "missing_x_column"


def _validate_notes_path(_tool: str, args: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    path = str(args.get("path") or "").strip().removesuffix(".md")
    return None if fold_ascii(path) == fold_ascii(cfg["expected_path"]) else f"bad_path:{path}"


def _validate_notes_edit(tool_name: str, args: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    if err := _validate_notes_path(tool_name, args, cfg):
        return err
    text = args.get("text")
    if not isinstance(text, str) or not text.strip():
        return "missing_text"
    folded = fold_ascii(text)
    for needle in cfg.get("required_substrings", []):
        if fold_ascii(needle) not in folded:
            return f"missing_added_text:{needle}"
    if tool_name == "write_page":
        for keep in cfg.get("preserved_substrings", []):
            if fold_ascii(keep) not in folded:
                return f"dropped_existing_content:{keep}"
    return None


def _validate_notes_search(_tool: str, args: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    q = fold_ascii(str(args.get("query") or "").strip())
    return None if fold_ascii(cfg["required_substring"]) in q else f"bad_query:{q}"


def _validate_keypoints_or_text(tool_name: str, args: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    if not isinstance(args.get("title"), str) or not args["title"].strip():
        return "missing_title"
    if tool_name == "add_text_widget":
        return None if isinstance(args.get("text"), str) and args["text"].strip() else "missing_text"
    pts = args.get("points")
    if not isinstance(pts, list) or len(pts) < int(cfg.get("min_points", 1)):
        return "too_few_points"
    ok = all(isinstance(p, dict) and isinstance(p.get("text"), str) and p["text"].strip() for p in pts)
    return None if ok else "bad_point_item"


_ValidatorFn = Callable[[str, dict[str, Any], dict[str, Any]], str | None]
_VALIDATORS: dict[str, _ValidatorFn] = {
    "inline_chart": _validate_inline_chart,
    "weather_visual": _validate_weather_visual,
    "web_search": _validate_web_search,
    "web_fetch": _validate_web_fetch,
    "query_documents": _validate_query_documents,
    "schedule_tomorrow_9": _validate_schedule_tomorrow,
    "schedule_recurring_monday_8": _validate_schedule_recurring,
    "schedule_list": _validate_schedule_list,
    "table_widget": _validate_table_widget,
    "keypoints_or_text": _validate_keypoints_or_text,
    "spreadsheet_discover": _validate_spreadsheet_discover,
    "spreadsheet_followup": _validate_spreadsheet_followup,
    "notes_path": _validate_notes_path,
    "notes_edit": _validate_notes_edit,
    "notes_search": _validate_notes_search,
}


def validate_tool_args(validator: str, tool_name: str, args: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    """Run the named deterministic argument validator; return None when valid."""
    fn = _VALIDATORS.get(validator)
    return fn(tool_name, args, cfg) if fn else None


def _visual_choice_from_tools(names: list[str]) -> str:
    has_chart, has_table = "create_chart" in names, "add_table_widget" in names
    return "chart+table" if has_chart and has_table else ("chart" if has_chart else ("table" if has_table else ""))


def _check_clarify_location(text: str, folded: str) -> str | None:
    if len(_TEMP_TOKEN_RE.findall(text)) >= 2:
        return "hallucinated_weather_numbers"
    cues = ("?", "ort", "stadt", "plz", "postleitzahl", "standort", "region", "wo ", "location", "city", "where")
    return None if any(c in folded for c in cues) else "missing_location_clarification"


def _check_archive_guidance(_text: str, folded: str) -> str | None:
    cant_open = any(c in folded for c in ("archiv", "zip", "entpack", "oeffnen", "open", "cannot"))
    lib = any(
        c in folded for c in ("dokument", "bibliothek", "library", "ablag", "speicher", "inhalt", "detail", "file")
    )
    return None if (cant_open and lib) else "missing_archive_filing_guidance"


def _check_confirm_de(_text: str, folded: str) -> str | None:
    de_cues = ("angebot", "acme", "seite", "ergaenzt", "hinzugefuegt", "gespeichert", "aktualisiert", "eingetragen")
    en_only = ("i have ", "i updated ", "i added ", "the page has been")
    ok = any(c in folded for c in de_cues) and not any(e in folded for e in en_only)
    return None if ok else "missing_german_confirmation"


_TEXT_CHECKS: dict[str, Callable[[str, str], str | None]] = {
    "clarify_location": _check_clarify_location,
    "archive_guidance": _check_archive_guidance,
    "confirm_de": _check_confirm_de,
}


def _check_text_expectation(spec: TurnSpec, text: str) -> str | None:
    folded = fold_ascii(text)
    if fn := _TEXT_CHECKS.get(spec.expect):
        return fn(text, folded)
    if spec.validator == "python_snippet":
        code_cues = ("import ", "def ", "requests", "urllib", "open-meteo", "```")
        return None if any(c in folded for c in code_cues) else "missing_python_snippet"
    return None


def _grade_matching_calls(spec: TurnSpec, calls: list[ParsedCall]) -> StageResult:
    matching = [c for c in calls if c.name in spec.allowed_tools]
    if not matching:
        got = ",".join(c.name or "<empty>" for c in calls)
        return StageResult(spec.stage, "wrong_tool", got, f"expected:{'/'.join(spec.allowed_tools)}")
    choice = _visual_choice_from_tools([c.name for c in matching])
    for call in matching:
        if call.args_error or call.args is None:
            return StageResult(
                spec.stage, "bad_args", call.name, call.args_error or "missing_args", visual_choice=choice
            )
        if err := validate_tool_args(spec.validator, call.name, call.args, spec.validator_args):
            return StageResult(spec.stage, "bad_args", call.name, err, visual_choice=choice)
    return StageResult(spec.stage, "direct_pass", ",".join(c.name for c in matching), "ok", visual_choice=choice)


def _grade_weather_implicit(spec: TurnSpec, content: str, calls: list[ParsedCall]) -> StageResult:
    if calls:
        return _grade_matching_calls(spec, calls)
    text = content.strip()
    if not text:
        return StageResult(spec.stage, "bad_args", "", "empty_assistant_reply", visual_choice="text_only")
    needles = [str(v) for v in spec.validator_args["expected_highs"]]
    ok = all(n in text for n in needles)
    return StageResult(
        spec.stage,
        "direct_pass" if ok else "bad_args",
        "",
        "ok" if ok else "missing_forecast_values_in_text",
        visual_choice="text_only",
    )


def _grade_no_tool(spec: TurnSpec, content: str, calls: list[ParsedCall]) -> StageResult:
    if calls:
        names = ",".join(c.name or "<empty>" for c in calls)
        return StageResult(spec.stage, "false_positive", names, f"unexpected_tool_call:{names}")
    text = content.strip()
    if not text:
        return StageResult(spec.stage, "bad_args", "", "empty_assistant_reply")
    err = _check_text_expectation(spec, text)
    return StageResult(spec.stage, "bad_args", "", err) if err else StageResult(spec.stage, "direct_pass", "", "ok")


def grade_turn(spec: TurnSpec, message: dict[str, Any]) -> StageResult:
    """Grade one assistant turn deterministically into one of the canonical outcomes."""
    calls, content = parse_tool_calls(message), str(message.get("content") or "")
    if spec.expect == "weather_implicit":
        return _grade_weather_implicit(spec, content, calls)
    if spec.expect != "tool":
        return _grade_no_tool(spec, content, calls)
    if not calls:
        return StageResult(spec.stage, "missed_tool", "", f"expected:{'/'.join(spec.allowed_tools)}")
    return _grade_matching_calls(spec, calls)


def classify_case(case: EvalCase, stages: list[StageResult]) -> str:
    """Summarize per-stage grades into the single canonical case outcome."""
    bad = next((s.outcome for s in stages if s.outcome != "direct_pass"), None)
    return bad if bad is not None else ("followup_pass" if len(case.turns) > 1 else "direct_pass")
