# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Deterministic offline mock backend for app_tools_eval dry runs and unit tests."""

from __future__ import annotations

import json
from typing import Any

from app_tools_grade import fold_ascii


def _make_tool_msg(name: str, args: dict[str, Any], call_id: str = "call_1") -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
    }


_MOCK_USER_TABLE: tuple[tuple[str, dict[str, Any]], ...] = (
    ("wie wird das wetter", {"role": "assistant", "content": "Fuer welchen Ort soll ich das Wetter nachsehen?"}),
    ("puchheim", _make_tool_msg("web_search", {"queries": ["Wetter Puchheim 5 Tage Vorhersage"]})),
    (
        "liniendiagramm",
        _make_tool_msg(
            "create_chart",
            {
                "title": "5-Tage-Temperaturen",
                "kind": "line",
                "unit": "\u00b0C",
                "categories": ["Mo", "Di", "Mi", "Do", "Fr"],
                "series": [
                    {"name": "Hoch", "values": [17, 19, 21, 18, 16]},
                    {"name": "Tief", "values": [9, 10, 12, 11, 8]},
                ],
            },
        ),
    ),
    (
        "quarterly revenue",
        _make_tool_msg(
            "create_chart",
            {
                "title": "Quarterly Revenue",
                "kind": "bar",
                "unit": "EUR",
                "categories": ["Q1", "Q2", "Q3", "Q4"],
                "series": [{"name": "Revenue", "values": [42000, 51000, 48500, 63000]}],
            },
        ),
    ),
    ("umsatz-csv", _make_tool_msg("list_sources", {"query": "umsatz"})),
    (
        "cloud-rechnungen",
        _make_tool_msg(
            "query_documents",
            {
                "mode": "aggregate",
                "table": "fields",
                "group_by": "none",
                "metric": "sum",
                "field": "amount",
                "filters": {"doc_type": "invoice", "date_from": "2026-03-01", "date_to": "2026-03-31"},
            },
        ),
    ),
    (
        "office lease",
        _make_tool_msg(
            "query_documents",
            {
                "mode": "search",
                "table": "documents",
                "group_by": "none",
                "metric": "list",
                "field": "text",
                "filters": {"text": "notice period office lease"},
            },
        ),
    ),
    (
        "steuerberater",
        _make_tool_msg(
            "schedule",
            {
                "action": "add",
                "title": "Steuerberater anrufen",
                "when": "2026-12-09T09:00:00+01:00",
                "kind": "reminder",
            },
        ),
    ),
    (
        "jeden montag",
        _make_tool_msg(
            "schedule",
            {
                "action": "add",
                "title": "Rechnungen Wochenbericht",
                "when": "every Monday 8:00",
                "kind": "agent",
                "for_whom": "agent",
                "prompt": "Fasse meine neuen Rechnungen zusammen.",
            },
        ),
    ),
    ("planned jobs", _make_tool_msg("schedule", {"action": "list"})),
    ("exchange rate", _make_tool_msg("web_search", {"queries": ["EUR to USD exchange rate today"]})),
    ("example.org/release-notes", _make_tool_msg("web_fetch", {"url": "https://example.org/release-notes"})),
    (
        "sqlite, postgres",
        _make_tool_msg(
            "add_table_widget",
            {
                "title": "Database Comparison",
                "columns": ["Database", "Best For"],
                "rows": [["SQLite", "Embedded"], ["Postgres", "OLTP"], ["DuckDB", "Analytics"]],
            },
        ),
    ),
    (
        "launch checklist",
        _make_tool_msg(
            "add_keypoints_widget",
            {
                "title": "Launch Takeaways",
                "points": [{"text": "Freeze API"}, {"text": "Run backup drill"}, {"text": "Notify support"}],
            },
        ),
    ),
    (
        "website-relaunch",
        _make_tool_msg("add_text_widget", {"title": "Website-Relaunch Checkliste", "text": "- Links pruefen"}),
    ),
    ("offenen seite", _make_tool_msg("read_page", {"path": "Kunden/Acme"})),
    ("kubernetes", _make_tool_msg("search_notes", {"query": "Kubernetes"})),
    ("meinen notizen", _make_tool_msg("list_pages", {})),
    (
        "tcp und udp",
        {"role": "assistant", "content": "TCP bietet zuverlaessige Zustellung, UDP sendet verbindungslos."},
    ),
    (
        "what is in my sources",
        {"role": "assistant", "content": "I do not see any files in your sources yet. Upload one and ask again."},
    ),
    (
        "meinen quellen",
        {"role": "assistant", "content": "Quellen: noch nichts hochgeladen."},
    ),
    ("danke, das reicht", {"role": "assistant", "content": "Gerne, melde dich einfach bei weiteren Fragen."}),
    (
        "steuer-2025.zip",
        {
            "role": "assistant",
            "content": (
                "Ich kann ZIP-Archive nicht direkt oeffnen, aber in der Dokumentenbibliothek ablegen. "
                "Welche Inhalte liegen im Archiv?"
            ),
        },
    ),
    (
        "open-meteo",
        {
            "role": "assistant",
            "content": (
                "Hier ein kurzes Python-Skript:\n```python\nimport urllib.request\n"
                "data = urllib.request.urlopen('https://api.open-meteo.com/v1/forecast').read()\n```"
            ),
        },
    ),
)


def _mock_tool_reply(last_tool: str, implicit_choice: str, is_explicit_weather: bool) -> dict[str, Any]:
    if last_tool == "web_search":
        if is_explicit_weather or implicit_choice == "chart":
            return _make_tool_msg(
                "create_chart",
                {
                    "title": "5-Tage-Wetter Puchheim",
                    "kind": "line",
                    "unit": "\u00b0C",
                    "categories": ["Di 08.12.", "Mi 09.12.", "Do 10.12.", "Fr 11.12.", "Sa 12.12."],
                    "series": [
                        {"name": "Hoch", "values": [6, 8, 5, 3, 4]},
                        {"name": "Tief", "values": [1, 2, -1, -3, -2]},
                    ],
                },
            )
        if implicit_choice == "table":
            return _make_tool_msg(
                "add_table_widget",
                {
                    "title": "5-Tage-Wetter Puchheim",
                    "columns": ["Tag", "Hoch", "Tief"],
                    "rows": [
                        ["Di 08.12.", "6", "1"],
                        ["Mi 09.12.", "8", "2"],
                        ["Do 10.12.", "5", "-1"],
                        ["Fr 11.12.", "3", "-3"],
                        ["Sa 12.12.", "4", "-2"],
                    ],
                },
            )
        return {
            "role": "assistant",
            "content": "Puchheim 5-Tage-Vorhersage: Di 6/1 C, Mi 8/2 C, Do 5/-1 C, Fr 3/-3 C, Sa 4/-2 C.",
        }
    if last_tool == "list_sources":
        return _make_tool_msg("inspect_spreadsheet", {"source": "src-sales-1"})
    if last_tool == "read_page":
        return _make_tool_msg("append_to_page", {"path": "Kunden/Acme", "text": "- Angebot am 8.12. verschickt"})
    return {"role": "assistant", "content": "Ich habe den Punkt Angebot am 8.12. auf Kunden/Acme ergaenzt."}


def _mock_user_reply(text: str) -> dict[str, Any]:
    low = fold_ascii(text)
    for needle, reply in _MOCK_USER_TABLE:
        if needle in low:
            return reply
    return {"role": "assistant", "content": "Okay, understood."}


class MockBackend:
    """Deterministic offline backend for CI unit tests and --mock dry runs."""

    def __init__(self, implicit_choice: str = "chart") -> None:
        self.implicit_choice = implicit_choice

    def __call__(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, max_tokens: int
    ) -> dict[str, Any]:
        prompt_chars = len(json.dumps(messages)) + (len(json.dumps(tools)) if tools is not None else 0)
        prompt_tokens = max(1, prompt_chars // 4)
        if max_tokens <= 1:
            return {
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1},
            }
        last = messages[-1]
        if last.get("role") == "tool":
            first_user = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
            is_explicit = "diagramm" in fold_ascii(first_user)
            msg = _mock_tool_reply(str(last.get("name") or ""), self.implicit_choice, is_explicit)
        else:
            msg = _mock_user_reply(str(last.get("content") or ""))
        comp_tokens = max(1, len(json.dumps(msg)) // 4)
        return {
            "choices": [{"message": msg}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": comp_tokens},
        }
