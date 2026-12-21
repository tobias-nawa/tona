# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for the context checks of the tona-app tool-calling eval (#1630)."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

BENCH_AGENT = str(Path(__file__).resolve().parents[2] / "bench" / "agent")
if BENCH_AGENT not in sys.path:
    sys.path.insert(0, BENCH_AGENT)

import app_tools_cases as cases_mod  # noqa: E402
import app_tools_eval as eval_mod  # noqa: E402
import app_tools_schemas as schemas_mod  # noqa: E402


def _case(case_id: str) -> cases_mod.EvalCase:
    return next(c for c in cases_mod.CASES if c.case_id == case_id)


def test_ctx_error_names_both_numbers():
    # #1630: a 16 GB card planned 3930 tokens for a run that asked for 262144
    assert eval_mod.ctx_error(65536, 65536) == ""
    assert eval_mod.ctx_error(131072, 65536) == ""
    msg = eval_mod.ctx_error(3930, 65536)
    assert "3930" in msg and "65536" in msg


def _health_server(n_ctx: int) -> tuple[ThreadingHTTPServer, str]:
    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/health":
                self.send_response(404)
                self.end_headers()
                return
            raw = json.dumps({"status": "ok", "state": "loaded", "n_ctx": n_ctx}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, _format: str, *_args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_server_ctx_reads_health_and_main_fails_below_expected(capsys: pytest.CaptureFixture[str]):
    server, url = _health_server(3930)
    try:
        assert eval_mod.server_ctx(url) == 3930
        assert eval_mod.main(["--url", url, "--expect-ctx", "65536"]) == 1
    finally:
        server.shutdown()
        server.server_close()
    assert "3930" in capsys.readouterr().err


def test_agent_sized_case_is_as_long_as_a_coding_agent_request():
    case = _case("schedule_reminder_tomorrow_de_agent_sized")
    assert case.agent_sized and case.category == "agent_sized"
    # Same estimate as the mock backend (4 characters per token), which is generous: the Inkling 2 Mini tokenizer
    # counts 13588 tokens for these 34k characters (see agent_system)
    chars = len(json.dumps(schemas_mod.agent_system())) + len(json.dumps(cases_mod.CHAT_TOOLS))
    assert chars // 4 >= eval_mod.AGENT_MIN_TOKENS
    assert schemas_mod.agent_system().startswith(cases_mod.chat_system())


def test_agent_size_error_flags_a_short_request():
    short = {"cases": [{"case_id": "schedule_reminder_tomorrow_de_agent_sized", "prompt_tokens": 7195}]}
    ok = {"cases": [{"case_id": "schedule_reminder_tomorrow_de_agent_sized", "prompt_tokens": 13588}]}
    assert "schedule_reminder_tomorrow_de_agent_sized" in eval_mod.agent_size_error(short)
    assert eval_mod.agent_size_error(ok) == ""
