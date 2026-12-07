# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for tools/server_smoke.py against a local stub HTTP server (no network, no GPU)."""

from __future__ import annotations

import json
import runpy
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from conftest import ROOT


class _StubHandler(BaseHTTPRequestHandler):
    fail_tool = False

    def log_message(self, fmt, *args):
        return

    def _send_json(self, obj: dict):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_sse(self, events: list[dict], done: bool = False):
        lines = [f"data: {json.dumps(e)}\n\n" for e in events]
        if done:
            lines.append("data: [DONE]\n\n")
        data = "".join(lines).encode()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        stream = body.get("stream", False)
        if self.path == "/v1/messages":
            self._anthropic(body["messages"], stream)
        else:
            self._openai(body["messages"], stream)

    def _anthropic(self, msgs, stream):
        has_result = len(msgs) > 1
        if not has_result and self.fail_tool:
            if stream:
                self._send_sse(
                    [
                        {"type": "content_block_start", "content_block": {"type": "text", "text": ""}},
                        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
                    ]
                )
            else:
                self._send_json({"content": [{"type": "text", "text": "no tool"}], "stop_reason": "end_turn"})
            return
        if not has_result:
            if stream:
                self._send_sse(
                    [
                        {"type": "content_block_start", "content_block": {"type": "thinking", "thinking": ""}},
                        {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "check"}},
                        {
                            "type": "content_block_start",
                            "content_block": {"type": "tool_use", "id": "tu_1", "name": "read_file"},
                        },
                        {
                            "type": "content_block_delta",
                            "delta": {"type": "input_json_delta", "partial_json": '{"path": "/etc/hostname"}'},
                        },
                        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
                    ]
                )
            else:
                self._send_json(
                    {
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "tu_1",
                                "name": "read_file",
                                "input": {"path": "/etc/hostname"},
                            }
                        ],
                        "stop_reason": "tool_use",
                    }
                )
            return
        if stream:
            self._send_sse(
                [
                    {"type": "content_block_start", "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Host is build-box-17."}},
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
                ]
            )
        else:
            self._send_json({"content": [{"type": "text", "text": "Host is build-box-17."}], "stop_reason": "end_turn"})

    def _openai(self, msgs, stream):
        has_result = len(msgs) > 1
        if not has_result and self.fail_tool:
            if stream:
                self._send_sse([{"choices": [{"delta": {"content": "no tool"}, "finish_reason": "stop"}]}], done=True)
            else:
                self._send_json(
                    {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "no tool"}}]}
                )
            return
        call = {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'},
        }
        if not has_result:
            if stream:
                self._send_sse(
                    [{"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}], done=True
                )
            else:
                self._send_json(
                    {
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                            }
                        ]
                    }
                )
            return
        if stream:
            self._send_sse(
                [{"choices": [{"delta": {"content": "Host is build-box-17."}, "finish_reason": "stop"}]}], done=True
            )
        else:
            self._send_json(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Host is build-box-17."},
                        }
                    ]
                }
            )


def start_stub(fail_tool: bool = False):
    handler = type("Handler", (_StubHandler,), {"fail_tool": fail_tool})
    srv = HTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, t


def test_server_smoke_passes_all_four_rounds(monkeypatch, capsys):
    srv, thread = start_stub(fail_tool=False)
    try:
        monkeypatch.setattr(sys, "argv", ["server_smoke.py", f"http://127.0.0.1:{srv.server_port}"])
        with pytest.raises(SystemExit) as exc:
            runpy.run_path(str(ROOT / "tools/server_smoke.py"), run_name="__main__")
        assert exc.value.code == 0
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2)
    out = capsys.readouterr().out
    assert "all ok" in out and "FAIL" not in out


def test_server_smoke_reports_failures_when_no_tool_call(monkeypatch, capsys):
    srv, thread = start_stub(fail_tool=True)
    try:
        monkeypatch.setattr(sys, "argv", ["server_smoke.py", f"http://127.0.0.1:{srv.server_port}"])
        with pytest.raises(SystemExit) as exc:
            runpy.run_path(str(ROOT / "tools/server_smoke.py"), run_name="__main__")
        assert exc.value.code == 1
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2)
    out = capsys.readouterr().out
    assert "4 failures" in out
