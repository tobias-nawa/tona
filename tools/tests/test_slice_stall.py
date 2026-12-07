# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/slice_stall.py streaming, solo, concurrent, and CLI paths."""

from __future__ import annotations

import http.server
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("slice_stall", ROOT / "scripts" / "slice_stall.py")
assert SPEC and SPEC.loader
ss = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ss)


def _start_sse_server() -> tuple[http.server.ThreadingHTTPServer, threading.Thread]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            max_tok = int(body.get("max_tokens", 1))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            start = {"type": "message_start", "message": {"usage": {"input_tokens": 128}}}
            self.wfile.write(f"data: {json.dumps(start)}\n\n".encode())
            self.wfile.flush()
            n_emit = 25 if max_tok >= 1000 else min(max_tok, 3)
            for i in range(n_emit):
                delta = {"type": "content_block_delta", "delta": {"text": f"t{i} "}}
                self.wfile.write(f"data: {json.dumps(delta)}\n\n".encode())
                self.wfile.flush()
                if max_tok >= 1000:
                    time.sleep(0.002)

        def log_message(self, *_args: object) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, t


def test_long_prompt_and_percentile(tmp_path: Path, monkeypatch) -> None:
    sample = tmp_path / "corpus.txt"
    sample.write_text("line1\nline2\n", encoding="utf-8")
    monkeypatch.setattr(ss, "LONG", str(sample))
    p = ss.long_prompt(30, "salt0")
    assert p.startswith("[salt0]\n") and "Answer with the number" in p
    assert ss.percentile([0.1, 0.5, 0.2, 0.9], 0.95) == 0.9
    assert ss.percentile([0.4], 0.5) == 0.4


def test_solo_concurrent_and_cli(tmp_path: Path, monkeypatch) -> None:
    sample = tmp_path / "corpus.txt"
    sample.write_text("alpha beta gamma delta\n", encoding="utf-8")
    monkeypatch.setattr(ss, "LONG", str(sample))
    srv, _t = _start_sse_server()
    try:
        port = srv.server_port
        solo = ss.one_solo_round(port, 40, "s1")
        assert solo["mode"] == "solo" and solo["b_in_tokens"] == 128 and solo["b_prefill_tok_s"] > 0

        conc = ss.one_round(port, 40, "s2", 0.01)
        assert conc["mode"] == "concurrent" and conc["b_in_tokens"] == 128
        assert conc["a_tokens_total"] >= 20 and conc["c_ttft_s"] is not None

        out_file = tmp_path / "out.jsonl"
        monkeypatch.setattr(
            sys,
            "argv",
            ["slice_stall.py", str(port), "--rounds", "1", "--long-chars", "40", "--solo", "--out", str(out_file)],
        )
        assert ss.main() == 0
        rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1 and rows[0]["mode"] == "solo"

        monkeypatch.setattr(
            sys, "argv", ["slice_stall.py", str(port), "--rounds", "1", "--long-chars", "40", "--c-delay", "0.005"]
        )
        assert ss.main() == 0
    finally:
        srv.shutdown()
        srv.server_close()
