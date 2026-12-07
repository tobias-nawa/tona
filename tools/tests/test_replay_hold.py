# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/replay_hold.py against a local stub HTTP server and fake hwmon."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import replay_hold as rh


def start_server(status_seq: list[int]):
    idx = {"i": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            data = json.dumps({"recent": [{"id": 1}, {"id": 2}], "engine": {"clock_hold": True}}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            _ = self.rfile.read(int(self.headers["content-length"]))
            code = status_seq[idx["i"]] if idx["i"] < len(status_seq) else 200
            idx["i"] += 1
            body = b'data: {"type": "content_block_delta", "delta": {"text": "hi"}}\n\n'
            self.send_response(code)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, t


def write_dumps(d: Path) -> None:
    for name in ("20:00:00-0001.json", "20:00:01-0002.json", "20:00:02-0003.json"):
        (d / name).write_text(json.dumps({"model": "local", "max_tokens": 64, "messages": []}))


def test_arrival_seconds_and_power_summary():
    assert rh.arrival_seconds(Path("20:01:05-0001.json")) == 20 * 3600 + 65
    rows = [(10.0, 20.0, 1000.0), (10.5, 100.0, 2500.0), (11.5, 30.0, 1000.0)]
    results = [{"sent": 0.2, "end": 10.8}]
    ps = rh.power_summary(rows, results, t_start=10.0)
    assert ps["wall_s"] == pytest.approx(1.5)
    assert ps["busy_w_mean"] == pytest.approx(100.0)
    assert ps["idle_w_mean"] == pytest.approx(25.0) and ps["idle_samples"] == 2


def _setup_replay_env(tmp_path, monkeypatch):
    dumps, hwmon = tmp_path / "dumps", tmp_path / "hwmon"
    dumps.mkdir()
    hwmon.mkdir()
    write_dumps(dumps)
    (hwmon / "power1_average").write_text("45000000\n")
    (hwmon / "freq1_input").write_text("2100000000\n")
    real_sleep = rh.time.sleep
    monkeypatch.setattr(rh.time, "sleep", lambda sec: real_sleep(0.01 if sec > 0 else 0))
    return dumps, hwmon


def test_replay_hold_main_success(tmp_path, monkeypatch):
    dumps, hwmon = _setup_replay_env(tmp_path, monkeypatch)
    srv, th = start_server([200, 200, 200])
    try:
        out_json = tmp_path / "out.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "replay_hold.py",
                str(dumps),
                "0",
                "2",
                "--port",
                str(srv.server_port),
                "--out",
                str(out_json),
                "--hwmon",
                str(hwmon),
            ],
        )
        rh.main()
        res = json.loads(out_json.read_text())
        assert len(res["requests"]) == 2 and res["clock_hold"] is True and res["energy_j"] > 0
        assert all("ttft_s" in r and "end" not in r for r in res["requests"])
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)


def test_replay_hold_main_errors(tmp_path, monkeypatch):
    dumps, hwmon = _setup_replay_env(tmp_path, monkeypatch)
    for statuses, msg in (([503], "not ready"), ([200, 200, 500], "replayed request failed")):
        srv, th = start_server(statuses)
        try:
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "replay_hold.py",
                    str(dumps),
                    "0",
                    "2",
                    "--port",
                    str(srv.server_port),
                    "--out",
                    str(tmp_path / "x.json"),
                    "--hwmon",
                    str(hwmon),
                ],
            )
            with pytest.raises(SystemExit, match=msg):
                rh.main()
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)
