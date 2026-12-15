# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/verify_agent_health.py loop, premature-stall, and cache-parity checks."""

from __future__ import annotations

import http.server
import importlib.util
import io
import json
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("verify_agent_health", ROOT / "scripts" / "verify_agent_health.py")
assert SPEC and SPEC.loader
vah = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vah)


def test_find_ngram_loop_detects_repetition() -> None:
    chunk = "the ring buffer evicts the oldest sequence page whenever free VRAM drops below reserve threshold now "
    assert vah.find_ngram_loop(chunk * 3, n=16, min_repeats=4) is None
    hit = vah.find_ngram_loop(chunk * 4, n=16, min_repeats=4)
    assert hit is not None
    phrase, count = hit
    assert count == 4
    assert "ring buffer" in phrase


def test_find_ngram_loop_passes_varied_prose() -> None:
    prose = " ".join(f"section {i} explains cache slot {i * 7} with eviction order {i + 3}." for i in range(60))
    assert vah.find_ngram_loop(prose) is None
    assert vah.check_non_empty_long(prose) is None


def test_find_ngram_loop_ignores_ascii_borders() -> None:
    diagram = (
        "Ring buffer layout:\n"
        + ("─" * 40 + "\n") * 5
        + ("=" * 40 + "\n") * 5
        + ("+---" * 12 + "+\n") * 5
        + "Each page maps a contiguous slice of positions cleanly."
    )
    assert vah.find_ngram_loop(diagram) is None
    assert vah.check_non_empty_long(diagram) is None


def test_check_non_empty_long_rejects_short_or_empty() -> None:
    assert vah.check_non_empty_long("") is not None
    assert vah.check_non_empty_long("   short reply   ") is not None


def test_premature_stall_detection() -> None:
    assert vah.is_premature_stall("I will now edit src/math_utils.py to fix clamp_ratio.", "stop", 0) is not None
    assert vah.is_premature_stall("Let me read the file first.", "end_turn", 0) is not None
    assert vah.is_premature_stall("Next, I will run the test suite.", "stop", 0) is not None
    # Tool calls present or non-stop finish_reason are not premature stalls
    assert vah.is_premature_stall("Let me read the file first.", "tool_calls", 1) is None
    assert vah.is_premature_stall("I will now edit the file.", "tool_use", 1) is None
    assert vah.is_premature_stall("I will now edit the file.", "length", 0) is None
    # Normal final completion without announcing an unexecuted action is fine
    assert (
        vah.is_premature_stall("I fixed clamp_ratio in src/math_utils.py and all 12 tests passed.", "stop", 0) is None
    )


def test_response_extractors() -> None:
    ar = {
        "content": [
            {"type": "thinking", "thinking": "plan"},
            {"type": "text", "text": "hello"},
        ]
    }
    assert vah.anthropic_text(ar) == "<think>plan</think>\nhello"
    assert vah.anthropic_plain_text(ar) == "hello"
    oai = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {"content": "", "reasoning_content": "check", "tool_calls": [{"id": "c1"}]},
            }
        ]
    }
    txt, fin, calls = vah.openai_text(oai)
    assert txt == "check" and fin == "tool_calls" and len(calls) == 1


def test_cache_parity_and_tool_checks_with_mock_http(monkeypatch) -> None:
    calls: list[tuple[str, dict]] = []

    def fake_post(url: str, payload: dict, api_key: str = "", timeout: float = 240.0) -> dict:
        calls.append((url, payload))
        if url.endswith("/v1/messages") and "tools" not in payload:
            is_fresh = "fresh" in url
            n_msgs = len(payload["messages"])
            reused = 0 if (is_fresh or n_msgs == 1) else 32 * (n_msgs // 2)
            text = '{"code":"AX9","port":7421,"mode":"strict"}' if n_msgs == 5 else f"turn-{n_msgs}"
            return {"usage": {"cache_read_input_tokens": reused}, "content": [{"type": "text", "text": text}]}
        if url.endswith("/v1/messages"):
            return {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "t1", "name": "read_file"}]}
        if "tools" in payload:
            if len(payload["messages"]) == 1:
                return {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {"name": "read_file", "arguments": "{}"},
                                    }
                                ],
                            },
                        }
                    ]
                }
            return {"choices": [{"finish_reason": "stop", "message": {"content": "Fixed clamp_ratio and tests pass."}}]}
        long_text = " ".join(f"step {i} allocates page {i * 3} in the ring buffer cleanly." for i in range(40))
        return {"choices": [{"finish_reason": "stop", "message": {"content": long_text}}]}

    monkeypatch.setattr(vah, "post_json", fake_post)
    msgs_t3, cached_out, c_errs = vah.run_cached_turns("http://cached", "", 10.0)
    assert c_errs == []
    assert vah.verify_fresh_turn3("http://fresh", msgs_t3, cached_out, "", 10.0) == []
    assert vah.check_long_generation("http://cached", "", 512, 10.0) == []
    assert vah.check_tool_antistall("http://cached", "", 10.0) == []


def test_cache_parity_detects_drift(monkeypatch) -> None:
    def fake_post(url: str, payload: dict, api_key: str = "", timeout: float = 240.0) -> dict:
        text = "drifted" if "fresh" in url else "cached"
        return {"usage": {"cache_read_input_tokens": 0}, "content": [{"type": "text", "text": text}]}

    monkeypatch.setattr(vah, "post_json", fake_post)
    errs = vah.verify_fresh_turn3("http://fresh", [{"role": "user", "content": "hi"}], "cached", "", 10.0)
    assert any("mismatch" in e for e in errs)


def test_post_json_and_auth_headers() -> None:
    seen: dict[str, str] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            seen["auth"] = self.headers.get("Authorization", "")
            seen["xkey"] = self.headers.get("x-api-key", "")
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"echo": json.loads(body)}).encode())

        def log_message(self, *_args: object) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        out = vah.post_json(f"http://127.0.0.1:{srv.server_port}/v1/test", {"ok": True}, api_key="tok123", timeout=5.0)
        assert out == {"echo": {"ok": True}}
        assert seen == {"auth": "Bearer tok123", "xkey": "tok123"}
    finally:
        srv.shutdown()
        srv.server_close()


def test_error_paths_loop_fresh_and_stalls(monkeypatch) -> None:
    chunk = "the ring buffer evicts the oldest sequence page whenever free VRAM drops below reserve threshold now "
    assert "repeated" in (vah.check_non_empty_long(chunk * 4) or "")
    monkeypatch.setattr(
        vah,
        "post_json",
        lambda *_a, **_k: {"usage": {"cache_read_input_tokens": 5}, "content": [{"type": "text", "text": "x"}]},
    )
    errs = vah.verify_fresh_turn3("http://fresh", [], "x", "", 5.0)
    assert any("reused 5" in e for e in errs)

    def stall_turn1(url: str, payload: dict, *_a: object) -> dict:
        if url.endswith("/v1/messages"):
            return {"stop_reason": "end_turn", "content": [{"type": "text", "text": "Let me read the file."}]}
        return {"choices": [{"finish_reason": "stop", "message": {"content": "I will now edit src/a.py."}}]}

    monkeypatch.setattr(vah, "post_json", stall_turn1)
    s1 = vah.check_tool_antistall("http://cached", "", 5.0)
    assert len(s1) == 2

    def stall_turn2(url: str, payload: dict, *_a: object) -> dict:
        if url.endswith("/v1/messages"):
            return {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "t1"}]}
        if len(payload["messages"]) == 1:
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
                    }
                ]
            }
        return {"choices": [{"finish_reason": "stop", "message": {"content": "Next, I will edit the file."}}]}

    monkeypatch.setattr(vah, "post_json", stall_turn2)
    s2 = vah.check_tool_antistall("http://cached", "", 5.0)
    assert len(s2) == 1 and "turn 2" in s2[0]


def test_spawn_stop_and_cli_modes(monkeypatch) -> None:
    vah.stop_server(None)

    class FakeProc:
        def __init__(self, rc: int | None = None, hang: bool = False) -> None:
            self.returncode = rc
            self.hang = hang
            self.terminated = False
            self.killed = False
            self.stdout = io.StringIO("boot error")

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True

        def wait(self, timeout: float | None = None) -> int:
            if self.hang and timeout is not None:
                raise subprocess.TimeoutExpired("tona-server", timeout)
            return 0

    hung = FakeProc(hang=True)
    vah.stop_server(hung)  # type: ignore[arg-type]
    assert hung.terminated and hung.killed

    class FakeResp(io.BytesIO):
        def __enter__(self) -> FakeResp:
            return self

        def __exit__(self, *_a: object) -> None:
            pass

    attempts = {"n": 0}

    def fake_urlopen(_url: str, timeout: float = 2.0) -> FakeResp:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise OSError("not ready")
        return FakeResp(b'{"ready": true}')

    monkeypatch.setattr(vah.time, "sleep", lambda _s: None)
    monkeypatch.setattr(vah, "_open_url", fake_urlopen)
    monkeypatch.setattr(vah.subprocess, "Popen", lambda *_a, **_k: FakeProc())
    ns = SimpleNamespace(
        spawn_server="/bin/tona-server", model="m.gguf", mtp="a.gguf", dflash="", ctx=4096, timeout=5.0
    )
    proc, url = vah.spawn_tona_server(ns, {"EXTRA": "1"})  # type: ignore[arg-type]
    assert url.startswith("http://127.0.0.1:") and proc is not None

    monkeypatch.setattr(vah.subprocess, "Popen", lambda *_a, **_k: FakeProc(rc=2))
    with pytest.raises(RuntimeError, match="exited 2"):
        vah.spawn_tona_server(ns, {})  # type: ignore[arg-type]

    monkeypatch.setattr(vah.subprocess, "Popen", lambda *_a, **_k: FakeProc())
    monkeypatch.setattr(vah, "_open_url", lambda *_a, **_k: FakeResp(b'{"ready": false}'))
    ns_to = SimpleNamespace(spawn_server="/bin/tona-server", model="m.gguf", mtp="", dflash="", ctx=4096, timeout=-1.0)
    with pytest.raises(RuntimeError, match="timed out"):
        vah.spawn_tona_server(ns_to, {})  # type: ignore[arg-type]

    monkeypatch.setattr(vah, "spawn_tona_server", lambda _a, _e: (FakeProc(), "http://127.0.0.1:9999"))
    monkeypatch.setattr(vah, "check_long_generation", lambda *_a: [])
    monkeypatch.setattr(vah, "check_tool_antistall", lambda *_a: [])
    monkeypatch.setattr(vah, "run_cached_turns", lambda *_a: ([], "ok", []))
    monkeypatch.setattr(vah, "verify_fresh_turn3", lambda *_a: [])
    assert vah.main(["--spawn-server", "/bin/tona-server", "--model", "m.gguf"]) == 0
    assert vah.main(["--url", "http://cached", "--fresh-url", "http://fresh"]) == 0
    with pytest.raises(SystemExit):
        vah.main(["--spawn-server", "/bin/tona-server"])
    with pytest.raises(SystemExit):
        vah.main([])


def test_redirect_handler_strips_cross_origin_and_refuses_downgrade() -> None:
    import urllib.error
    import urllib.request

    handler = vah._SameOriginAuthRedirectHandler()
    req = urllib.request.Request(
        "https://agent.example/v1/messages",
        headers={"Authorization": "Bearer secret", "Cookie": "sid=1", "x-api-key": "key-secret"},
    )
    req.add_unredirected_header("X-API-Key", "unredir-secret")
    same = handler.redirect_request(req, None, 302, "Found", {}, "https://agent.example:443/v2")
    assert same is not None
    assert same.get_header("Authorization") == "Bearer secret"
    assert same.get_header("X-api-key") == "key-secret"

    cross = handler.redirect_request(req, None, 302, "Found", {}, "https://other.example/v2")
    assert cross is not None
    cross_keys = {k.lower() for k in (*cross.headers, *cross.unredirected_hdrs)}
    assert "authorization" not in cross_keys
    assert "cookie" not in cross_keys
    assert "x-api-key" not in cross_keys

    with pytest.raises(urllib.error.HTTPError, match="refused redirect"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://agent.example/v2")


def test_post_json_strips_auth_and_x_api_key_on_cross_origin_redirect() -> None:
    seen: dict[str, str | None] = {}

    class TargetHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen["auth"] = self.headers.get("Authorization")
            seen["xkey"] = self.headers.get("x-api-key")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"redirected": true}')

        def log_message(self, *_args: object) -> None:
            pass

    target = http.server.HTTPServer(("127.0.0.1", 0), TargetHandler)

    class RedirectHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target.server_port}/v1/target")
            self.end_headers()

        def log_message(self, *_args: object) -> None:
            pass

    source = http.server.HTTPServer(("127.0.0.1", 0), RedirectHandler)
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in (target, source)]
    for t in threads:
        t.start()
    try:
        out = vah.post_json(
            f"http://127.0.0.1:{source.server_port}/v1/messages", {"ok": True}, api_key="secret123", timeout=5.0
        )
        assert out == {"redirected": True}
        assert seen == {"auth": None, "xkey": None}
    finally:
        for s in (source, target):
            s.shutdown()
            s.server_close()
