"""Unit tests for scripts/verify_agent_health.py loop, premature-stall, and cache-parity checks."""

from __future__ import annotations

import importlib.util
from pathlib import Path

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
