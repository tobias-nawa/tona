# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/bench-set.py redirect handling and request helper."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

import pytest
from conftest import load_script

bench_set = load_script("scripts/bench-set.py")


class _FakeResp(io.BytesIO):
    def __enter__(self) -> _FakeResp:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False


def test_redirect_handler_keeps_same_origin_strips_cross_origin_and_refuses_downgrade() -> None:
    handler = bench_set._SameOriginAuthRedirectHandler()
    req = urllib.request.Request(
        "https://bench.example/v1/chat/completions",
        headers={"Authorization": "Bearer secret", "Cookie": "sid=1"},
    )
    same = handler.redirect_request(req, None, 302, "Found", {}, "https://bench.example:443/v2")
    assert same is not None and same.get_header("Authorization") == "Bearer secret"

    cross = handler.redirect_request(req, None, 302, "Found", {}, "https://other.example/v2")
    assert cross is not None
    assert "authorization" not in {k.lower() for k in (*cross.headers, *cross.unredirected_hdrs)}
    assert "cookie" not in {k.lower() for k in (*cross.headers, *cross.unredirected_hdrs)}

    with pytest.raises(urllib.error.HTTPError, match="refused redirect"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://bench.example/v2")


def test_open_url_and_run_use_safe_opener(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, int]] = []

    class _FakeOpener:
        def open(self, req: urllib.request.Request, timeout: int = 0) -> _FakeResp:
            seen.append((req.full_url, timeout))
            payload = {"timings": {"predicted_n": 10, "predicted_ms": 500, "draft_n": 4, "draft_n_accepted": 3}}
            return _FakeResp(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(bench_set.urllib.request, "build_opener", lambda *handlers: _FakeOpener())
    monkeypatch.setattr(bench_set, "URL", "https://bench.example")
    monkeypatch.setattr(bench_set, "KEY", "secret-key")
    assert bench_set.run("hello") == (10, 0.5, 4, 3)
    assert seen and seen[0][0].endswith("/v1/chat/completions") and seen[0][1] == 900
