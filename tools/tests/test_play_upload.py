# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/play-upload.py (Google Play Android Developer API v3 uploader)."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import pytest
from conftest import load_script

play = load_script("scripts/play-upload.py")


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False


def test_upload_bundle_happy_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    aab = tmp_path / "tona-1.0.0-android.aab"
    aab.write_bytes(b"PK\x03\x04fake-signed-aab")
    calls: list[tuple[str, str, str, bytes | None]] = []

    def fake_urlopen(req, timeout=0):
        assert timeout > 0
        assert req.get_header("Authorization") == "Bearer test-token"
        calls.append((req.get_method(), req.full_url, req.get_header("Content-type") or "", req.data))
        if req.full_url.endswith("/edits"):
            return _FakeResponse({"id": "edit-42"})
        if "/bundles?uploadType=media" in req.full_url:
            return _FakeResponse({"versionCode": 7, "sha256": "deadbeef"})
        if "/tracks/internal" in req.full_url:
            body = json.loads(req.data.decode("utf-8"))
            assert body == {
                "track": "internal",
                "releases": [{"versionCodes": ["7"], "status": "completed", "name": "1.0.0"}],
            }
            return _FakeResponse(body)
        if req.full_url.endswith(":commit"):
            return _FakeResponse({"id": "edit-42"})
        raise AssertionError(f"unexpected URL {req.full_url}")

    monkeypatch.setattr(play, "_open_url", fake_urlopen)
    bearer = "test-token"
    result = play.upload_bundle(
        package="com.tobiasnawa.tona.mobile",
        aab_path=aab,
        token=bearer,
        track="internal",
        release_status="completed",
        release_name="1.0.0",
    )
    assert result == {
        "package": "com.tobiasnawa.tona.mobile",
        "edit_id": "edit-42",
        "version_code": 7,
        "track": "internal",
        "status": "completed",
        "sha256": "deadbeef",
    }
    assert [c[0] for c in calls] == ["POST", "POST", "PUT", "POST"]
    assert calls[1][2] == "application/octet-stream"
    assert calls[1][3] == b"PK\x03\x04fake-signed-aab"


def test_upload_bundle_deletes_edit_on_track_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    aab = tmp_path / "tona-1.0.0-android.aab"
    aab.write_bytes(b"PK\x03\x04fake-signed-aab")
    methods: list[tuple[str, str]] = []

    def fake_urlopen(req, timeout=0):
        methods.append((req.get_method(), req.full_url))
        if req.full_url.endswith("/edits"):
            return _FakeResponse({"id": "edit-99"})
        if "/bundles?uploadType=media" in req.full_url:
            return _FakeResponse({"versionCode": 3})
        if "/tracks/internal" in req.full_url:
            raise urllib.error.HTTPError(
                req.full_url,
                403,
                "Forbidden",
                {},
                io.BytesIO(b'{"error": {"message": "permission denied"}}'),
            )
        if req.get_method() == "DELETE" and req.full_url.endswith("/edits/edit-99"):
            return _FakeResponse({})
        raise AssertionError(f"unexpected call {req.get_method()} {req.full_url}")

    monkeypatch.setattr(play, "_open_url", fake_urlopen)
    with pytest.raises(play.PlayApiError, match="HTTP 403"):
        play.upload_bundle("com.tobiasnawa.tona.mobile", aab, "secret-token")
    assert methods[-1][0] == "DELETE"
    assert methods[-1][1].endswith("/edits/edit-99")


def test_main_dry_run_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "missing.aab"
    assert play.main(["--package", "com.tobiasnawa.tona.mobile", "--aab", str(missing), "--dry-run"]) == 1
    assert "missing or empty" in capsys.readouterr().err

    aab = tmp_path / "app.aab"
    aab.write_bytes(b"PK\x03\x04aab")
    assert play.main(["--package", "com.tobiasnawa.tona.mobile", "--aab", str(aab), "--dry-run"]) == 0
    assert "dry-run ok" in capsys.readouterr().out

    monkeypatch.delenv("PLAY_ACCESS_TOKEN", raising=False)
    assert play.main(["--package", "com.tobiasnawa.tona.mobile", "--aab", str(aab)]) == 1
    assert "PLAY_ACCESS_TOKEN is empty" in capsys.readouterr().err


def test_redirect_handler_and_open_url(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request

    handler = play._SameOriginAuthRedirectHandler()
    req = urllib.request.Request(
        "https://androidpublisher.googleapis.com/upload",
        headers={"Authorization": "Bearer tok", "Cookie": "sid=1"},
    )
    same = handler.redirect_request(req, None, 302, "Found", {}, "https://androidpublisher.googleapis.com:443/next")
    assert same is not None and same.get_header("Authorization") == "Bearer tok"

    cross = handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example/next")
    assert cross is not None
    assert "authorization" not in {k.lower() for k in (*cross.headers, *cross.unredirected_hdrs)}
    assert "cookie" not in {k.lower() for k in (*cross.headers, *cross.unredirected_hdrs)}

    with pytest.raises(urllib.error.HTTPError, match="refused redirect"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://androidpublisher.googleapis.com/next")

    class _FakeOpener:
        def open(self, r: urllib.request.Request, timeout: int = 0) -> _FakeResponse:
            assert r is req and timeout == 12
            return _FakeResponse({"ok": True})

    monkeypatch.setattr(play.urllib.request, "build_opener", lambda *h: _FakeOpener())
    with play._open_url(req, timeout=12) as resp:
        assert json.loads(resp.read().decode("utf-8")) == {"ok": True}
