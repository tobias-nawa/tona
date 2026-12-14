# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for app/uitest/setup_browser.py."""

import hashlib
import io
import stat
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest
from conftest import load_script

setup_browser = load_script("app/uitest/setup_browser.py")


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _make_browser_zip(binary_bytes: bytes = b"#!/bin/sh\necho ok\n") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("chrome-headless-shell-linux64/chrome-headless-shell", binary_bytes)
    return buf.getvalue()


def _write_lock(directory: Path, url: str, sha256: str, size: int, revision: int = 1255) -> None:
    (directory / "browser.lock.toml").write_text(
        f'revision = {revision}\nversion = "159.0.8154.6"\nurl = "{url}"\nsha256 = "{sha256}"\nsize = {size}\n',
        encoding="utf-8",
    )


def test_https_only_redirect_handler_allows_https_and_rejects_downgrade():
    handler = setup_browser._HttpsOnlyRedirectHandler()
    req = urllib.request.Request("https://cdn.playwright.dev/builds/cft/a.zip")

    for target in ("https://storage.googleapis.com/chrome-for-testing-public/a.zip", "/builds/cft/b.zip"):
        redir = handler.redirect_request(req, None, 302, "Found", {}, target)
        assert redir is not None
        assert redir.full_url.startswith("https://")

    for bad in ("http://cdn.playwright.dev/builds/cft/a.zip", "file:///etc/passwd", "https:///no-host"):
        with pytest.raises(urllib.error.HTTPError, match="refused non-https redirect"):
            handler.redirect_request(req, None, 302, "Found", {}, bad)


def test_open_url_validates_https_and_uses_https_only_handler(monkeypatch):
    for bad in ("http://cdn.playwright.dev/a.zip", "file:///tmp/a.zip", "https:///no-host", 123):
        with pytest.raises(ValueError, match="refused non-https"):
            setup_browser._open_url(bad)  # type: ignore[arg-type]

    seen_handlers = []

    class _FakeOpener:
        def open(self, req, timeout=0):
            assert req.full_url == "https://cdn.playwright.dev/a.zip"
            assert timeout == 30
            return _FakeResponse(b"ok")

    def fake_build_opener(*handlers):
        seen_handlers.extend(handlers)
        return _FakeOpener()

    monkeypatch.setattr(setup_browser.urllib.request, "build_opener", fake_build_opener)
    with setup_browser._open_url("https://cdn.playwright.dev/a.zip", timeout=30) as resp:
        assert resp.read() == b"ok"
    assert any(isinstance(h, setup_browser._HttpsOnlyRedirectHandler) for h in seen_handlers)


def test_main_downloads_verifies_and_extracts_atomically(tmp_path, monkeypatch):
    payload = _make_browser_zip()
    digest = hashlib.sha256(payload).hexdigest()
    lock_dir = tmp_path / "lock"
    lock_dir.mkdir()
    _write_lock(lock_dir, "https://cdn.playwright.dev/builds/cft/browser.zip", digest, len(payload))
    home = tmp_path / "browsers"
    # Stale incomplete directory without INSTALLATION_COMPLETE is cleanly replaced.
    stale = home / "chromium_headless_shell-1255"
    stale.mkdir(parents=True)
    (stale / "stale.tmp").write_text("old", encoding="utf-8")

    monkeypatch.setattr(setup_browser, "HERE", lock_dir)
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(home))
    monkeypatch.setattr(setup_browser, "_open_url", lambda url, timeout=60: _FakeResponse(payload))

    assert setup_browser.main() == 0
    assert (stale / "INSTALLATION_COMPLETE").exists()
    assert (stale / "DEPENDENCIES_VALIDATED").exists()
    assert not (stale / "stale.tmp").exists()
    binary = stale / "chrome-headless-shell-linux64" / "chrome-headless-shell"
    assert binary.exists() and (binary.stat().st_mode & stat.S_IXUSR)
    assert list(home.glob("*.zip")) == []
    assert list(home.glob(".*.tmp-*")) == []

    # Second run skips download because INSTALLATION_COMPLETE exists.
    monkeypatch.setattr(
        setup_browser,
        "_open_url",
        lambda url, timeout=60: (_ for _ in ()).throw(AssertionError("should not download again")),
    )
    assert setup_browser.main() == 0


@pytest.mark.parametrize(
    ("stream_bytes", "expected_err"),
    [
        (b"short", "has size 5, the lock says"),
        (b"x" * 100, "exceeded locked size"),
    ],
)
def test_main_refuses_size_mismatch_and_unlinks_temp_file(tmp_path, monkeypatch, capsys, stream_bytes, expected_err):
    payload = _make_browser_zip()
    digest = hashlib.sha256(payload).hexdigest()
    lock_dir = tmp_path / "lock"
    lock_dir.mkdir()
    _write_lock(lock_dir, "https://cdn.playwright.dev/builds/cft/browser.zip", digest, 20)
    home = tmp_path / "browsers"

    monkeypatch.setattr(setup_browser, "HERE", lock_dir)
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(home))
    monkeypatch.setattr(setup_browser, "_open_url", lambda url, timeout=60: _FakeResponse(stream_bytes))

    assert setup_browser.main() == 1
    assert expected_err in capsys.readouterr().err
    assert list(home.glob("*.zip")) == []
    assert not (home / "chromium_headless_shell-1255").exists()


def test_main_refuses_sha256_mismatch_and_unlinks_temp_file(tmp_path, monkeypatch, capsys):
    payload = _make_browser_zip()
    lock_dir = tmp_path / "lock"
    lock_dir.mkdir()
    _write_lock(lock_dir, "https://cdn.playwright.dev/builds/cft/browser.zip", "0" * 64, len(payload))
    home = tmp_path / "browsers"

    monkeypatch.setattr(setup_browser, "HERE", lock_dir)
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(home))
    monkeypatch.setattr(setup_browser, "_open_url", lambda url, timeout=60: _FakeResponse(payload))

    assert setup_browser.main() == 1
    assert "has SHA-256" in capsys.readouterr().err
    assert list(home.glob("*.zip")) == []
    assert not (home / "chromium_headless_shell-1255").exists()


def test_main_refuses_non_https_url_and_invalid_size(tmp_path, monkeypatch, capsys):
    lock_dir = tmp_path / "lock"
    lock_dir.mkdir()
    home = tmp_path / "browsers"
    monkeypatch.setattr(setup_browser, "HERE", lock_dir)
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(home))

    _write_lock(lock_dir, "http://cdn.playwright.dev/builds/cft/browser.zip", "0" * 64, 10)
    assert setup_browser.main() == 1
    assert "refused non-https" in capsys.readouterr().err

    (lock_dir / "browser.lock.toml").write_text(
        'revision = 1255\nversion = "159.0.8154.6"\nurl = "https://cdn.playwright.dev/a.zip"\nsha256 = "0"\nsize = 0\n',
        encoding="utf-8",
    )
    assert setup_browser.main() == 1
    assert "invalid locked size" in capsys.readouterr().err


def test_download_and_extract_cleanup_on_errors(tmp_path, monkeypatch):
    lock_dir = tmp_path / "lock"
    lock_dir.mkdir()
    home = tmp_path / "browsers"
    monkeypatch.setattr(setup_browser, "HERE", lock_dir)
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(home))

    # Network error during download cleans up temporary zip.
    _write_lock(lock_dir, "https://cdn.playwright.dev/builds/cft/browser.zip", "0" * 64, 10)
    monkeypatch.setattr(
        setup_browser,
        "_open_url",
        lambda url, timeout=60: (_ for _ in ()).throw(urllib.error.URLError("offline")),
    )
    with pytest.raises(urllib.error.URLError):
        setup_browser.main()
    assert list(home.glob("*.zip")) == []

    # Corrupt zip cleans up both temp zip and temp staging directory.
    bad_zip = b"not a zip archive"
    _write_lock(
        lock_dir,
        "https://cdn.playwright.dev/builds/cft/browser.zip",
        hashlib.sha256(bad_zip).hexdigest(),
        len(bad_zip),
    )
    monkeypatch.setattr(setup_browser, "_open_url", lambda url, timeout=60: _FakeResponse(bad_zip))
    with pytest.raises(zipfile.BadZipFile):
        setup_browser.main()
    assert list(home.glob("*.zip")) == []
    assert list(home.glob(".*.tmp-*")) == []
    assert not (home / "chromium_headless_shell-1255").exists()
