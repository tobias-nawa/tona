# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/make_prose_corpus.py (no network)."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import urllib.error
import urllib.parse

import make_prose_corpus as mpc
import pytest


def test_html_text_and_clean():
    html = (
        "<html><head><style>body{}</style></head><body>"
        "<div>See also disclaimer.</div>"
        "<p>First  paragraph<sup>[1]</sup> &nbsp; here.</p>"
        "<table><tr><td>ignored</td></tr></table>"
        "<p>Second paragraph.</p>"
        "<p>Retrieved from https://en.wikisource.org</p>"
        "</body></html>"
    )
    raw = mpc.html_text(html)
    assert "ignored" not in raw and "[1]" not in raw and "body{}" not in raw
    cleaned = mpc.clean(raw)
    assert cleaned == "First paragraph here.\n\nSecond paragraph."


def test_fetch_success_retry_and_errors(monkeypatch):
    sleeps = []
    monkeypatch.setattr(mpc.time, "sleep", sleeps.append)

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    calls = {"n": 0}

    def fake_urlopen(req, timeout=120):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {}, None)
        return Resp(b"ok-bytes")

    monkeypatch.setattr(mpc.urllib.request, "urlopen", fake_urlopen)
    assert mpc.fetch("https://example.org/x") == b"ok-bytes"
    assert sleeps == [10, 2]

    # Non-retryable HTTP error re-raises immediately
    def fail_404(req, timeout=120):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(mpc.urllib.request, "urlopen", fail_404)
    with pytest.raises(urllib.error.HTTPError):
        mpc.fetch("https://example.org/404")

    # Persistent 503 exhausts retries
    def fail_503(req, timeout=120):
        raise urllib.error.HTTPError(req.full_url, 503, "Busy", {}, None)

    monkeypatch.setattr(mpc.urllib.request, "urlopen", fail_503)
    with pytest.raises(RuntimeError, match="still rate limited"):
        mpc.fetch("https://example.org/503")


def test_wikisource_documents_and_main(tmp_path, monkeypatch, capsys):
    en_html = "<p>English article body.</p>"
    de_html = "<p>German article body.</p>"
    en_sha = hashlib.sha256(b"English article body.").hexdigest()
    de_sha = hashlib.sha256(b"German article body.").hexdigest()

    seen_urls = []

    def fake_fetch(url: str) -> bytes:
        seen_urls.append(url)
        host = urllib.parse.urlparse(url).hostname
        if host == "en.wikisource.org":
            return json.dumps({"parse": {"revid": 111, "text": {"*": en_html}}}).encode()
        if host == "err.wikisource.org":
            return json.dumps({"error": {"info": "missing page"}}).encode()
        return json.dumps({"parse": {"revid": 222, "text": {"*": de_html}}}).encode()

    monkeypatch.setattr(mpc, "fetch", fake_fetch)

    # Error response from API
    with pytest.raises(SystemExit, match="missing page"):
        mpc.wikisource("err", "Bad", 0)

    # By title (oldid=0) vs oldid
    rev, txt = mpc.wikisource("en", "Elephant", 0)
    assert rev == 111 and txt == "English article body." and "redirects=1" in seen_urls[-1]

    # Main with matching pinned hashes
    monkeypatch.setattr(mpc, "EN", [("en", "ArtA", 111, en_sha)])
    monkeypatch.setattr(mpc, "DE", [("de", "ArtB", 222, de_sha)])
    out_file = tmp_path / "corpus" / "prose.txt"
    monkeypatch.setattr(sys, "argv", ["make_prose_corpus.py", "--out", str(out_file)])
    assert mpc.main() == 0
    body = out_file.read_text(encoding="utf-8")
    assert "===== en.wikisource.org ArtA =====" in body and "===== de.wikisource.org ArtB =====" in body

    # Hash mismatch fails when --pin is off
    monkeypatch.setattr(mpc, "EN", [("en", "ArtA", 111, "0" * 64)])
    with pytest.raises(SystemExit, match="differs from the pinned"):
        mpc.documents(pin=False)

    # --pin prints pinned tuples and succeeds even on mismatch
    monkeypatch.setattr(sys, "argv", ["make_prose_corpus.py", "--out", str(out_file), "--pin"])
    assert mpc.main() == 0
    stdout = capsys.readouterr().out
    assert en_sha in stdout and de_sha in stdout
