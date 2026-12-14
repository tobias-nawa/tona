# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The licence side of get_model.py: the lines shown before a download, the stored text, the refusal of a gated repo."""

import hashlib
import io
import json
import urllib.error
import urllib.request

import get_model
import pytest

M = {"repo": "org/m", "revision": "a" * 40, "license": "MIT (read on the card)"}


class Reply(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def serve(monkeypatch, answers):
    """_open_url replaced: a dict from URL to bytes, an HTTP status or an OSError; the requests are kept."""
    seen = []

    def fake(req, timeout=0):
        url = req.full_url if hasattr(req, "full_url") else req
        seen.append((url, getattr(req, "headers", {})))
        answer = answers.get(url, 404)
        if isinstance(answer, OSError):
            raise answer
        if isinstance(answer, int):
            raise urllib.error.HTTPError(url, answer, "x", {}, None)
        return Reply(answer)

    monkeypatch.setattr(get_model, "_open_url", fake)
    return seen


def test_licence_of_an_offered_model_names_licence_link_condition_and_text_source():
    name, url, note, text_url = get_model.licence_of("coder-iq1_m", M)
    assert (
        name == "Qwen Community License 1.0" and url.startswith("https://") and note and text_url.startswith("https://")
    )
    assert get_model.licence_lines((name, url, note, text_url))[2].startswith("Condition: ")


def test_licence_of_another_model_is_the_catalog_line_and_the_hub_page():
    assert get_model.licence_of("nothing", M) == ("MIT", "https://huggingface.co/org/m", "", "")
    assert get_model.licence_of("nothing", {**M, "license": ""})[0] == "not stated"
    assert len(get_model.licence_lines(("MIT", "https://x", ""))) == 2


def test_gated_message_names_page_token_and_that_tona_never_accepts():
    text = get_model.gated_message("https://huggingface.co/org/m", 401, False)
    assert "HTTP 401" in text and "HF_TOKEN" in text and "never accepts a licence for you" in text
    assert "token you set" not in text
    assert "token you set was refused" in get_model.gated_message("https://huggingface.co/org/m", 403, True)


def test_the_text_of_the_repository_is_stored(tmp_path, monkeypatch):
    base = f"https://huggingface.co/org/m/resolve/{'a' * 40}"
    serve(monkeypatch, {f"{base}/LICENSE.md": b"MIT text\x1b[2J here\n"})
    get_model.store_licence(M, tmp_path, ("MIT", "https://huggingface.co/org/m", ""))
    text = (tmp_path / get_model.LICENCE_FILE).read_text()
    assert text.startswith("Licence: MIT\nText: https://huggingface.co/org/m\n") and "MIT text[2J here" in text
    assert "\x1b" not in text


def test_without_a_file_in_the_repository_the_recorded_source_is_stored_without_a_token(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret")
    seen = serve(monkeypatch, {"https://code.example/LICENSE": b"MIT License\nCopyright the holder\n"})
    get_model.store_licence(M, tmp_path, ("MIT", "https://x", "", "https://code.example/LICENSE"))
    assert "Copyright the holder" in (tmp_path / get_model.LICENCE_FILE).read_text()
    assert next(h for url, h in seen if url == "https://code.example/LICENSE") == {}  # no token to another origin
    assert any(h.get("Authorization") == "Bearer secret" for url, h in seen if "huggingface.co" in url)


def test_without_any_text_only_the_link_is_stored(tmp_path, monkeypatch):
    serve(monkeypatch, {})
    get_model.store_licence(M, tmp_path, ("MIT", "https://x", ""))
    assert "no licence file at this revision" in (tmp_path / get_model.LICENCE_FILE).read_text()


def test_an_unanswered_request_stores_nothing_and_an_existing_file_stays(tmp_path, monkeypatch):
    serve(monkeypatch, {f"https://huggingface.co/org/m/resolve/{'a' * 40}/LICENSE": OSError("offline")})
    get_model.store_licence(M, tmp_path, ("MIT", "https://x", ""))
    assert not (tmp_path / get_model.LICENCE_FILE).exists()
    (tmp_path / get_model.LICENCE_FILE).write_text("kept")
    get_model.store_licence(M, tmp_path, ("MIT", "https://x", ""))
    assert (tmp_path / get_model.LICENCE_FILE).read_text() == "kept"


def test_an_oversized_text_is_no_licence(tmp_path, monkeypatch):
    base = f"https://huggingface.co/org/m/resolve/{'a' * 40}"
    serve(monkeypatch, {f"{base}/LICENSE": b"x" * (256 * 1024 + 1)})
    get_model.store_licence(M, tmp_path, ("MIT", "https://x", ""))
    assert "no licence file" in (tmp_path / get_model.LICENCE_FILE).read_text()


def test_the_licence_is_announced_only_when_something_is_to_download(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(get_model, "present", lambda out, m: False)
    get_model.announce_licence(("MIT", "https://x", ""), tmp_path, M)
    assert "Licence: MIT" in capsys.readouterr().err
    monkeypatch.setattr(get_model, "present", lambda out, m: True)
    get_model.announce_licence(("MIT", "https://x", ""), tmp_path, M)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("status", [401, 403])
def test_a_gated_download_exits_with_the_steps_for_the_user(tmp_path, monkeypatch, status):
    serve(monkeypatch, {"https://huggingface.co/org/m/resolve/x/f.gguf": status})
    with pytest.raises(SystemExit) as stop:
        get_model.download("https://huggingface.co/org/m/resolve/x/f.gguf", tmp_path / "f.gguf", {"size": 1})
    assert "https://huggingface.co/org/m" in str(stop.value) and "HF_TOKEN" in str(stop.value)


def test_another_http_error_is_raised_as_it_is(tmp_path, monkeypatch):
    serve(monkeypatch, {"https://huggingface.co/org/m/resolve/x/f.gguf": 500})
    with pytest.raises(urllib.error.HTTPError):
        get_model.download("https://huggingface.co/org/m/resolve/x/f.gguf", tmp_path / "f.gguf", {"size": 1})


def test_same_origin_https_redirect_keeps_authorization():
    handler = get_model._SameOriginAuthRedirectHandler()
    req = urllib.request.Request(
        "https://huggingface.co/org/m/resolve/rev/f.gguf",
        headers={"Authorization": "Bearer secret-tok", "Cookie": "sid=abc"},
    )
    for target in ("https://huggingface.co/other/path", "https://huggingface.co:443/other/path", "/rel/path"):
        redir = handler.redirect_request(req, None, 302, "Found", {}, target)
        assert redir is not None
        assert redir.get_header("Authorization") == "Bearer secret-tok"
        assert redir.get_header("Cookie") == "sid=abc"


@pytest.mark.parametrize(
    "target",
    [
        "https://cdn-lfs.hf.co/objects/blob",
        "https://huggingface.co:8443/org/m/f.gguf",
    ],
)
def test_cross_origin_https_redirect_strips_authorization_and_cookie(target):
    handler = get_model._SameOriginAuthRedirectHandler()
    req = urllib.request.Request(
        "https://huggingface.co/org/m/resolve/rev/f.gguf",
        headers={"Authorization": "Bearer secret-tok", "Cookie": "sid=abc", "Range": "bytes=0-10"},
    )
    req.add_unredirected_header("Authorization", "Bearer unredir-tok")
    req.add_unredirected_header("Cookie", "sid=unredir")
    redir = handler.redirect_request(req, None, 302, "Found", {}, target)
    assert redir is not None
    all_keys = {k.lower() for k in (*redir.headers, *redir.unredirected_hdrs)}
    assert "authorization" not in all_keys
    assert "cookie" not in all_keys
    assert redir.get_header("Range") == "bytes=0-10"


@pytest.mark.parametrize("target", ["http://huggingface.co/org/m/f.gguf", "file:///etc/passwd"])
def test_https_downgrade_or_non_http_redirect_is_refused(target):
    handler = get_model._SameOriginAuthRedirectHandler()
    req = urllib.request.Request(
        "https://huggingface.co/org/m/resolve/rev/f.gguf",
        headers={"Authorization": "Bearer secret-tok"},
    )
    with pytest.raises(urllib.error.HTTPError, match="refused redirect"):
        handler.redirect_request(req, None, 302, "Found", {}, target)


def test_invalid_redirect_url_and_safe_opener(monkeypatch):
    handler = get_model._SameOriginAuthRedirectHandler()
    req = urllib.request.Request("https://huggingface.co/org/m/f.gguf")
    with pytest.raises(urllib.error.HTTPError, match="invalid redirect URL"):
        handler.redirect_request(req, None, 302, "Found", {}, "https://huggingface.co:badport/f.gguf")

    opener = get_model._safe_opener()
    assert any(isinstance(h, get_model._SameOriginAuthRedirectHandler) for h in opener.handlers)

    class _FakeOpener:
        def open(self, r, timeout=0):
            assert r is req and timeout == 15
            return Reply(b"ok")

    monkeypatch.setattr(get_model, "_safe_opener", _FakeOpener)
    with get_model._open_url(req, timeout=15) as resp:
        assert resp.read() == b"ok"


def test_download_sha256_mismatch_removes_part_and_never_touches_dest(tmp_path, monkeypatch):
    url = "https://huggingface.co/org/m/resolve/rev/f.gguf"
    payload = b"corrupted model bytes"
    serve(monkeypatch, {url: payload})
    dest = tmp_path / "f.gguf"
    want = {"size": len(payload), "sha256": "0" * 64}
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        get_model.download(url, dest, want)
    assert not dest.exists()
    assert not (tmp_path / "f.gguf.part").exists()
    assert not (tmp_path / "f.gguf.sha256ok").exists()

    # An existing dest is preserved untouched when a re-download fails SHA-256.
    dest.write_bytes(b"existing good file")
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        get_model.download(url, dest, want)
    assert dest.read_bytes() == b"existing good file"
    assert not (tmp_path / "f.gguf.part").exists()


def test_download_size_mismatch_removes_part_and_leaves_no_dest(tmp_path, monkeypatch):
    url = "https://huggingface.co/org/m/resolve/rev/f.gguf"
    serve(monkeypatch, {url: b"short"})
    dest = tmp_path / "f.gguf"
    with pytest.raises(SystemExit, match="size 5 instead of 10"):
        get_model.download(url, dest, {"size": 10, "sha256": "0" * 64})
    assert not dest.exists()
    assert not (tmp_path / "f.gguf.part").exists()


def test_download_valid_replaces_existing_dest_and_writes_sha256ok(tmp_path, monkeypatch):
    url = "https://huggingface.co/org/m/resolve/rev/f.gguf"
    payload = b"valid model payload"
    digest = hashlib.sha256(payload).hexdigest()
    serve(monkeypatch, {url: payload})
    dest = tmp_path / "f.gguf"
    dest.write_bytes(b"stale prior file")  # verifies replace semantics even when dest exists
    get_model.download(url, dest, {"size": len(payload), "sha256": digest})
    assert dest.read_bytes() == payload
    assert not (tmp_path / "f.gguf.part").exists()
    mark = json.loads((tmp_path / "f.gguf.sha256ok").read_text())
    st = dest.stat()
    assert mark == {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest}


def test_download_complete_part_skips_http_and_promotes(tmp_path, monkeypatch):
    url = "https://huggingface.co/org/m/resolve/rev/f.gguf"
    payload = b"already complete part payload"
    digest = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "f.gguf"
    part = tmp_path / "f.gguf.part"
    part.write_bytes(payload)

    def fail_open(req, timeout=0):
        raise AssertionError("HTTP request should be skipped when .part already has want['size']")

    monkeypatch.setattr(get_model, "_open_url", fail_open)
    get_model.download(url, dest, {"size": len(payload), "sha256": digest})
    assert dest.read_bytes() == payload
    assert not part.exists()
    assert json.loads((tmp_path / "f.gguf.sha256ok").read_text())["sha256"] == digest


def test_download_complete_part_with_bad_hash_unlinks_part(tmp_path, monkeypatch):
    url = "https://huggingface.co/org/m/resolve/rev/f.gguf"
    dest = tmp_path / "f.gguf"
    part = tmp_path / "f.gguf.part"
    part.write_bytes(b"corrupt complete")

    def fail_open(req, timeout=0):
        raise AssertionError("HTTP request should be skipped when .part already has want['size']")

    monkeypatch.setattr(get_model, "_open_url", fail_open)
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        get_model.download(url, dest, {"size": len(b"corrupt complete"), "sha256": "0" * 64})
    assert not part.exists()
    assert not dest.exists()


def test_download_oversized_part_unlinks_and_fetches_fresh_without_range(tmp_path, monkeypatch):
    url = "https://huggingface.co/org/m/resolve/rev/f.gguf"
    payload = b"fresh bytes"
    digest = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "f.gguf"
    part = tmp_path / "f.gguf.part"
    part.write_bytes(b"stale oversized partial download bytes")
    seen = serve(monkeypatch, {url: payload})
    get_model.download(url, dest, {"size": len(payload), "sha256": digest})
    assert dest.read_bytes() == payload
    assert not part.exists()
    assert len(seen) == 1
    assert "Range" not in seen[0][1]


def test_download_http_416_unlinks_part_and_retries_once_without_range(tmp_path, monkeypatch):
    url = "https://huggingface.co/org/m/resolve/rev/f.gguf"
    payload = b"full clean payload"
    digest = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "f.gguf"
    part = tmp_path / "f.gguf.part"
    part.write_bytes(b"partial")
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    seen = []

    def fake(req, timeout=0):
        seen.append(dict(req.headers))
        if len(seen) == 1:
            raise urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", {}, None)
        assert not part.exists()
        return Reply(payload)

    monkeypatch.setattr(get_model, "_open_url", fake)
    get_model.download(url, dest, {"size": len(payload), "sha256": digest})
    assert dest.read_bytes() == payload
    assert not part.exists()
    assert len(seen) == 2
    assert seen[0].get("Range") == f"bytes={len(b'partial')}-"
    assert seen[0].get("Authorization") == "Bearer hf-secret"
    assert "Range" not in seen[1]
    assert seen[1].get("Authorization") == "Bearer hf-secret"


def test_download_http_416_retry_error_is_propagated_or_gated(tmp_path, monkeypatch):
    url = "https://huggingface.co/org/m/resolve/rev/f.gguf"
    dest = tmp_path / "f.gguf"
    part = tmp_path / "f.gguf.part"

    # Retry hitting 403 exits with gated_message.
    part.write_bytes(b"part")
    calls = iter([416, 403])

    def fake_gated(req, timeout=0):
        code = next(calls)
        raise urllib.error.HTTPError(req.full_url, code, "err", {}, None)

    monkeypatch.setattr(get_model, "_open_url", fake_gated)
    with pytest.raises(SystemExit, match="HTTP 403"):
        get_model.download(url, dest, {"size": 100, "sha256": "0" * 64})
    assert not part.exists()

    # Retry hitting 500 re-raises without looping.
    part.write_bytes(b"part")
    calls_500 = iter([416, 500])

    def fake_500(req, timeout=0):
        code = next(calls_500)
        raise urllib.error.HTTPError(req.full_url, code, "err", {}, None)

    monkeypatch.setattr(get_model, "_open_url", fake_500)
    with pytest.raises(urllib.error.HTTPError) as exc:
        get_model.download(url, dest, {"size": 100, "sha256": "0" * 64})
    assert exc.value.code == 500

    # HTTP 416 with no existing .part (no Range header sent) is not retried.
    seen = serve(monkeypatch, {url: 416})
    with pytest.raises(urllib.error.HTTPError) as exc_fresh:
        get_model.download(url, dest, {"size": 100, "sha256": "0" * 64})
    assert exc_fresh.value.code == 416 and len(seen) == 1
