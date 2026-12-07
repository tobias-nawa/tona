# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The licence side of get_model.py: the lines shown before a download, the stored text, the refusal of a gated repo."""

import io
import urllib.error

import get_model
import pytest

M = {"repo": "org/m", "revision": "a" * 40, "license": "MIT (read on the card)"}


class Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def serve(monkeypatch, answers):
    """urlopen replaced: a dict from URL to bytes, an HTTP status or an OSError; the requests are kept."""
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

    monkeypatch.setattr(get_model.urllib.request, "urlopen", fake)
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
