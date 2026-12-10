# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for tools/fullstack_e2e.py and tools/mini_model/e2e_gguf.py."""

import base64
import json
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fullstack_e2e
from mini_model import e2e_gguf, gguf_io


class _FakeStackState:
    """In-memory state backing fake tona-server and tona-app HTTP handlers."""

    def __init__(self, server_url: str, app_token: str, api_key: str) -> None:
        self.server_url = server_url
        self.app_token = app_token
        self.api_key = api_key
        self.server_ready = True
        self.chats: dict[str, dict[str, Any]] = {}
        self.notes: dict[str, dict[str, Any]] = {}
        self.docs: dict[str, dict[str, Any]] = {}
        self.backup_snapshot: dict[str, Any] = {}
        self.backup_bytes = b"TONABACKUP\x00" + b"x" * 64


class _BaseFakeHandler(BaseHTTPRequestHandler):
    state: _FakeStackState

    def log_message(self, *_args: object) -> None:
        pass

    def _send_bytes(self, code: int, ctype: str, data: bytes, extra: dict[str, str] | None = None) -> None:
        self.send_response(code)
        if ctype:
            self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, code: int, payload: Any) -> None:
        self._send_bytes(code, "application/json", json.dumps(payload).encode("utf-8"))

    def _read_body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length", "0")))


class _FakeServerHandler(_BaseFakeHandler):
    def do_GET(self) -> None:
        if self.path == "/status":
            self._send_json(200, {"ready": self.state.server_ready, "model_id": "mini-e2e"})
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        body = self._read_body()
        if self.path == "/v1/audio/transcriptions":
            if b"RIFF" in body and b"WAVE" in body:
                self._send_json(200, {"text": "hello"})
            else:
                self._send_json(400, {"error": {"code": "invalid_audio", "message": "bad wav"}})
            return
        self._send_json(404, {"error": "not_found"})


class _FakeAppHandler(_BaseFakeHandler):
    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        if path == "/":
            self._send_bytes(200, "text/html", b"<html>ok</html>")
        elif path == "/api/status":
            eng = {"running": True, "loading": False, "model": "mini-e2e", "n_ctx": 8192}
            self._send_json(200, {"url": self.state.server_url, "status": eng})
        elif path.startswith("/api/chats/"):
            chat = self.state.chats.get(path.rsplit("/", 1)[-1])
            self._send_json(200, chat) if chat else self._send_json(404, {"error": "not_found"})
        elif path == "/api/notes/page":
            note_path = urllib.parse.parse_qs(parsed.query).get("path", [""])[0]
            note = self.state.notes.get(note_path)
            self._send_json(200, note) if note else self._send_json(404, {"error": "not_found"})
        elif path.startswith("/api/documents/") and path.endswith("/page/1"):
            self._send_bytes(200, "image/png", fullstack_e2e.PNG_MAGIC + b"\x00" * 120)
        elif path.startswith("/api/documents/"):
            doc = self.state.docs.get(path.rsplit("/", 1)[-1])
            self._send_json(200, {"document": doc}) if doc else self._send_json(404, {"error": "not_found"})
        else:
            self._send_json(404, {"error": "not_found"})

    def do_DELETE(self) -> None:
        if self.path.startswith("/api/chats/"):
            self.state.chats.pop(self.path.rsplit("/", 1)[-1], None)
            self._send_bytes(204, "", b"")
            return
        self._send_json(404, {"error": "not_found"})

    def _post_backup(self) -> bool:
        st = self.state
        if self.path == "/api/backup/create":
            st.backup_snapshot = json.loads(json.dumps({"chats": st.chats, "notes": st.notes, "docs": st.docs}))
            hdrs = {"X-Backup-Filename": "tona-backup-test.tona-backup"}
            self._send_bytes(200, "application/octet-stream", st.backup_bytes, hdrs)
            return True
        if self.path == "/api/backup/verify":
            self._send_json(200, {"encrypted": True, "file_count": 3})
            return True
        if self.path == "/api/backup/restore":
            snap = json.loads(json.dumps(st.backup_snapshot))
            st.chats, st.notes, st.docs = snap["chats"], snap["notes"], snap["docs"]
            self._send_json(200, {"ok": True, "encrypted": True, "restored_files": 3})
            return True
        return False

    def _post_content(self, raw: bytes) -> bool:
        st = self.state
        if self.path == "/api/chats":
            st.chats["chat-1"] = {"id": "chat-1", "title": "Full-stack E2E", "messages": []}
            self._send_json(201, st.chats["chat-1"])
            return True
        if self.path.endswith("/messages"):
            cid = self.path.split("/")[3]
            req = json.loads(raw)
            st.chats[cid]["messages"].extend(
                [{"role": "user", "content": req["content"]}, {"role": "assistant", "content": "Hello back"}]
            )
            sse = (
                f"event: start\ndata: {json.dumps({'id': cid})}\n\n"
                f"event: delta\ndata: {json.dumps({'text': 'Hello back', 'reasoning': ''})}\n\n"
                f"event: done\ndata: {json.dumps({'role': 'assistant', 'content': 'Hello back'})}\n\n"
            ).encode()
            self._send_bytes(200, "text/event-stream; charset=utf-8", sse)
            return True
        if self.path == "/api/documents":
            pdf_raw = base64.b64decode(json.loads(raw)["content_base64"])
            doc = {
                "id": "doc-1",
                "state": "needs_you",
                "page_count": 1,
                "pages": [{"n": 1, "text": pdf_raw.decode("latin-1")}],
            }
            st.docs["doc-1"] = doc
            self._send_json(201, {"document": doc})
            return True
        return False

    def do_POST(self) -> None:
        raw = self._read_body()
        if self.path == "/api/session":
            ok = json.loads(raw).get("token") == self.state.app_token
            if ok:
                self._send_bytes(204, "", b"", {"Set-Cookie": "tona_app_test=session123; HttpOnly"})
            else:
                self._send_json(401, {"error": "bad_token"})
        elif self._post_content(raw) or self._post_backup():
            return
        elif self.path == "/api/notes/pages":
            req = json.loads(raw)
            note = {"path": req["name"], "name": req["name"], "text": req["text"]}
            self.state.notes[req["name"]] = note
            self._send_json(201, note)
        elif self.path == "/api/notes/delete":
            path = json.loads(raw)["path"]
            self.state.notes.pop(path, None)
            self._send_json(200, {"deleted": path})
        elif self.path == "/api/audio/transcriptions":
            self._send_json(200, {"text": "hello", "language": "en", "duration": 0.8})
        else:
            self._send_json(404, {"error": "not_found"})


@pytest.fixture
def fake_stack():
    state = _FakeStackState("", "a" * 64, "k" * 64)
    srv_cls = type("SrvH", (_FakeServerHandler,), {"state": state})
    app_cls = type("AppH", (_FakeAppHandler,), {"state": state})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_cls)
    state.server_url = f"http://127.0.0.1:{srv.server_address[1]}"
    app = ThreadingHTTPServer(("127.0.0.1", 0), app_cls)
    app_url = f"http://127.0.0.1:{app.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    threading.Thread(target=app.serve_forever, daemon=True).start()
    try:
        yield state, state.server_url, app_url
    finally:
        app.shutdown()
        app.server_close()
        srv.shutdown()
        srv.server_close()


def test_minimal_pdf_wav_multipart_and_sse() -> None:
    pdf = fullstack_e2e.make_minimal_pdf("Hello (world)")
    assert pdf.startswith(b"%PDF-1.4\n")
    assert b"(Hello \\(world\\)) Tj" in pdf
    assert pdf.endswith(b"%%EOF\n")

    wav = fullstack_e2e.make_minimal_wav(samples=160, sample_rate=16000)
    assert wav.startswith(b"RIFF") and b"WAVE" in wav[:16]

    body, ctype = fullstack_e2e.encode_multipart(
        {"confirm": "true"}, [("file", "a.bin", "application/octet-stream", b"abc")]
    )
    assert "multipart/form-data; boundary=" in ctype
    assert b'name="confirm"\r\n\r\ntrue\r\n' in body
    assert b'filename="a.bin"' in body

    events = fullstack_e2e.parse_sse_events(
        [b"event: start\n", b'data: {"id":"1"}\n', b"\n", b"event: done\n", b'data: {"ok":true}\n']
    )
    assert events == [("start", {"id": "1"}), ("done", {"ok": True})]


def test_build_e2e_gguf_produces_valid_compact_model(tmp_path: Path) -> None:
    out = tmp_path / "mini-e2e.gguf"
    assert fullstack_e2e.main(["--build-model", str(out)]) == 0
    assert out.is_file()
    assert out.stat().st_size < 10_000_000
    kvs, tensors = gguf_io.read_header(str(out))
    kv_keys = {kv.key for kv in kvs}
    assert "qwen35moe.block_count" in kv_keys
    assert "tokenizer.ggml.tokens" in kv_keys
    assert any(t.name == "output.weight" and t.dims[0] == 64 for t in tensors)
    assert e2e_gguf.ORNITH_HEADER.is_file()


def test_build_e2e_audio_gguf_produces_valid_parakeet_model(tmp_path: Path) -> None:
    out = tmp_path / "mini-parakeet.gguf"
    assert fullstack_e2e.main(["--build-audio-model", str(out)]) == 0
    assert out.is_file()
    assert out.stat().st_size < 500_000
    kvs, tensors = gguf_io.read_header(str(out))
    kv_keys = {kv.key for kv in kvs}
    assert "general.architecture" in kv_keys
    assert "stt.parakeet.encoder.n_layers" in kv_keys
    assert "tokenizer.ggml.tokens" in kv_keys
    assert any(t.name == "joint.out.bias" for t in tensors)


def test_main_runs_full_flow_against_fake_stack(fake_stack, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    state, server_url, app_url = fake_stack
    tok_file = tmp_path / "app-token"
    key_file = tmp_path / "api-key"
    tok_file.write_text(state.app_token + "\n", encoding="utf-8")
    key_file.write_text(state.api_key + "\n", encoding="utf-8")

    rc = fullstack_e2e.main(
        [
            "--server-url",
            server_url,
            "--app-url",
            app_url,
            "--app-token-file",
            str(tok_file),
            "--api-key-file",
            str(key_file),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "full-stack integration test: ok" in out
    assert "total" in out


def test_wait_helpers_timeout_cleanly(fake_stack) -> None:
    state, server_url, _ = fake_stack
    state.server_ready = False
    with pytest.raises(SystemExit, match="tona-server not ready"):
        fullstack_e2e.wait_server_ready(server_url, "", timeout_s=0.1)
    with pytest.raises(SystemExit, match="tona-app not ready"):
        fullstack_e2e.wait_app_ready("http://127.0.0.1:1", timeout_s=0.1)


def test_stream_sse_raises_on_non_200(fake_stack) -> None:
    _, _, app_url = fake_stack
    client = fullstack_e2e.AppClient(app_url)
    with pytest.raises(SystemExit, match="returned HTTP 404"):
        client.stream_sse("/api/does-not-exist", {"content": "hi"})
