#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Full-stack HTTP/SSE integration verifier for tona-server, tona-app, and tona-parse (PDFium + sandbox).

Exercises real binaries over ephemeral localhost ports:
  1. Health and session auth: POST /api/session, GET /api/status confirms live tona-server and model.
  2. Streaming chat persistence: POST /api/chats and POST /api/chats/{id}/messages (SSE) -> GET /api/chats/{id}.
  3. PDF upload and sandboxed PDFium render: POST /api/documents text extraction + GET /api/documents/{id}/page/1 PNG.
  4. Encrypted backup and live restore: create .tona-backup, delete chat and note, restore, verify recovery.
  5. Native audio endpoint wiring: valid and corrupt WAV uploads on /v1/audio/transcriptions and /api/audio/.

Standard library only.
"""

import argparse
import base64
import http.client
import io
import json
import secrets
import sys
import time
import urllib.parse
import wave
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

PDF_SENTINEL = "Tona Fullstack PDFium Sentinel 736"
NOTE_SENTINEL = "Encrypted backup restore sentinel 736"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
ZIP_MAGIC = b"PK\x03\x04"
READY_TIMEOUT_S = 120.0
APP_READY_TIMEOUT_S = 30.0
HTTP_TIMEOUT_S = 180.0


def _fail_unless(cond: bool, message: str) -> None:
    if not cond:
        raise SystemExit(message)


class StageTimer:
    """Records and prints wall-clock durations for each verification stage."""

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.entries: list[tuple[str, float]] = []

    def run(self, name: str, fn: Callable[[], Any]) -> Any:
        t0 = time.monotonic()
        print(f"== {name}", flush=True)
        out = fn()
        elapsed = time.monotonic() - t0
        self.entries.append((name, elapsed))
        print(f"   ok ({elapsed:.2f} s)", flush=True)
        return out

    def summary(self) -> None:
        for name, elapsed in self.entries:
            print(f"{elapsed:7.2f} s  {name}")
        print(f"{time.monotonic() - self.started:7.2f} s  total", flush=True)


def make_minimal_pdf(text: str) -> bytes:
    """Builds a valid 1-page PDF 1.4 containing text with an exact xref table."""
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []

    def add_obj(body: str) -> None:
        offsets.append(len(buf))
        buf.extend(f"{len(offsets)} 0 obj\n{body}\nendobj\n".encode("ascii"))

    add_obj("<< /Type /Catalog /Pages 2 0 R >>")
    add_obj("<< /Type /Pages /Kids [4 0 R] /Count 1 >>")
    add_obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    stream = f"BT /F1 12 Tf 72 700 Td ({safe}) Tj ET"
    add_obj(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>"
    )
    add_obj(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    xref = len(buf)
    buf.extend(f"xref\n0 {len(offsets) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(f"trailer\n<< /Size {len(offsets) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    return bytes(buf)


def make_minimal_wav(samples: int = 3200, sample_rate: int = 16000) -> bytes:
    """Builds a valid 16-bit mono PCM WAV clip in memory."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * samples)
    return buf.getvalue()


def encode_multipart(
    fields: dict[str, str],
    files: list[tuple[str, str, str, bytes]],
) -> tuple[bytes, str]:
    """Encodes fields and binary files into a multipart/form-data payload."""
    boundary = f"tona-e2e-{secrets.token_hex(12)}"
    out = bytearray()
    for name, value in fields.items():
        out.extend(f"--{boundary}\r\n".encode("ascii"))
        out.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("ascii"))
        out.extend(value.encode("utf-8"))
        out.extend(b"\r\n")
    for field_name, filename, content_type, data in files:
        out.extend(f"--{boundary}\r\n".encode("ascii"))
        out.extend(f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode("ascii"))
        out.extend(f"Content-Type: {content_type}\r\n\r\n".encode("ascii"))
        out.extend(data)
        out.extend(b"\r\n")
    out.extend(f"--{boundary}--\r\n".encode("ascii"))
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def parse_sse_events(lines: Iterable[bytes]) -> list[tuple[str, dict[str, Any]]]:
    """Parses server-sent event lines into (event_name, json_payload) pairs."""
    events: list[tuple[str, dict[str, Any]]] = []
    event_name = "message"
    data_lines: list[str] = []
    for raw in lines:
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line:
            if data_lines:
                events.append((event_name, json.loads("\n".join(data_lines))))
                event_name = "message"
                data_lines = []
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())
    if data_lines:
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _http_call(
    base_url: str,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = HTTP_TIMEOUT_S,
) -> tuple[int, dict[str, str], bytes]:
    parsed = urllib.parse.urlsplit(base_url)
    conn = http.client.HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, data
    finally:
        conn.close()


class AppClient:
    """HTTP client for tona-app that handles loopback guard headers and session cookies."""

    def __init__(self, base_url: str, timeout: float = HTTP_TIMEOUT_S) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.cookie: str = ""

    def _headers(self, method: str, content_type: str | None = None) -> dict[str, str]:
        hdrs = {"X-Tona-App": "1", "Sec-Fetch-Site": "same-origin"}
        if method not in ("GET", "HEAD"):
            hdrs["Origin"] = self.base_url
        if content_type:
            hdrs["Content-Type"] = content_type
        if self.cookie:
            hdrs["Cookie"] = self.cookie
        return hdrs

    def request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        content_type: str | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        hdrs = self._headers(method, content_type)
        status, resp_hdrs, data = _http_call(self.base_url, method, path, body=body, headers=hdrs, timeout=self.timeout)
        if "set-cookie" in resp_hdrs:
            pair = resp_hdrs["set-cookie"].split(";", 1)[0].strip()
            if "=" in pair and pair.split("=", 1)[1]:
                self.cookie = pair
        return status, resp_hdrs, data

    def json_request(self, method: str, path: str, payload: Any | None = None) -> tuple[int, dict[str, str], Any]:
        raw = json.dumps(payload).encode("utf-8") if payload is not None else None
        ctype = "application/json" if raw is not None else None
        status, hdrs, data = self.request(method, path, body=raw, content_type=ctype)
        parsed = json.loads(data.decode("utf-8")) if data else None
        return status, hdrs, parsed

    def stream_sse(self, path: str, payload: dict[str, Any]) -> tuple[int, str, list[tuple[str, dict[str, Any]]]]:
        parsed_url = urllib.parse.urlsplit(self.base_url)
        conn = http.client.HTTPConnection(parsed_url.hostname or "127.0.0.1", parsed_url.port, timeout=self.timeout)
        try:
            body = json.dumps(payload).encode("utf-8")
            hdrs = self._headers("POST", "application/json")
            hdrs["Accept"] = "text/event-stream"
            conn.request("POST", path, body=body, headers=hdrs)
            resp = conn.getresponse()
            ctype = resp.getheader("Content-Type") or ""
            if resp.status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")
                raise SystemExit(f"SSE POST {path} returned HTTP {resp.status}: {err_body}")
            lines = list(iter(resp.readline, b""))
            return resp.status, ctype, parse_sse_events(lines)
        finally:
            conn.close()


def wait_server_ready(server_url: str, api_key: str, timeout_s: float = READY_TIMEOUT_S) -> dict[str, Any]:
    """Polls tona-server GET /status until ready is true."""
    deadline = time.monotonic() + timeout_s
    hdrs = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    last_err = ""
    while time.monotonic() < deadline:
        try:
            status, _, data = _http_call(server_url, "GET", "/status", headers=hdrs, timeout=3.0)
            if status == 200:
                info = json.loads(data.decode("utf-8"))
                if info.get("ready"):
                    return info
                last_err = f"not ready yet: {info}"
            else:
                last_err = f"HTTP {status}"
        except (OSError, http.client.HTTPException, ValueError) as exc:
            last_err = str(exc)
        time.sleep(0.25)
    raise SystemExit(f"tona-server not ready after {timeout_s:.0f} s ({last_err})")


def wait_app_ready(app_url: str, timeout_s: float = APP_READY_TIMEOUT_S) -> None:
    """Polls tona-app GET / until it answers HTTP 200."""
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            status, _, _ = _http_call(app_url, "GET", "/", timeout=3.0)
            if status == 200:
                return
            last_err = f"HTTP {status}"
        except (OSError, http.client.HTTPException) as exc:
            last_err = str(exc)
        time.sleep(0.2)
    raise SystemExit(f"tona-app not ready after {timeout_s:.0f} s ({last_err})")


def check_health_and_session(client: AppClient, app_token: str, server_url: str) -> dict[str, Any]:
    """Authenticates via POST /api/session and verifies GET /api/status sees the live engine."""
    status, _, _ = client.json_request("POST", "/api/session", {"token": app_token})
    _fail_unless(status == 204 and bool(client.cookie), f"POST /api/session failed: status={status}")
    status, _, body = client.json_request("GET", "/api/status")
    _fail_unless(status == 200 and isinstance(body, dict), f"GET /api/status failed: status={status}, body={body}")
    eng = body.get("status") or {}
    _fail_unless(bool(eng.get("running")) and not eng.get("loading"), f"engine not ready: {body}")
    _fail_unless(bool(eng.get("model")), f"status missing loaded model name: {body}")
    _fail_unless(body.get("url") == server_url.rstrip("/"), f"engine url mismatch: {body.get('url')!r}")
    print(f"   connected to {eng.get('model')} (n_ctx={eng.get('n_ctx')})")
    return body


def check_streaming_chat(client: AppClient) -> tuple[str, str]:
    """Creates a chat, streams a real completion over SSE, and verifies persisted messages."""
    status, _, chat = client.json_request("POST", "/api/chats", {"title": "Full-stack E2E"})
    _fail_unless(status == 201 and isinstance(chat, dict) and bool(chat.get("id")), f"POST /api/chats failed: {chat}")
    chat_id = str(chat["id"])
    prompt = "Say hello."
    _, ctype, events = client.stream_sse(
        f"/api/chats/{chat_id}/messages",
        {"content": prompt, "reasoning_effort": "off"},
    )
    _fail_unless("text/event-stream" in ctype, f"expected text/event-stream, got {ctype!r}")
    names = [name for name, _ in events]
    _fail_unless("error" not in names, f"SSE stream emitted error event: {events}")
    _fail_unless("start" in names and "done" in names, f"SSE stream missing start/done: {names}")
    delta_text = "".join(p.get("text", "") + p.get("reasoning", "") for n, p in events if n == "delta")
    _fail_unless(bool(delta_text.strip()), f"SSE stream produced no non-empty deltas: {events}")

    status, _, stored = client.json_request("GET", f"/api/chats/{chat_id}")
    _fail_unless(status == 200 and isinstance(stored, dict), f"GET /api/chats/{chat_id} failed: {status}")
    msgs = stored.get("messages") or []
    _fail_unless(len(msgs) >= 2 and msgs[0].get("role") == "user", f"persisted user message missing: {msgs}")
    _fail_unless(msgs[0].get("content") == prompt, f"persisted user prompt mismatch: {msgs[0]}")
    assistant = msgs[-1]
    reply = str(assistant.get("content") or assistant.get("reasoning") or "")
    _fail_unless(assistant.get("role") == "assistant" and bool(reply), f"persisted assistant reply missing: {msgs}")
    print(f"   chat {chat_id}: streamed {len(delta_text)} chars, persisted {len(msgs)} messages")
    return chat_id, reply


def check_pdf_upload_and_render(client: AppClient) -> str:
    """Uploads a 1-page PDF, verifies sandboxed PDFium text extraction and PNG page rendering."""
    pdf_bytes = make_minimal_pdf(PDF_SENTINEL)
    payload = {"filename": "sentinel-736.pdf", "content_base64": base64.b64encode(pdf_bytes).decode("ascii")}
    status, _, body = client.json_request("POST", "/api/documents", payload)
    _fail_unless(status == 201 and isinstance(body, dict), f"POST /api/documents failed: status={status}, body={body}")
    doc = body.get("document") or {}
    doc_id = str(doc.get("id") or "")
    _fail_unless(bool(doc_id) and doc.get("state") != "failed", f"PDF ingest failed: {doc}")
    _fail_unless(doc.get("page_count") == 1, f"expected page_count=1, got {doc.get('page_count')}")
    extracted = "\n".join(str(p.get("text") or "") for p in (doc.get("pages") or []))
    _fail_unless(PDF_SENTINEL in extracted, f"PDFium text missing sentinel: {extracted!r}")

    status, hdrs, png_bytes = client.request("GET", f"/api/documents/{doc_id}/page/1")
    _fail_unless(status == 200, f"GET /api/documents/{doc_id}/page/1 failed: status={status}")
    _fail_unless("image/png" in hdrs.get("content-type", ""), f"unexpected content-type: {hdrs.get('content-type')!r}")
    _fail_unless(png_bytes.startswith(PNG_MAGIC) and len(png_bytes) >= 100, f"invalid PNG ({len(png_bytes)} bytes)")
    print(f"   document {doc_id}: extracted sentinel text, rendered page 1 ({len(png_bytes)} byte PNG)")
    return doc_id


def _create_and_verify_backup(client: AppClient, passphrase: str) -> tuple[str, bytes]:
    status, hdrs, archive = client.request(
        "POST",
        "/api/backup/create",
        body=json.dumps({"mode": "download", "passphrase": passphrase}).encode("utf-8"),
        content_type="application/json",
    )
    fname = hdrs.get("x-backup-filename", "")
    _fail_unless(status == 200 and fname.endswith(".tona-backup"), f"backup create failed: {status} {fname!r}")
    _fail_unless(bool(archive) and not archive.startswith(ZIP_MAGIC), f"backup not encrypted ({len(archive)} bytes)")
    v_body, v_ctype = encode_multipart(
        {"passphrase": passphrase}, [("file", fname, "application/octet-stream", archive)]
    )
    status, _, v_raw = client.request("POST", "/api/backup/verify", body=v_body, content_type=v_ctype)
    v_json = json.loads(v_raw.decode("utf-8")) if v_raw else {}
    _fail_unless(status == 200 and bool(v_json.get("encrypted")), f"backup verify failed: {status} {v_json}")
    return fname, archive


def _verify_restored_workspace(client: AppClient, chat_id: str, note_path: str, doc_id: str) -> None:
    status, _, restored_chat = client.json_request("GET", f"/api/chats/{chat_id}")
    _fail_unless(status == 200 and len((restored_chat or {}).get("messages") or []) >= 2, f"chat missing: {status}")
    status, _, restored_note = client.json_request("GET", f"/api/notes/page?path={urllib.parse.quote(note_path)}")
    _fail_unless(
        status == 200 and NOTE_SENTINEL in str((restored_note or {}).get("text") or ""), f"note missing: {status}"
    )
    status, _, restored_doc = client.json_request("GET", f"/api/documents/{doc_id}")
    _fail_unless(
        status == 200 and (restored_doc or {}).get("document", {}).get("id") == doc_id, f"doc missing: {status}"
    )


def check_encrypted_backup_restore(client: AppClient, chat_id: str, doc_id: str) -> None:
    """Creates an encrypted .tona-backup, deletes data, restores live, and verifies recovery."""
    status, _, note = client.json_request(
        "POST", "/api/notes/pages", {"parent": "", "name": "BackupSentinel", "text": NOTE_SENTINEL}
    )
    _fail_unless(status == 201 and isinstance(note, dict) and bool(note.get("path")), f"note create failed: {note}")
    note_path = str(note["path"])

    passphrase = secrets.token_hex(16)
    fname, archive = _create_and_verify_backup(client, passphrase)

    del_chat, _, _ = client.request("DELETE", f"/api/chats/{chat_id}")
    del_note, _, _ = client.json_request("POST", "/api/notes/delete", {"path": note_path, "children": False})
    _fail_unless(del_chat == 204 and del_note == 200, f"delete failed: chat={del_chat}, note={del_note}")

    chat_gone, _, _ = client.request("GET", f"/api/chats/{chat_id}")
    note_gone, _, _ = client.request("GET", f"/api/notes/page?path={urllib.parse.quote(note_path)}")
    _fail_unless(chat_gone == 404 and note_gone == 404, f"deleted records still visible: {chat_gone}, {note_gone}")

    r_body, r_ctype = encode_multipart(
        {"passphrase": passphrase, "confirm": "true"},
        [("file", fname, "application/octet-stream", archive)],
    )
    status, _, r_raw = client.request("POST", "/api/backup/restore", body=r_body, content_type=r_ctype)
    r_json = json.loads(r_raw.decode("utf-8")) if r_raw else {}
    _fail_unless(
        status == 200 and bool(r_json.get("ok")) and bool(r_json.get("encrypted")), f"restore failed: {r_json}"
    )
    _verify_restored_workspace(client, chat_id, note_path, doc_id)
    print(f"   restored {r_json.get('restored_files')} files from {fname} ({len(archive)} bytes)")


def check_audio_endpoint(server_url: str, api_key: str, client: AppClient) -> None:
    """Verifies real native Parakeet transcription on tona-server and proxy wiring through tona-app."""
    wav_bytes = make_minimal_wav(samples=12800, sample_rate=16000)
    body, ctype = encode_multipart({}, [("file", "clip.wav", "audio/wav", wav_bytes)])
    srv_hdrs = {"Content-Type": ctype}
    if api_key:
        srv_hdrs["Authorization"] = f"Bearer {api_key}"
    status, _, raw = _http_call(server_url, "POST", "/v1/audio/transcriptions", body=body, headers=srv_hdrs)
    parsed = json.loads(raw.decode("utf-8")) if raw else {}
    text = str(parsed.get("text") or "")
    _fail_unless(status == 200 and "hello" in text.lower(), f"native transcription got {status}: {parsed}")

    bad_body, bad_ctype = encode_multipart({}, [("file", "broken.wav", "audio/wav", b"NOT_A_VALID_WAV")])
    bad_hdrs = {"Content-Type": bad_ctype}
    if api_key:
        bad_hdrs["Authorization"] = f"Bearer {api_key}"
    bad_status, _, bad_raw = _http_call(server_url, "POST", "/v1/audio/transcriptions", body=bad_body, headers=bad_hdrs)
    _fail_unless(bad_status == 400, f"corrupt WAV expected 400 from native decoder, got {bad_status}: {bad_raw!r}")

    app_status, _, app_raw = client.request("POST", "/api/audio/transcriptions", body=body, content_type=ctype)
    app_json = json.loads(app_raw.decode("utf-8")) if app_raw else {}
    app_text = str(app_json.get("text") or "")
    _fail_unless(app_status == 200 and "hello" in app_text.lower(), f"app audio proxy got {app_status}: {app_json}")
    print(f"   native Parakeet transcribed {text!r}, corrupt WAV rejected (400), app proxy returned {app_text!r}")


def build_e2e_gguf(out_path: Path) -> Path:
    """Delegates compact synthetic GGUF generation to tools/mini_model/e2e_gguf.py."""
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from mini_model import e2e_gguf

    return e2e_gguf.build_e2e_gguf(out_path)


def build_e2e_audio_gguf(out_path: Path) -> Path:
    """Delegates tiny synthetic Parakeet GGUF generation to tools/mini_model/e2e_parakeet_gguf.py."""
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from mini_model import e2e_parakeet_gguf

    return e2e_parakeet_gguf.build_mini_parakeet_gguf(out_path)


def _read_secret_file(path: str | None) -> str:
    if not path:
        return ""
    return Path(path).read_text(encoding="utf-8").strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build-model", default="", help="write compact deterministic E2E GGUF to this path and exit")
    ap.add_argument("--build-audio-model", default="", help="write tiny synthetic Parakeet GGUF to this path and exit")
    ap.add_argument("--server-url", default="", help="tona-server base URL (http://127.0.0.1:PORT)")
    ap.add_argument("--app-url", default="", help="tona-app base URL (http://127.0.0.1:PORT)")
    ap.add_argument("--app-token-file", default="", help="path to tona-app sign-in token file")
    ap.add_argument("--api-key-file", default="", help="optional path to tona-server API key file")
    args = ap.parse_args(argv)

    if args.build_model:
        out = build_e2e_gguf(Path(args.build_model))
        print(out)
        return 0
    if args.build_audio_model:
        out = build_e2e_audio_gguf(Path(args.build_audio_model))
        print(out)
        return 0

    _fail_unless(bool(args.server_url) and bool(args.app_url) and bool(args.app_token_file), "missing required URLs")
    app_token = _read_secret_file(args.app_token_file)
    api_key = _read_secret_file(args.api_key_file)
    _fail_unless(bool(app_token), "app token file is empty")

    timer = StageTimer()
    client = AppClient(args.app_url)
    timer.run(
        "wait for tona-server and tona-app",
        lambda: (wait_server_ready(args.server_url, api_key), wait_app_ready(args.app_url)),
    )
    timer.run("health and engine session", lambda: check_health_and_session(client, app_token, args.server_url))
    chat_id, _ = timer.run("streaming chat and persistence", lambda: check_streaming_chat(client))
    doc_id = timer.run("PDF upload, sandboxed PDFium extract and render", lambda: check_pdf_upload_and_render(client))
    timer.run("encrypted backup and live restore", lambda: check_encrypted_backup_restore(client, chat_id, doc_id))
    timer.run("native audio transcription wiring", lambda: check_audio_endpoint(args.server_url, api_key, client))
    timer.summary()
    print("full-stack integration test: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
