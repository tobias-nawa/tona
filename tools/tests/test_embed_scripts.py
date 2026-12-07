# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/embed_{api_check,compare,corpus,reference}.py."""

from __future__ import annotations

import base64
import importlib.util
import json
import struct
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeEmbedHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path == "/tokenize":
            tokens = [ord(c) for c in body["content"]] + [0]
            self._send(200, {"tokens": tokens})
            return
        if self.path == "/v1/embeddings":
            inp = body.get("input")
            if isinstance(inp, str):
                texts = [inp]
            elif isinstance(inp, list) and inp and all(isinstance(x, str) for x in inp):
                texts = inp
            else:
                self._send(400, {"error": {"message": "bad input"}})
                return
            fmt = body.get("encoding_format", "float")
            data = []
            for i, text in enumerate(texts):
                vec = [float(len(text) + 1), float(i + 1), 0.5, 0.25]
                emb = base64.b64encode(struct.pack("<4f", *vec)).decode("ascii") if fmt == "base64" else vec
                data.append({"object": "embedding", "index": i, "embedding": emb})
            self._send(
                200,
                {"object": "list", "data": data, "usage": {"prompt_tokens": len(texts), "total_tokens": len(texts)}},
            )
            return
        self._send(404, {"error": "not found"})

    def _send(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def start_stub():
    server = HTTPServer(("127.0.0.1", 0), FakeEmbedHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_embed_compare(tmp_path: Path, monkeypatch) -> None:
    mod = load_script("embed_compare")
    a_vec = tmp_path / "a.jsonl"
    b_vec = tmp_path / "b.jsonl"
    c_vec = tmp_path / "c.jsonl"
    a_vec.write_text(json.dumps({"i": 0, "embedding": [1.0, 0.0]}) + "\n", encoding="utf-8")
    b_vec.write_text(json.dumps({"i": 0, "embedding": [1.0, 0.0]}) + "\n", encoding="utf-8")
    c_vec.write_text(json.dumps({"i": 0, "embedding": [0.0, 1.0]}) + "\n", encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["embed_compare.py", str(a_vec), str(b_vec)])
    assert mod.main() == 0
    monkeypatch.setattr(sys, "argv", ["embed_compare.py", str(a_vec), str(c_vec), "--min-cos", "0.99"])
    assert mod.main() == 1

    a_ids = tmp_path / "a_ids.jsonl"
    b_ids = tmp_path / "b_ids.jsonl"
    c_ids = tmp_path / "c_ids.jsonl"
    a_ids.write_text(json.dumps({"i": 0, "ids": [1, 2, 3]}) + "\n", encoding="utf-8")
    b_ids.write_text(json.dumps({"i": 0, "ids": [1, 2, 3]}) + "\n", encoding="utf-8")
    c_ids.write_text(json.dumps({"i": 0, "ids": [1, 9, 3]}) + "\n", encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["embed_compare.py", "--ids", str(a_ids), str(b_ids)])
    assert mod.main() == 0
    monkeypatch.setattr(sys, "argv", ["embed_compare.py", "--ids", str(a_ids), str(c_ids)])
    assert mod.main() == 1


def test_embed_corpus(tmp_path: Path, monkeypatch) -> None:
    mod = load_script("embed_corpus")
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    (repo / "a.txt").write_text("line1\nline2\nline3\n", encoding="utf-8")
    (repo / "b.txt").write_text("hello world\n", encoding="utf-8")
    (repo / "bin.dat").write_bytes(b"\x00\x01\x02")
    (repo / "bad.txt").write_bytes(b"\xff\xfe\xfd")
    (repo / "empty.txt").write_text("   \n", encoding="utf-8")
    (repo / "data").mkdir()
    (repo / "data/skip.txt").write_text("ignored\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

    out = tmp_path / "chunks.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        ["embed_corpus.py", "--repo", str(repo), "--rev", "HEAD", "--files", "2", "--max-chars", "10", str(out)],
    )
    assert mod.main() == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(r.startswith("a.txt\n") for r in rows)
    assert any(r.startswith("b.txt\n") for r in rows)
    assert not any(r.startswith("data/") for r in rows)


def test_embed_api_check_and_reference(tmp_path: Path, monkeypatch) -> None:
    api_mod = load_script("embed_api_check")
    ref_mod = load_script("embed_reference")
    texts_file = tmp_path / "texts.jsonl"
    texts_file.write_text(
        "\n".join(json.dumps(t) for t in ["alpha", "beta", "gamma", "delta"]) + "\n", encoding="utf-8"
    )

    server, url = start_stub()
    try:
        out_api = tmp_path / "api_vecs.jsonl"
        monkeypatch.setattr(
            sys, "argv", ["embed_api_check.py", "--url", url, "--in", str(texts_file), "--out", str(out_api)]
        )
        assert api_mod.main() == 0
        assert len(out_api.read_text(encoding="utf-8").splitlines()) == 4

        out_ref = tmp_path / "ref_vecs.jsonl"
        out_ids = tmp_path / "ref_ids.jsonl"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "embed_reference.py",
                "--url",
                url,
                "--in",
                str(texts_file),
                "--out",
                str(out_ref),
                "--ids-out",
                str(out_ids),
            ],
        )
        assert ref_mod.main() == 0
        assert len(out_ref.read_text(encoding="utf-8").splitlines()) == 4
        assert len(out_ids.read_text(encoding="utf-8").splitlines()) == 4

        monkeypatch.setattr(
            sys,
            "argv",
            ["embed_reference.py", "--url", url, "--in", str(texts_file), "--batch", "2", "--repeat", "2"],
        )
        assert ref_mod.main() == 0
    finally:
        server.shutdown()
        server.server_close()
