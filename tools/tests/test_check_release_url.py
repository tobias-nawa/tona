# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""tools/check_release_url.py against a loopback server with a throw-away key."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_release_url as crl
import minisign_py


def serve(files: dict[str, bytes]):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = files.get(self.path)
            self.send_response(200 if body is not None else 404)
            self.end_headers()
            self.wfile.write(body or b"")

        def log_message(self, *args: object) -> None:
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def keys_dir(tmp_path: Path, key: minisign_py.Key, name: str = "keys") -> Path:
    (tmp_path / name).mkdir()
    (tmp_path / name / "t.pub").write_text(f"untrusted comment: test\n{key.public_line}\n", encoding="utf-8")
    return tmp_path / name


def release(key: minisign_py.Key, version: str) -> dict[str, bytes]:
    manifest = json.dumps({"version": version}).encode()
    sig = key.sign(manifest, f"tona schema=1 seq=1 version={version}")
    base = f"/download/v{version}"
    return {base + "/manifest.json": manifest, base + "/manifest.json.minisig": sig.encode()}


def run(files: dict[str, bytes], keys: Path, version: str) -> str:
    srv = serve(files)
    try:
        return crl.check(f"http://127.0.0.1:{srv.server_port}", version, keys)
    finally:
        srv.shutdown()


def test_valid_release(tmp_path: Path) -> None:
    key = minisign_py.Key()
    assert "version=1.0.0-rc.3" in run(release(key, "1.0.0-rc.3"), keys_dir(tmp_path, key), "1.0.0-rc.3")


def test_unknown_key_and_tampered_manifest(tmp_path: Path) -> None:
    key = minisign_py.Key()
    files = release(key, "1.0.0")
    with pytest.raises(crl.CheckError, match="not a release key"):
        run(files, keys_dir(tmp_path, minisign_py.Key(), "other"), "1.0.0")
    files["/download/v1.0.0/manifest.json"] = json.dumps({"version": "9.9.9"}).encode()
    with pytest.raises(crl.CheckError, match="does not match"):
        run(files, keys_dir(tmp_path, key), "1.0.0")


def test_missing_release_names_the_address(tmp_path: Path) -> None:
    key = minisign_py.Key()
    with pytest.raises(crl.CheckError, match=r"/download/v2\.0\.0/manifest\.json\.minisig"):
        run({}, keys_dir(tmp_path, key), "2.0.0")


def test_real_release_keys_load() -> None:
    assert len(crl.load_keys(crl.ROOT / "release")) == 2
