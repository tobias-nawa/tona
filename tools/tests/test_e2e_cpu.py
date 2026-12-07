# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The parts of tools/e2e_cpu.py that need no build: the catalog, the signed release, the servers, the checks of the
running server and the order of the steps. The two programs and the model are replaced by small stand-ins; the real
run is the CI job `e2e-cpu` (and the steps in engine-macos and engine-windows)."""

import json
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import e2e_cpu
import minisign_py


class Answer(BaseHTTPRequestHandler):
    """A server that answers /status and the chat request as the test needs."""

    ready = True
    reply: ClassVar[dict] = {"choices": [{"message": {"content": "hi there"}}], "usage": {"completion_tokens": 3}}

    def log_message(self, *args: object) -> None:
        pass

    def _send(self, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self._send({"ready": type(self).ready})

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["content-length"]))
        self._send(type(self).reply)


@pytest.fixture
def server():
    handler = type("H", (Answer,), {"ready": True, "reply": dict(Answer.reply)})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, handler
    srv.shutdown()
    srv.server_close()


def test_stage_prints_and_sums_the_steps(capsys: pytest.CaptureFixture) -> None:
    stage = e2e_cpu.Stage()
    assert stage.run("one", lambda: 7) == 7
    stage.summary()
    out = capsys.readouterr().out
    assert "== one" in out and "total" in out and [n for n, _ in stage.times] == ["one"]


def test_sha256_and_ports(tmp_path: Path) -> None:
    f = tmp_path / "f"
    f.write_bytes(b"abc")
    assert e2e_cpu.sha256_of(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    port = e2e_cpu.free_port()
    assert not e2e_cpu.port_open(port)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Answer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert e2e_cpu.port_open(port)
    finally:
        srv.shutdown()
        srv.server_close()


def test_catalog_adds_the_mini_model_to_the_real_one(tmp_path: Path) -> None:
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x" * 10)
    text = e2e_cpu.write_catalog(tmp_path, model).read_text()
    assert text.startswith((e2e_cpu.ROOT / "toolchain" / "models.toml").read_text())
    assert f"[{e2e_cpu.MODEL_ID}]" in text and "size = 10" in text and e2e_cpu.sha256_of(model) in text


def test_release_has_manifest_signature_and_files(tmp_path: Path) -> None:
    build = tmp_path / "build"
    build.mkdir()
    for name in (f"tona{e2e_cpu.EXE}", f"tona-server{e2e_cpu.EXE}"):
        (build / name).write_bytes(b"program " + name.encode())
    web = tmp_path / "web"
    key = minisign_py.Key()
    e2e_cpu.make_release(web, build, key)
    latest = web / "rel" / "latest" / "download"
    manifest = json.loads((latest / "manifest.json").read_text())
    assert manifest["version"] == e2e_cpu.VERSION
    sig = (latest / "manifest.json.minisig").read_text().splitlines()
    assert sig[2] == f"trusted comment: tona schema=1 seq={manifest['seq']} version={e2e_cpu.VERSION}"
    assert (web / "rel" / "download" / f"v{e2e_cpu.VERSION}" / f"tona{e2e_cpu.EXE}").is_file()


def test_serve_gives_the_files_of_the_directory(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello")
    srv, port = e2e_cpu.serve(tmp_path)
    try:
        import urllib.request

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/a.txt", timeout=5) as r:
            assert r.read() == b"hello"
    finally:
        srv.shutdown()


def test_run_returns_the_output_and_stops_on_a_failing_program(capsys: pytest.CaptureFixture) -> None:
    ok = [sys.executable, "-c", "print('out')"]
    assert e2e_cpu.run(ok, {}, "ok").strip() == "out"
    with pytest.raises(SystemExit, match="boom failed with exit code 3"):
        e2e_cpu.run([sys.executable, "-c", "import sys; sys.exit(3)"], {}, "boom")
    capsys.readouterr()


def test_wait_ready_sees_a_ready_server(server, tmp_path: Path) -> None:
    srv, _ = server
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        e2e_cpu.wait_ready(srv.server_address[1], proc, tmp_path / "log")
    finally:
        proc.kill()
        proc.wait()


def test_wait_ready_reports_a_server_that_ended(tmp_path: Path) -> None:
    log = tmp_path / "log"
    log.write_text("it crashed")
    proc = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(5)"])
    proc.wait()
    with pytest.raises(SystemExit, match="ended with exit code 5 before it was ready:\nit crashed"):
        e2e_cpu.wait_ready(e2e_cpu.free_port(), proc, log)


def test_wait_ready_gives_up(server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    srv, handler = server
    handler.ready = False
    log = tmp_path / "log"
    log.write_text("")
    monkeypatch.setattr(e2e_cpu, "READY_SECONDS", 1)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        with pytest.raises(SystemExit, match="not ready after 1 s"):
            e2e_cpu.wait_ready(srv.server_address[1], proc, log)
    finally:
        proc.kill()
        proc.wait()


def test_chat_takes_a_real_answer_and_refuses_an_empty_one(server, capsys: pytest.CaptureFixture) -> None:
    srv, handler = server
    port = srv.server_address[1]
    assert e2e_cpu.chat(port) == "hi there"
    handler.reply = {"choices": [{"message": {"content": "  "}}], "usage": {"completion_tokens": 3}}
    with pytest.raises(SystemExit, match="answer is empty"):
        e2e_cpu.chat(port)
    handler.reply = {"choices": [{"message": {"content": "x"}}], "usage": {"completion_tokens": 0}}
    with pytest.raises(SystemExit, match="no token was generated"):
        e2e_cpu.chat(port)
    capsys.readouterr()


def test_stop_ends_the_server_and_notices_one_that_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    e2e_cpu.stop(proc, e2e_cpu.free_port())
    assert proc.poll() is not None
    monkeypatch.setattr(e2e_cpu, "STOP_SECONDS", 1)
    monkeypatch.setattr(e2e_cpu.signal, "SIGTERM", e2e_cpu.signal.SIGCONT, raising=False)
    monkeypatch.setattr(e2e_cpu, "WINDOWS", False)
    stubborn = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    with pytest.raises(SystemExit, match="did not end within 1 s"):
        e2e_cpu.stop(stubborn, e2e_cpu.free_port())
    stubborn.wait()


def test_stop_notices_an_open_port(server, monkeypatch: pytest.MonkeyPatch) -> None:
    srv, _ = server
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    monkeypatch.setattr(e2e_cpu, "port_open", lambda _port: True)
    monkeypatch.setattr(e2e_cpu.time, "sleep", lambda _s: None)
    with pytest.raises(SystemExit, match="is still open after the stop"):
        e2e_cpu.stop(proc, srv.server_address[1])


def test_environment_keeps_everything_inside_the_work_directory(tmp_path: Path) -> None:
    env = e2e_cpu.environment(tmp_path, 1111, 2222)
    assert env["HOME"] == str(tmp_path / "home") and env["TONA_INSTALL_DIR"] == str(tmp_path / "install")
    assert env["TONA_UPDATE_BASE"] == "http://127.0.0.1:1111/rel"
    assert env["TONA_E2E_MODEL_BASE"] == "http://127.0.0.1:2222/hub"


def test_build_configures_with_the_test_key_and_builds_both_programs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(e2e_cpu.subprocess, "run", lambda cmd, **_kw: calls.append(cmd))
    key = minisign_py.Key()
    e2e_cpu.build(tmp_path, tmp_path / "b", key, tmp_path / "models.toml", ["-DX=1"])
    assert f"-DTONA_E2E_PUBLIC_KEY={key.public_line}" in calls[0] and "-DX=1" in calls[0]
    assert calls[1][-2:] == ["tona", "tona-server"]


def test_main_runs_the_steps_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every outside step is replaced; the order and the checks between them are the code under test."""
    steps: list[str] = []
    work = tmp_path / "work"
    model = tmp_path / "m.gguf"
    model.write_bytes(b"model")
    exe = f"tona{e2e_cpu.EXE}"

    def fake_run(cmd: list[str], env: dict[str, str], what: str, timeout: int = 300) -> str:
        steps.append(what)
        if what == "tona setup":
            installed = work / "install" / "current" / "bin"
            installed.mkdir(parents=True)
            (installed / exe).write_text("")
            (installed / f"tona-server{e2e_cpu.EXE}").write_text("")
            return "installed version " + e2e_cpu.VERSION
        if what == "tona uninstall":
            for sub in ("current", "models"):
                shutil.rmtree(work / "install" / sub, ignore_errors=True)
        return ""

    class FakeProc:
        pid = 1

        def __init__(self, *_a: object, **_kw: object) -> None:
            pass

        def poll(self) -> None:
            return None

    monkeypatch.setattr(e2e_cpu.mini_token_check, "build_model", lambda *_a: str(model))
    monkeypatch.setattr(e2e_cpu, "build", lambda *a: steps.append("build"))
    monkeypatch.setattr(e2e_cpu, "make_release", lambda *a: steps.append("release"))
    monkeypatch.setattr(e2e_cpu, "run", fake_run)
    monkeypatch.setattr(e2e_cpu, "wait_ready", lambda *a: steps.append("ready"))
    monkeypatch.setattr(e2e_cpu, "chat", lambda *a: steps.append("chat"))
    monkeypatch.setattr(e2e_cpu, "stop", lambda *a: steps.append("stop"))
    monkeypatch.setattr(e2e_cpu.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(sys, "argv", ["e2e_cpu.py", "--work", str(work)])
    assert e2e_cpu.main() == 0
    assert steps == ["build", "release", "tona setup", "ready", "chat", "stop", "tona uninstall"]


def test_main_refuses_a_setup_that_installed_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "m.gguf"
    model.write_bytes(b"model")
    monkeypatch.setattr(e2e_cpu.mini_token_check, "build_model", lambda *_a: str(model))
    monkeypatch.setattr(e2e_cpu, "build", lambda *a: None)
    monkeypatch.setattr(e2e_cpu, "make_release", lambda *a: None)
    monkeypatch.setattr(e2e_cpu, "run", lambda *a, **kw: "nothing")
    monkeypatch.setattr(sys, "argv", ["e2e_cpu.py", "--work", str(tmp_path / "w")])
    with pytest.raises(SystemExit, match="did not report the installed release"):
        e2e_cpu.main()
