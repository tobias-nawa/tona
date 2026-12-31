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
import e2e_lifecycle
import minisign_py

PLAN = json.dumps({"room": {"ram_limit_gb": 48, "vram_limit_gb": 0}})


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
    assert not e2e_lifecycle.port_open(port)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Answer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert e2e_lifecycle.port_open(port)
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
    versioned = web / "rel" / "download" / f"v{e2e_cpu.VERSION}"
    manifest = json.loads((versioned / "manifest.json").read_text())
    assert manifest["version"] == e2e_cpu.VERSION and "-" in e2e_cpu.VERSION
    sig = (versioned / "manifest.json.minisig").read_text().splitlines()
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


def get(port: int, path: str) -> tuple[int, bytes, str | None]:
    """Status, body and Location of one request, redirects not followed."""
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", path)
    res = conn.getresponse()
    out = (res.status, res.read(), res.getheader("Location"))
    conn.close()
    return out


def test_mock_github_serves_latest_only_for_stable_releases(tmp_path: Path) -> None:
    for version in ("1.0.0-rc.3", "0.9.0", "0.10.0", "0.10.1-rc.1"):
        d = tmp_path / "rel" / "download" / f"v{version}"
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(version)
    srv, port = e2e_cpu.serve(tmp_path)
    try:
        status, _, where = get(port, "/rel/latest/download/manifest.json")
        assert (status, where) == (302, "/rel/download/v0.10.0/manifest.json")  # 0.10 is newer than 0.9
        assert get(port, "/rel/download/v0.10.0/manifest.json")[0] == 302
    finally:
        srv.shutdown()


def test_mock_github_has_no_latest_while_only_prereleases_exist(tmp_path: Path) -> None:
    d = tmp_path / "rel" / "download" / "v1.0.0-rc.3"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text("rc")
    srv, port = e2e_cpu.serve(tmp_path)
    try:
        assert get(port, "/rel/latest/download/manifest.json")[0] == 404
        assert get(port, "/rel/latest/download/manifest.json.minisig")[0] == 404
        status, _, where = get(port, "/rel/download/v1.0.0-rc.3/manifest.json")
        assert (status, where) == (302, "/objects/v1.0.0-rc.3/manifest.json")
        assert get(port, where or "")[:2] == (200, b"rc")  # the second address serves the bytes
        assert get(port, "/rel/download/v1.0.0-rc.3/missing")[0] == 404
        assert get(port, "/rel/download/v2.0.0/manifest.json")[0] == 404
    finally:
        srv.shutdown()


def test_the_test_build_carries_a_prerelease_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(e2e_cpu.subprocess, "run", lambda cmd, **_kw: calls.append(cmd))
    e2e_cpu.build(tmp_path, tmp_path / "b", minisign_py.Key(), tmp_path / "models.toml", [])
    assert f"-DTONA_VERSION={e2e_cpu.VERSION}" in calls[0]


def test_run_returns_the_output_and_stops_on_a_failing_program(capsys: pytest.CaptureFixture) -> None:
    ok = [sys.executable, "-c", "print('out')"]
    assert e2e_cpu.run(ok, {}, "ok").strip() == "out"
    with pytest.raises(SystemExit, match="boom failed with exit code 3"):
        e2e_cpu.run([sys.executable, "-c", "import sys; sys.exit(3)"], {}, "boom")
    capsys.readouterr()


def test_wait_ready_sees_a_ready_server(server, tmp_path: Path) -> None:
    srv, _ = server
    e2e_lifecycle.wait_ready(srv.server_address[1], tmp_path / "log", 5)


def test_wait_ready_gives_up_and_shows_the_log(server, tmp_path: Path) -> None:
    srv, handler = server
    handler.ready = False
    log = tmp_path / "log"
    log.write_text("it crashed")
    with pytest.raises(SystemExit, match="not ready after 1 s:\nit crashed"):
        e2e_lifecycle.wait_ready(srv.server_address[1], log, 1)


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


def test_wait_for_returns_when_the_condition_holds_and_names_what_did_not_happen(tmp_path: Path) -> None:
    e2e_lifecycle.wait_for("a thing", lambda: True, 1, tmp_path / "log")
    with pytest.raises(SystemExit, match="the port to be free did not happen within 0 s"):
        e2e_lifecycle.wait_for("the port to be free", lambda: False, 0, tmp_path / "log")


def test_environment_keeps_everything_inside_the_work_directory(tmp_path: Path) -> None:
    env = e2e_cpu.environment(tmp_path, 1111, 2222)
    assert env["HOME"] == str(tmp_path / "home") and env["TONA_INSTALL_DIR"] == str(tmp_path / "install")
    assert env["TONA_UPDATE_BASE"] == "http://127.0.0.1:1111/rel"
    assert env["TONA_E2E_MODEL_BASE"] == "http://127.0.0.1:2222/hub"


@pytest.mark.skipif(e2e_cpu.WINDOWS, reason="no service manager shims on Windows")
def test_service_managers_are_shims_that_log_and_fail(tmp_path: Path) -> None:
    env = e2e_cpu.environment(tmp_path, 1111, 2222)
    shims = tmp_path / "shims"
    for name in ("systemctl", "launchctl", "loginctl"):
        assert shutil.which(name, path=env["PATH"]) == str(shims / name)
    run = subprocess.run(["systemctl", "--user", "enable", "--now", "x"], env=env, check=False)
    assert run.returncode != 0
    assert (tmp_path / "home" / "service-calls.log").read_text() == "systemctl --user enable --now x\n"
    e2e_cpu.check_service_calls(tmp_path, shims, env)
    with pytest.raises(SystemExit, match="not to the shim"):
        e2e_cpu.check_service_calls(tmp_path, tmp_path / "other", env)


def test_run_key_guard_refuses_a_real_autostart_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(e2e_cpu, "run_key_values", lambda: {})
    e2e_cpu.guard_run_key()
    monkeypatch.setattr(e2e_cpu, "run_key_values", lambda: {"Tona": '"x" start'})
    monkeypatch.delenv("CI", raising=False)
    with pytest.raises(SystemExit, match="Run key"):
        e2e_cpu.guard_run_key()
    monkeypatch.setenv("CI", "true")
    e2e_cpu.guard_run_key()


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
    seen_conf: list[str] = []

    def fake_run(cmd: list[str], env: dict[str, str], what: str, timeout: int = 300) -> str:
        steps.append(what)
        if what == "tona setup --dry-run":
            seen_conf.append(next((work / "home").rglob("tona.conf")).read_text())
            return PLAN
        if what == "tona setup":
            installed = work / "install" / "current" / "bin"
            installed.mkdir(parents=True, exist_ok=True)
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
    monkeypatch.setattr(e2e_lifecycle, "wait_ready", lambda *a: steps.append("ready"))
    monkeypatch.setattr(e2e_cpu, "chat", lambda *a: steps.append("chat"))
    monkeypatch.setattr(e2e_cpu, "lifecycle_stages", lambda *a: steps.append("lifecycle"))
    monkeypatch.setattr(e2e_cpu.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(sys, "argv", ["e2e_cpu.py", "--work", str(work)])
    assert e2e_cpu.main() == 0
    assert steps == [
        "build",
        "release",
        "tona setup --dry-run",
        "tona setup",
        "tona start",
        "ready",
        "chat",
        "lifecycle",
        "tona setup",
        "tona uninstall",
    ]
    assert seen_conf == ["TONA_RAM_GB=0\nTONA_VRAM_GB=0\n"]  # the plan is made over the old file, then the install


def test_a_plan_with_a_zero_limit_is_refused(capsys: pytest.CaptureFixture) -> None:
    e2e_cpu.check_recommendation(PLAN)
    assert "RAM limit 48" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="RAM limit of 0"):
        e2e_cpu.check_recommendation(json.dumps({"room": {"ram_limit_gb": 0, "vram_limit_gb": 0}}))


def test_main_refuses_a_setup_that_installed_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "m.gguf"
    model.write_bytes(b"model")
    monkeypatch.setattr(e2e_cpu.mini_token_check, "build_model", lambda *_a: str(model))
    monkeypatch.setattr(e2e_cpu, "build", lambda *a: None)
    monkeypatch.setattr(e2e_cpu, "make_release", lambda *a: None)
    monkeypatch.setattr(e2e_cpu, "run", lambda cmd, *a, **kw: PLAN if "--dry-run" in cmd else "nothing")
    monkeypatch.setattr(sys, "argv", ["e2e_cpu.py", "--work", str(tmp_path / "w")])
    with pytest.raises(SystemExit, match="did not report the installed release"):
        e2e_cpu.main()


def test_main_stops_server_and_shuts_down_web_on_lifecycle_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    model = tmp_path / "m.gguf"
    model.write_bytes(b"model")
    exe = f"tona{e2e_cpu.EXE}"
    stopped: list[list[str]] = []

    def fake_run(cmd: list[str], env: dict[str, str], what: str, timeout: int = 300) -> str:
        if what == "tona setup --dry-run":
            return PLAN
        if what == "tona setup":
            installed = work / "install" / "current" / "bin"
            installed.mkdir(parents=True, exist_ok=True)
            (installed / exe).write_text("")
            (installed / f"tona-server{e2e_cpu.EXE}").write_text("")
            return "installed version " + e2e_cpu.VERSION
        return ""

    monkeypatch.setattr(e2e_cpu.mini_token_check, "build_model", lambda *_a: str(model))
    monkeypatch.setattr(e2e_cpu, "build", lambda *a: None)
    monkeypatch.setattr(e2e_cpu, "make_release", lambda *a: None)
    monkeypatch.setattr(e2e_cpu, "run", fake_run)
    monkeypatch.setattr(e2e_lifecycle, "wait_ready", lambda *a: (_ for _ in ()).throw(SystemExit("boom")))
    monkeypatch.setattr(e2e_cpu.subprocess, "run", lambda cmd, **_kw: stopped.append(cmd))
    monkeypatch.setattr(sys, "argv", ["e2e_cpu.py", "--work", str(work)])
    with pytest.raises(SystemExit, match="boom"):
        e2e_cpu.main()
    assert stopped and stopped[0][-1] == "stop"


def test_windows_alive_matches_exact_csv_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(e2e_lifecycle, "WINDOWS", True)
    csv_out = '"tona-server.exe","1234","Console","1","12,000 K"\n'
    monkeypatch.setattr(
        e2e_lifecycle.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 0, stdout=csv_out),
    )
    assert e2e_lifecycle.alive(1234) is True
    assert e2e_lifecycle.alive(12) is False


def test_shutdown_was_whole_handles_empty_and_missing_logs(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit, match="did not finish its shutdown"):
        e2e_lifecycle.shutdown_was_whole(tmp_path / "missing.log")
    empty = tmp_path / "empty.log"
    empty.write_text("   \n")
    with pytest.raises(SystemExit, match="did not finish its shutdown"):
        e2e_lifecycle.shutdown_was_whole(empty)
    ok = tmp_path / "ok.log"
    ok.write_text("started\nStopped: clean\n")
    e2e_lifecycle.shutdown_was_whole(ok)
    assert "Stopped: clean" in capsys.readouterr().out
