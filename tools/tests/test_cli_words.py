# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The real `tona` program: every word it dispatches on answers --help, and `tona memory` runs with a mini-model server.

The words come from `tona completions bash`, which the C++ tests tie to the dispatch list (dispatch_words()), so a new
command without a help row or a completion fails here and there. Needs the built `tona` and `tona-server` in
work/build/cpu (`just build` or the CPU build of `just test`); skipped without them.
"""

import os
import re
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import mini_token_check
import pytest

BUILD = Path(__file__).resolve().parents[2] / "work" / "build" / "cpu"
TONA = BUILD / "tona"
SERVER = BUILD / "tona-server"

pytestmark = pytest.mark.skipif(not (TONA.exists() and SERVER.exists()), reason="tona and tona-server are not built")


def environment(home: Path, port: int) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        HOME=str(home),
        XDG_CONFIG_HOME=str(home / ".config"),
        XDG_STATE_HOME=str(home / ".local" / "state"),
        XDG_DATA_HOME=str(home / ".local" / "share"),
        TONA_PORT=str(port),
        TONA_LOOKBACK="1",
        OMP_NUM_THREADS="2",
        NO_COLOR="1",
    )
    for name in ("DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"):
        env.pop(name, None)
    return env


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def tona(args: list[str], env: dict[str, str], cwd: Path):
    return subprocess.run(
        [str(TONA), *args], env=env, cwd=cwd, capture_output=True, text=True, timeout=120, check=False
    )


def words(env: dict[str, str], cwd: Path) -> list[str]:
    script = tona(["completions", "bash"], env, cwd).stdout
    line = re.search(r'local commands="([^"]*)"', script)
    assert line, "the bash completion has no command list"
    return [w for w in line.group(1).split() if w != "help"]


def test_every_word_answers_help(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    env = environment(home, free_port())
    listed = words(env, tmp_path)
    assert {"memory", "status", "claude", "setup", "backup", "app", "update"} <= set(listed)
    for word in listed:
        r = tona([word, "--help"], env, tmp_path)
        assert r.returncode == 0, (word, r.stdout, r.stderr)
        assert r.stdout.startswith("usage: tona"), (word, r.stdout[:80])
        assert "unknown command" not in r.stderr, word


@pytest.fixture
def server(tmp_path):
    port = free_port()
    home = tmp_path / "home"
    home.mkdir()
    model = mini_token_check.build_model("ornith", str(tmp_path / "models"))
    env = environment(home, port)
    log = (tmp_path / "server.log").open("w")
    proc = subprocess.Popen([str(SERVER), model, "--port", str(port)], env=env, stdout=log, stderr=log)
    try:
        for _ in range(120):
            if proc.poll() is not None:
                pytest.fail(
                    f"the server exited early ({proc.returncode}): " + (tmp_path / "server.log").read_text()[-500:]
                )
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.fail("the server did not start: " + (tmp_path / "server.log").read_text()[-500:])
        yield env
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        log.close()


def test_memory_commands_run_against_a_server(server, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=project, check=True)
    for args in (["memory"], ["memory", "on"], ["memory", "list"], ["memory", "off"]):
        r = tona(args, server, project)
        assert r.returncode == 0, (args, r.stdout, r.stderr)
        assert "unknown command" not in r.stderr
