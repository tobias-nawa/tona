"""scripts/tona-service.sh `alive` and `log`: the trial run of tona setup stops polling when the server is gone.

The script runs as the background-process variant (Windows, macOS: `uname` says MINGW64) from a throw-away copy of
the repository layout, with a fake tona-server that exits at once or keeps running."""

import os
import shutil
import stat
import subprocess
import sys
import time

import pytest
from conftest import ROOT

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="runs the shell script with a fake uname")


def make_repo(tmp_path, server_body):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/tona-service.sh", repo / "scripts/tona-service.sh")
    exe = repo / "work/build/engine/tona-server"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\n" + server_body)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    fake = tmp_path / "bin"
    fake.mkdir()
    uname = fake / "uname"
    uname.write_text('#!/bin/sh\n[ "$1" = -s ] && echo MINGW64_NT-10.0 || exec /usr/bin/uname "$@"\n')
    uname.chmod(0o755)
    return repo, fake


def service(repo, fake, action, port="59871"):
    env = {
        **os.environ,
        "PATH": f"{fake}:{os.environ['PATH']}",
        "TONA_MODEL": "m.gguf",
        "TONA_DRAFTER": "--mtp d.gguf",
        "TONA_PORT": port,
        "TONA_API_KEY_FILE": "none",
    }
    return subprocess.run(
        ["bash", str(repo / "scripts/tona-service.sh"), action], env=env, capture_output=True, text=True, check=False
    )


def test_a_server_that_exits_is_not_alive_and_its_log_is_shown(tmp_path):
    repo, fake = make_repo(tmp_path, "echo 'CreateFileA failed' >&2\nexit 3\n")
    assert service(repo, fake, "start").returncode == 0
    for _ in range(50):
        if service(repo, fake, "alive").returncode != 0:
            break
        time.sleep(0.1)
    assert service(repo, fake, "alive").returncode != 0
    assert "CreateFileA failed" in service(repo, fake, "log").stdout


def test_a_running_server_is_alive(tmp_path):
    repo, fake = make_repo(tmp_path, "exec sleep 30\n")
    assert service(repo, fake, "start").returncode == 0
    try:
        assert service(repo, fake, "alive").returncode == 0
    finally:
        pid = int((repo / "work/tona-server.pid").read_text())
        os.kill(pid, 15)


def test_nothing_started_is_not_alive(tmp_path):
    repo, fake = make_repo(tmp_path, "exit 0\n")
    assert service(repo, fake, "alive").returncode != 0
