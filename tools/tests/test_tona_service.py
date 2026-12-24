# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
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


def test_rejects_non_numeric_ram_gb(tmp_path):
    repo, fake = make_repo(tmp_path, "exit 0\n")
    marker = tmp_path / "pwned"
    env = {
        **os.environ,
        "PATH": f"{fake}:{os.environ['PATH']}",
        "TONA_MODEL": "m.gguf",
        "TONA_DRAFTER": "--mtp d.gguf",
        "TONA_PORT": "59871",
        "TONA_API_KEY_FILE": "none",
        "TONA_RAM_GB": f'1; system("touch {marker}")',
    }
    res = subprocess.run(
        ["bash", str(repo / "scripts/tona-service.sh"), "alive"], env=env, capture_output=True, text=True, check=False
    )
    assert res.returncode == 2
    assert "invalid TONA_RAM_GB" in res.stderr
    assert not marker.exists()


def test_start_preserves_spaces_and_globs_in_model_path(tmp_path):
    repo, fake = make_repo(tmp_path, 'printf "%s\\n" "$@"\n')
    env = {
        **os.environ,
        "PATH": f"{fake}:{os.environ['PATH']}",
        "TONA_MODEL": "my model *.gguf",
        "TONA_DRAFTER": "--mtp d.gguf",
        "TONA_PORT": "59871",
        "TONA_API_KEY_FILE": "none",
    }
    res = subprocess.run(
        ["bash", str(repo / "scripts/tona-service.sh"), "start"], env=env, capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr
    log = repo / "work/tona-server.log"
    for _ in range(50):
        if log.exists() and "\nd.gguf\n" in log.read_text():
            break
        time.sleep(0.05)
    lines = log.read_text().splitlines()
    assert lines[:3] == ["my model *.gguf", "--mtp", "d.gguf"]


def test_install_rejects_newlines_and_quotes_unit_entries(tmp_path):
    repo, fake = make_repo(tmp_path, "exit 0\n")
    # Fake Linux uname and no-op systemctl so install writes the unit under tmp_path HOME.
    (fake / "uname").write_text('#!/bin/sh\n[ "$1" = -s ] && echo Linux || exec /usr/bin/uname "$@"\n')
    (fake / "uname").chmod(0o755)
    sc = fake / "systemctl"
    sc.write_text('#!/bin/sh\n[ "$2" = is-active ] && exit 3\nexit 0\n')
    sc.chmod(0o755)

    home = tmp_path / "home"
    home.mkdir()
    base_env = {
        **os.environ,
        "HOME": str(home),
        "PATH": f"{fake}:{os.environ['PATH']}",
        "TONA_MODEL": "my model *.gguf",
        "TONA_DRAFTER": "--mtp d.gguf",
        "TONA_PORT": "59871",
        "TONA_RAM_GB": "16",
        "TONA_API_KEY_FILE": "none",
        "TONA_DIAG": "1",
    }

    bad_env = {**base_env, "TONA_DUMP_DIR": "ok\nExecStartPost=/bin/evil"}
    bad = subprocess.run(
        ["bash", str(repo / "scripts/tona-service.sh"), "install"],
        env=bad_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2
    unit = home / ".config/systemd/user/tona-server.service"
    assert not unit.exists()

    ok = subprocess.run(
        ["bash", str(repo / "scripts/tona-service.sh"), "install"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    text = unit.read_text()
    assert 'Environment="TONA_ALLOC_TRACE=' in text
    assert "alloc-trace-%%p.txt" in text
    assert 'ExecStart="' in text
    assert '"my model *.gguf"' in text
    assert "MemoryMax=16000000000" in text

    # AMD-specific environment variables are omitted for non-HIP backends (e.g. CUDA) and present for HIP
    cuda_res = subprocess.run(
        ["bash", str(repo / "scripts/tona-service.sh"), "install"],
        env={**base_env, "TONA_BACKEND": "cuda"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert cuda_res.returncode == 0, cuda_res.stderr
    cuda_unit = unit.read_text()
    assert "ROCR_VISIBLE_DEVICES" not in cuda_unit
    assert "TONA_KFD_SMI_LOG" not in cuda_unit
    assert "HSA_COREDUMP_PATTERN" not in cuda_unit
    assert "TONA_ALLOC_TRACE=" in cuda_unit

    hip_res = subprocess.run(
        ["bash", str(repo / "scripts/tona-service.sh"), "install"],
        env={**base_env, "TONA_BACKEND": "hip"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert hip_res.returncode == 0, hip_res.stderr
    hip_unit = unit.read_text()
    assert "ROCR_VISIBLE_DEVICES=" in hip_unit
    assert "TONA_KFD_SMI_LOG=" in hip_unit
    assert "HSA_COREDUMP_PATTERN=" in hip_unit


def test_start_allows_empty_or_unset_drafter(tmp_path):
    for label, drafter in (("empty", ""), ("unset", None)):
        repo, fake = make_repo(tmp_path / label, 'printf "%s\\n" "$@"\n')
        env = {
            **os.environ,
            "PATH": f"{fake}:{os.environ['PATH']}",
            "TONA_MODEL": "m.gguf",
            "TONA_PORT": "59871",
            "TONA_API_KEY_FILE": "none",
        }
        if drafter is None:
            env.pop("TONA_DRAFTER", None)
        else:
            env["TONA_DRAFTER"] = drafter
        res = subprocess.run(
            ["bash", str(repo / "scripts/tona-service.sh"), "start"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        log = repo / "work/tona-server.log"
        for _ in range(50):
            if log.exists() and log.read_text().endswith("262144\n"):
                break
            time.sleep(0.05)
        assert log.read_text().splitlines() == ["m.gguf", "--port", "59871", "--ctx", "262144"]


def test_install_escapes_dollar_only_in_exec_lines(tmp_path):
    base = tmp_path / "dir$repo"
    base.mkdir()
    repo, fake = make_repo(base, "exit 0\n")
    (fake / "uname").write_text('#!/bin/sh\n[ "$1" = -s ] && echo Linux || exec /usr/bin/uname "$@"\n')
    (fake / "uname").chmod(0o755)
    sc = fake / "systemctl"
    sc.write_text('#!/bin/sh\n[ "$2" = is-active ] && exit 3\nexit 0\n')
    sc.chmod(0o755)

    home = tmp_path / "home"
    home.mkdir()
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("TONA_")}
    diag_dir = f"{repo}/work/diag$1"
    env = {
        **clean_env,
        "HOME": str(home),
        "PATH": f"{fake}:{os.environ['PATH']}",
        "TONA_MODEL": 'model$1%p"q\\r.gguf',
        "TONA_PORT": "59871",
        "TONA_RAM_GB": "16",
        "TONA_API_KEY_FILE": "none",
        "TONA_DIAG": "1",
        "TONA_DIAG_DIR": diag_dir,
        "TONA_DUMP_DIR": 'dump$a%p"b\\c',
    }
    res = subprocess.run(
        ["bash", str(repo / "scripts/tona-service.sh"), "install"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr

    lines = (home / ".config/systemd/user/tona-server.service").read_text().splitlines()
    env_lines = [line for line in lines if line.startswith("Environment=")]
    exec_pre = next(line for line in lines if line.startswith("ExecStartPre="))
    exec_start = next(line for line in lines if line.startswith("ExecStart="))

    # Environment= does not expand $, so $$ would pass two literal dollar signs to the process.
    assert 'Environment="TONA_DUMP_DIR=dump$a%%p\\"b\\\\c"' in env_lines
    assert f'Environment="TONA_DIAG_DIR={diag_dir}"' in env_lines
    assert f'Environment="TONA_PROMPT_CACHE={repo}/work/prompt-cache"' in env_lines
    assert all("$$" not in line for line in env_lines)

    # ExecStartPre= and ExecStart= expand $ variables, so literal $ must be doubled to $$.
    escaped_repo = str(repo).replace("$", "$$")
    assert exec_pre == f'ExecStartPre="{escaped_repo}/scripts/tona-service.sh" rotate-diag'
    assert f'"{escaped_repo}/work/build/engine/tona-server"' in exec_start
    assert '"model$$1%%p\\"q\\\\r.gguf"' in exec_start


def serve_status(body):
    """A local listener that answers /status with `body`, as any local process could."""
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            data = body.encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.mark.parametrize("foreign", ["sleeper", "0", "1"])
def test_stop_never_signals_a_pid_named_by_a_foreign_status_reply(tmp_path, foreign):
    repo, fake = make_repo(tmp_path, "exit 0\n")
    sleeper = subprocess.Popen(["sleep", "30"])
    srv = serve_status(f'{{"pid":{sleeper.pid if foreign == "sleeper" else int(foreign)}}}')
    try:
        # the pid file names the sleeper too: it is not a tona-server either
        (repo / "work").mkdir(exist_ok=True)
        (repo / "work/tona-server.pid").write_text(f"{sleeper.pid}\n")
        env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "TONA_MODEL": "m", "TONA_API_KEY_FILE": "none"}
        env["TONA_PORT"] = str(srv.server_address[1])
        # own session: a kill of PID 0 would signal this process group
        r = subprocess.run(
            ["bash", str(repo / "scripts/tona-service.sh"), "stop"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            start_new_session=True,
        )
        assert r.returncode == 0 and "no server" in r.stdout, r.stdout + r.stderr
        assert sleeper.poll() is None
    finally:
        srv.shutdown()
        sleeper.kill()
        sleeper.wait()


def test_stop_ends_the_tona_server_of_the_pid_file(tmp_path):
    repo, fake = make_repo(tmp_path, "exit 0\n")
    # a process whose name is tona-server: a copy of sleep
    exe = tmp_path / "tona-server"
    shutil.copy(shutil.which("sleep"), exe)
    proc = subprocess.Popen([str(exe), "30"])
    try:
        (repo / "work").mkdir(exist_ok=True)
        (repo / "work/tona-server.pid").write_text(f"{proc.pid}\n")
        r = service(repo, fake, "stop", port="59872")
        assert r.returncode == 0 and f"PID {proc.pid}" in r.stdout, r.stdout + r.stderr
        assert proc.wait(timeout=5) != 0
    finally:
        proc.kill()
        proc.wait()
