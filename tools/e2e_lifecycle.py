# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The lifecycle checks of tools/e2e_cpu.py: the server killed comes back, `tona stop` is graceful and final, and a
server that fails at every start is given up on with a reason. They work on Linux, macOS and Windows with a server that
`tona start` began in the background (the supervisor of `tona start --foreground`, engine/client/supervisor.h)."""

import contextlib
import csv
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

WINDOWS = sys.platform == "win32"
READY_SECONDS = 120


def run_tona(cmd: list[str], env: dict[str, str], what: str) -> None:
    r = subprocess.run(
        cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, check=False
    )
    print(r.stdout[-3000:], end="")
    if r.returncode:
        print(r.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"{what} failed with exit code {r.returncode}")


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_ready(port: int, log: Path, seconds: int = READY_SECONDS) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        with (
            contextlib.suppress(urllib.error.URLError, OSError, ValueError),
            urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=2) as r,
        ):
            if json.load(r).get("ready"):
                return
        time.sleep(0.5)
    raise SystemExit(f"the server was not ready after {seconds} s:\n{tail(log)}")


def tail(log: Path) -> str:
    return log.read_text(encoding="utf-8", errors="replace")[-3000:] if log.exists() else "(no log)"


def state_dir(work: Path) -> Path:
    """update::state_dir() of the sandbox home: the pid file and the log of the background server."""
    home = work / "home"
    return home / "AppData" / "Local" / "tona" / "state" if WINDOWS else home / ".local" / "state" / "tona"


def alive(pid: int) -> bool:
    if WINDOWS:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return any(len(row) > 1 and row[1] == str(pid) for row in csv.reader(out.stdout.splitlines()))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True  # a zombie of the test's own children is reaped by the supervisor's parent; none is left here


def supervisor_pid(state: Path) -> int:
    """The process of the pid file: the supervisor that `tona start --foreground` stays as."""
    return int((state / "server.pid").read_text().strip())


def server_pids(parent: int) -> list[int]:
    """The children of the supervisor: the server."""
    if WINDOWS:
        cmd = ["powershell", "-NoProfile", "-Command",
               f"(Get-CimInstance Win32_Process -Filter 'ParentProcessId={parent}').ProcessId"]  # fmt: skip
    else:
        cmd = ["pgrep", "-P", str(parent)]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False).stdout
    return [int(x) for x in out.split() if x.isdigit()]


def wait_for(what: str, ok, seconds: float, log: Path) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if ok():
            return
        time.sleep(0.3)
    raise SystemExit(f"{what} did not happen within {seconds:.0f} s:\n{tail(log)}")


def the_server(state: Path, log: Path) -> tuple[int, int]:
    """(supervisor pid, server pid), once the supervisor has started a server."""
    result: list[int] = []

    def found() -> bool:
        result[:] = []
        if not (state / "server.pid").exists():
            return False
        sup = supervisor_pid(state)
        kids = server_pids(sup)
        result.extend([sup, kids[0]] if len(kids) == 1 else [])
        return bool(result)

    wait_for("the supervisor with its server", found, 30, log)
    return result[0], result[1]


def kill_hard(pid: int) -> None:
    """The end of a crash: no chance to clean up (SIGKILL, taskkill /F)."""
    if WINDOWS:
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], check=False, capture_output=True)
    else:
        os.kill(pid, signal.SIGKILL)


def ended_by_a_kill_comes_back(work: Path, port: int, log: Path) -> int:
    """The server is killed: the same supervisor starts it again after the pause (30 s) and it answers. Returns the
    pid of the supervisor."""
    state = state_dir(work)
    sup, first = the_server(state, log)
    kill_hard(first)
    wait_for("the end of the killed server", lambda: not alive(first), 10, log)
    wait_ready(port, log, READY_SECONDS + 60)
    sup_now, second = the_server(state, log)
    if sup_now != sup or second == first:
        raise SystemExit(f"supervisor {sup} -> {sup_now}, server {first} -> {second}: not a restart by the supervisor")
    if "starting it again" not in log.read_text(encoding="utf-8", errors="replace"):
        raise SystemExit(f"the log does not say that the server was started again:\n{tail(log)}")
    print(f"   server {first} killed, back as {second} under supervisor {sup}")
    return sup


def supervisor_kill_ends_the_server(work: Path, port: int, log: Path) -> None:
    """The supervisor is killed without a chance to clean up: the server ends too and frees its port."""
    state = state_dir(work)
    sup, server = the_server(state, log)
    kill_hard(sup)
    wait_for("the end of the server after its supervisor was killed", lambda: not alive(server), 30, log)
    wait_for("the port to be free", lambda: not port_open(port), 10, log)
    print(f"   supervisor {sup} killed, server {server} ended with it")


def crash_loop_ends_in_a_reason(work: Path, exe: Path, env: dict[str, str], port: int, log: Path, sup: int) -> None:
    """Three kills of a fresh supervisor: three starts within ten minutes, so it gives up.
    `tona status` names why and where the log is; nothing answers and nothing is left running."""
    state = state_dir(work)
    for i in range(3):
        _, pid = the_server(state, log)
        kill_hard(pid)
        wait_for("the end of the killed server", lambda p=pid: not alive(p), 10, log)
        if i < 2:
            wait_ready(port, log, READY_SECONDS + 60)
    wait_for("the supervisor to give up", lambda: not alive(sup), 20, log)
    r = subprocess.run(
        [str(exe), "status"],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    print(r.stdout, end="")
    if r.returncode == 0 or "ended 3 times" not in r.stdout or "server.log" not in r.stdout:
        raise SystemExit(f"tona status does not say why the server is stopped (exit {r.returncode}):\n{tail(log)}")
    if port_open(port):
        raise SystemExit("something still answers after the supervisor gave up")


def shutdown_was_whole(log: Path) -> None:
    """A stop that ran the teardown of the server ends the log with its last line; a server that was ended at once
    (TerminateProcess, SIGKILL) never writes it."""
    lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines() if log.exists() else []
    last = lines[-1] if lines else ""
    if not last.startswith("Stopped:"):
        raise SystemExit(f"the server did not finish its shutdown; the log ends with: {last}")
    print(f"   log ends with: {last}")


def graceful_stop(exe: Path, env: dict[str, str], work: Path, port: int, log: Path) -> None:
    """`tona stop` ends supervisor and server, frees the port, and nothing starts the server again."""
    state = state_dir(work)
    sup, server = the_server(state, log)
    began = time.monotonic()
    run_tona([str(exe), "stop"], env, "tona stop")
    if alive(sup) or alive(server) or port_open(port):
        raise SystemExit(f"after tona stop: supervisor alive {alive(sup)}, server alive {alive(server)}")
    print(f"   stopped in {time.monotonic() - began:.1f} s")
    time.sleep(3)  # a restart would begin at once, not after the pause of a crash
    if port_open(port) or (state / "server.pid").exists() or (state / "server.restarting").exists():
        raise SystemExit("the server is back, or left a file, after tona stop")
    shutdown_was_whole(log)
