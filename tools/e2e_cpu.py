#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""End to end without a GPU, on Linux, macOS and Windows: install, start, chat, stop, uninstall, with the cpu backend
and the mini Ornith model (built from a committed header; nothing is downloaded from the internet).

What runs, in this order:
  1. a throw-away signing key, the mini model, a model catalog with the mini model (the real catalog plus one entry)
  2. a build of tona and tona-server that trusts the throw-away key and reads this catalog (-DTONA_E2E_PUBLIC_KEY,
     -DTONA_E2E_MODELS; CMake refuses both together with TONA_RELEASE, so no release can trust this key)
  3. a signed prerelease (manifest, signature, files) and a model repository on a local web server on 127.0.0.1 that
     answers like GitHub: /latest/ names stable releases only (404 here), /download/v<version>/ redirects
  4. `tona setup --backend cpu --yes --release`: verifies the signature and the hashes, installs, fetches the model
  5. `tona start` from the installation, one chat request through the API: a non-empty answer
  6. the server is ended with a kill: it comes back by itself (the supervisor of `tona start --foreground`; systemd does
     the same on a Linux with a user service manager) and answers again; with --crash-loop it is ended three more
     times and the end is the supervisor giving up with the reason in `tona status`
  7. `tona stop`: the server ends gracefully (its prompt checkpoints are on disk, none half written), frees its port
     and is not started again
  8. `tona uninstall --yes --models`: the installation is gone

Usage: tools/e2e_cpu.py [--work DIR] [--build DIR] [--cmake-arg ARG ...] [--crash-loop]
Standard library only. The time of every step is printed; it ends with the total.
"""

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import e2e_lifecycle
import mini_token_check
import minisign_py

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = sys.platform == "win32"
EXE = ".exe" if WINDOWS else ""
PLATFORM = {"win32": "windows-x86_64", "darwin": "macos-arm64"}.get(sys.platform, "linux-x86_64-hip")
VERSION = "0.0.1-rc.1"  # a prerelease, as every release until 1.0.0: GitHub's "latest" does not list it
MODEL_ID = "mini-ornith"
MODEL_FILE = "mini-ornith.gguf"
REVISION = "0123456789abcdef0123456789abcdef01234567"


class Stage:
    """Prints the time of a step."""

    def __init__(self) -> None:
        self.start = time.monotonic()
        self.times: list[tuple[str, float]] = []

    def run(self, name: str, fn):
        began = time.monotonic()
        print(f"== {name}", flush=True)
        result = fn()
        self.times.append((name, time.monotonic() - began))
        print(f"   {name}: {self.times[-1][1]:.1f} s", flush=True)
        return result

    def summary(self) -> None:
        print("\n".join(f"{t:7.1f} s  {n}" for n, t in self.times))
        print(f"{time.monotonic() - self.start:7.1f} s  total")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def write_catalog(work: Path, model: Path) -> Path:
    """The real catalog plus the mini model (an entry in the format of toolchain/models.toml)."""
    entry = f"""
[{MODEL_ID}]
title = "Mini Ornith (end-to-end test)"
kind = "model"
tested = false
license = "test model, random weights"
quality = "none"
repo = "e2e/{MODEL_ID}"
revision = "{REVISION}"
files = [
  {{ path = "{MODEL_FILE}", size = {model.stat().st_size}, sha256 = "{sha256_of(model)}" }},
]
"""
    path = work / "models.toml"
    path.write_text((ROOT / "toolchain" / "models.toml").read_text() + entry)
    return path


def build(work: Path, build_dir: Path, key: minisign_py.Key, catalog: Path, extra: list[str]) -> None:
    cmake = [
        "cmake", "-S", str(ROOT / "engine"), "-B", str(build_dir), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
        f"-DTONA_E2E_PUBLIC_KEY={key.public_line}", f"-DTONA_E2E_MODELS={catalog}",
        f"-DTONA_VERSION={VERSION}",  # the setup installs the release of its own version
        "-DTONA_MODEL=NUL" if WINDOWS else "-DTONA_MODEL=/nonexistent/model.gguf",
        "-DTONA_LLAMACPP_BUILD=NUL" if WINDOWS else "-DTONA_LLAMACPP_BUILD=/nonexistent",
        *(["-DTONA_MARCH=x86-64-v3"] if sys.platform.startswith("linux") else []),  # CI machines are not Zen 5
        *extra,
    ]  # fmt: skip
    subprocess.run(cmake, check=True)
    subprocess.run(["cmake", "--build", str(build_dir), "--target", "tona", "tona-server"], check=True)


def make_release(web: Path, build_dir: Path, key: minisign_py.Key) -> None:
    """Manifest, signature and files below web/rel, the layout of a GitHub release (update/config.h)."""
    assets = web / "assets"
    assets.mkdir(parents=True)
    names = [f"tona{EXE}", f"tona-server{EXE}"]
    for name in names:
        shutil.copy2(build_dir / name, assets / name)
    manifest = web / "manifest.json"
    files = [f"{n}:bin/{n}:0755:{PLATFORM}" for n in names]
    subprocess.run(
        [sys.executable, "-I", str(ROOT / "scripts" / "release_manifest.py"), "create", "--dir", str(assets),
         "--output", str(manifest), "--version", VERSION, "--seq", "1", "--expires-days", "1",
         "--source-date-epoch", str(int(time.time()) - 60), "--commit", REVISION,
         "--changelog", "end-to-end test", *[a for f in files for a in ("--file", f)]],
        check=True,
    )  # fmt: skip
    data = manifest.read_bytes()
    seq = json.loads(data)["seq"]
    signature = key.sign(data, f"tona schema=1 seq={seq} version={VERSION}")
    versioned = web / "rel" / "download" / f"v{VERSION}"
    versioned.mkdir(parents=True)
    shutil.copy2(manifest, versioned / "manifest.json")
    (versioned / "manifest.json.minisig").write_text(signature, newline="")
    for name in names:
        shutil.copy2(assets / name, versioned / name)


def newest_stable(releases: Path) -> str | None:
    """The newest version below `releases` (folders v<version>) without a prerelease suffix, as GitHub's "latest"."""
    stable = []
    for d in releases.glob("v*"):
        version = d.name[1:]
        if "-" not in version and d.is_dir():
            stable.append((tuple(int(x) for x in version.split(".")), version))
    return max(stable)[1] if stable else None


def listed(folder: Path, name: str) -> str | None:
    """`name` as the listing of `folder` spells it, None if absent: a Location header then holds only names read
    from disk, never request text (CodeQL HTTP response splitting)."""
    if not folder.is_dir():
        return None
    return next((entry.name for entry in folder.iterdir() if entry.name == name), None)


def redirect_target(web: Path, path: str) -> str | None:
    """Where a request below /rel goes, like GitHub: /rel/latest/download/<file> to the newest stable release (none:
    404), /rel/download/v<version>/<file> to a second address (objects.githubusercontent.com). None: no redirect."""
    releases = web / "rel" / "download"
    parts = path.strip("/").split("/")
    if parts[:3] == ["rel", "latest", "download"] and len(parts) == 4:
        newest = newest_stable(releases)
        file = listed(releases / f"v{newest}", parts[3]) if newest else None
        return f"/rel/download/v{newest}/{file}" if file else ""
    if parts[:2] == ["rel", "download"] and len(parts) == 4:
        tag = listed(releases, parts[2])
        file = listed(releases / tag, parts[3]) if tag else None
        if file and (releases / tag / file).is_file():
            return f"/objects/{tag}/{file}"
    return None


def serve(web: Path) -> tuple[ThreadingHTTPServer, int]:
    """Files below `web`; the release paths behave like GitHub's (redirect_target): a file below /rel is only
    reachable through its redirect, so a wrong path in tona fails here as it fails there."""

    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path.startswith("/objects/"):
                self.path = "/rel/download/" + path[len("/objects/") :]
            elif path.startswith("/rel/"):
                target = redirect_target(web, path)
                if not target:
                    return self.send_error(404)
                self.send_response(302)
                self.send_header("Location", target)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            return super().do_GET()

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(web)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def run(cmd: list[str], env: dict[str, str], what: str, timeout: int = 300) -> str:
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False)
    print(r.stdout[-3000:], end="")
    if r.returncode:
        print(r.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"{what} failed with exit code {r.returncode}")
    return r.stdout


def chat(port: int) -> str:
    body = json.dumps(
        {"model": MODEL_ID, "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 16, "temperature": 0}
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", body, {"content-type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        answer = json.load(r)
    text = answer["choices"][0]["message"]["content"]
    if not isinstance(text, str) or not text.strip():
        raise SystemExit(f"the answer is empty: {answer}")
    if answer["usage"]["completion_tokens"] < 1:
        raise SystemExit(f"no token was generated: {answer}")
    print(f"   answer: {len(text)} characters, {answer['usage']['completion_tokens']} tokens")
    return text


def install_service_shims(work: Path) -> Path:
    """systemctl, launchctl and loginctl that log into <home>/service-calls.log and fail (the shims of the unit tests,
    engine/cmake/test-shims), first on PATH: the run never touches the service manager of the person who starts it."""
    shims = work / "shims"
    shutil.rmtree(shims, ignore_errors=True)
    shims.mkdir(parents=True)
    if WINDOWS:
        return shims  # no service manager is called there (--no-service; the Run key is below the sandbox home)
    shutil.copy2(ROOT / "engine" / "cmake" / "test-shims" / "systemctl", shims / "systemctl")
    for name in ("launchctl", "loginctl"):
        (shims / name).symlink_to("systemctl")
    return shims


def check_service_calls(work: Path, shims: Path, env: dict[str, str]) -> None:
    """The shims were the programs found, and the calls they logged are printed."""
    if WINDOWS:
        return
    found = shutil.which("systemctl", path=env["PATH"])
    if found is None or Path(found).parent != shims:
        raise SystemExit(
            f"systemctl resolves to {found}, not to the shim: the run could reach the real service manager"
        )
    log = work / "home" / "service-calls.log"
    calls = log.read_text().splitlines() if log.exists() else []
    print(f"   service manager calls (all went to the shim): {len(calls)}")
    for line in calls:
        print(f"     {line}")


def run_key_values() -> dict[str, str]:
    """The values of HKCU\\...\\Run (Windows; empty elsewhere). Setup and uninstall edit the values Tona and TonaAgent
    there, and no environment variable moves the registry into the sandbox."""
    if not WINDOWS:
        return {}
    import winreg

    found: dict[str, str] = {}
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run") as key:
            for name in ("Tona", "TonaAgent"):
                with contextlib.suppress(FileNotFoundError):
                    found[name] = winreg.QueryValueEx(key, name)[0]
    except FileNotFoundError:
        pass
    return found


def guard_run_key() -> None:
    """Refuses a run that would delete the autostart entry of a real Tona installation (CI machines have none)."""
    if run_key_values() and not os.environ.get("CI"):
        raise SystemExit(
            "the Run key of this user has a Tona value; the end-to-end test would remove it. Run it in CI."
        )


def environment(work: Path, base: int, hub: int) -> dict[str, str]:
    home = work / "home"
    home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(
        HOME=str(home), USERPROFILE=str(home), LOCALAPPDATA=str(home / "AppData" / "Local"),
        TONA_INSTALL_DIR=str(work / "install"),
        XDG_CONFIG_HOME=str(home / ".config"), XDG_STATE_HOME=str(home / ".local" / "state"),
        XDG_DATA_HOME=str(home / ".local" / "share"),
        TONA_UPDATE_BASE=f"http://127.0.0.1:{base}/rel", TONA_E2E_MODEL_BASE=f"http://127.0.0.1:{hub}/hub",
        OMP_NUM_THREADS="4", NO_COLOR="1",
    )  # fmt: skip
    # No user service manager is reachable: `tona start` then runs the background server of every platform (Linux: the
    # supervisor of `tona start --foreground`), as on a CI machine
    for name in ("DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"):
        env.pop(name, None)
    env["PATH"] = str(install_service_shims(work)) + os.pathsep + env.get("PATH", "")
    return env


def seed_zero_limits(work: Path) -> Path:
    """A tona.conf as an older or broken installation leaves it (RAM and VRAM limits of 0), in the sandbox home."""
    conf_dir = work / "home" / ("AppData/Local/tona/config" if WINDOWS else ".config/tona")
    conf_dir.mkdir(parents=True, exist_ok=True)
    conf = conf_dir / "tona.conf"
    conf.write_text("TONA_RAM_GB=0\nTONA_VRAM_GB=0\n")
    return conf


def setup_command(exe: Path, port: int, *extra: str) -> list[str]:
    return [str(exe), "setup", "--backend", "cpu", "--yes", "--release", "--no-service", "--no-modify-path",
            "--port", str(port), *extra]  # fmt: skip


def check_recommendation(plan_json: str) -> None:
    """The plan of `tona setup --dry-run --json` shows a normal memory limit, not the 0 of the old file."""
    room = json.loads(plan_json)["room"]
    if not room["ram_limit_gb"] > 0:
        raise SystemExit(f"the plan has a RAM limit of {room['ram_limit_gb']} GB after a tona.conf with 0: {room}")
    print(f"   plan: RAM limit {room['ram_limit_gb']} GB, VRAM limit {room['vram_limit_gb']} GB")


def lifecycle_stages(
    stage: Stage, installed: Path, env: dict[str, str], work: Path, port: int, crash_loop: bool
) -> None:
    """The kill, the restart, the stop of the running server (tools/e2e_lifecycle.py)."""
    log = e2e_lifecycle.state_dir(work) / "server.log"
    stage.run("kill the server: it comes back", lambda: e2e_lifecycle.ended_by_a_kill_comes_back(work, port, log))
    stage.run("one chat request after the restart", lambda: chat(port))
    stage.run(
        "kill the supervisor: the server ends with it",
        lambda: e2e_lifecycle.supervisor_kill_ends_the_server(work, port, log),
    )
    stage.run("tona start again", lambda: run([str(installed), "start"], env, "tona start"))
    stage.run("wait until ready again", lambda: e2e_lifecycle.wait_ready(port, log))
    sup = e2e_lifecycle.the_server(e2e_lifecycle.state_dir(work), log)[0]
    if crash_loop:
        stage.run(
            "kill it three times: the supervisor gives up",
            lambda: e2e_lifecycle.crash_loop_ends_in_a_reason(work, installed, env, port, log, sup),
        )
    else:
        stage.run(
            "tona stop: graceful, not restarted", lambda: e2e_lifecycle.graceful_stop(installed, env, work, port, log)
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", default=str(ROOT / "work" / "e2e"))
    ap.add_argument("--build", default=None, help="build directory (default: <work>/build)")
    ap.add_argument("--cmake-arg", action="append", default=[])
    ap.add_argument(
        "--crash-loop", action="store_true", help="end the server three times more: the limit stops the restarts"
    )
    a = ap.parse_args()
    work = Path(a.work).resolve()
    build_dir = Path(a.build).resolve() if a.build else work / "build"
    guard_run_key()
    stage = Stage()
    shutil.rmtree(work / "web", ignore_errors=True)
    shutil.rmtree(work / "install", ignore_errors=True)
    shutil.rmtree(work / "home", ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)

    key = minisign_py.Key()
    model = Path(mini_token_check.build_model("ornith", str(work / "models")))
    catalog = write_catalog(work, model)
    # The key is new in every run and goes into the build: a build of an earlier run could not verify this release
    stage.run("build tona and tona-server for the test", lambda: build(work, build_dir, key, catalog, a.cmake_arg))
    web = work / "web"
    stage.run("signed release and model repository", lambda: make_release(web, build_dir, key))
    hub = web / "hub" / "e2e" / MODEL_ID / "resolve" / REVISION
    hub.mkdir(parents=True)
    shutil.copy2(model, hub / MODEL_FILE)
    server, web_port = serve(web)
    try:
        env = environment(work, web_port, web_port)
        exe = build_dir / f"tona{EXE}"
        port = free_port()
        install = work / "install"
        seed_zero_limits(work)
        stage.run(
            "plan over a tona.conf with limits of 0",
            lambda: check_recommendation(
                run(setup_command(exe, port, "--dry-run", "--json"), env, "tona setup --dry-run")
            ),
        )
        out = stage.run("tona setup --backend cpu --yes", lambda: run(setup_command(exe, port), env, "tona setup"))
        if "installed version " + VERSION not in out:
            raise SystemExit("setup did not report the installed release")
        installed = install / "current" / "bin" / f"tona{EXE}"
        if not installed.is_file() or not (install / "current" / "bin" / f"tona-server{EXE}").is_file():
            raise SystemExit("the installation lacks tona or tona-server")
        log = e2e_lifecycle.state_dir(work) / "server.log"
        # The sandbox has no user service manager, so the server is the background server of every platform here: `tona
        # start` runs `tona start --foreground`, the supervisor that restarts a crashed server (a Linux with systemd
        # restarts it through the unit instead, and the checks below would find no supervisor)
        stage.run("tona start", lambda: run([str(installed), "start"], env, "tona start"))
        try:
            stage.run("wait until ready", lambda: e2e_lifecycle.wait_ready(port, log))
            stage.run("one chat request", lambda: chat(port))
            lifecycle_stages(stage, installed, env, work, port, a.crash_loop)
        except BaseException:
            subprocess.run([str(installed), "stop"], env=env, capture_output=True, timeout=60, check=False)
            raise
        stage.run(
            "tona setup again over the installation", lambda: run(setup_command(installed, port), env, "tona setup")
        )
        stage.run(
            "tona uninstall --yes --models",
            lambda: run([str(installed), "uninstall", "--yes", "--models"], env, "tona uninstall"),
        )
        if (install / "current").exists() or (install / "models").exists():
            raise SystemExit("the installation is still there after tona uninstall")
        check_service_calls(work, work / "shims", env)
    finally:
        server.shutdown()
        server.server_close()
    stage.summary()
    print("end-to-end test: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
