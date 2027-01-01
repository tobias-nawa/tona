#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The project memory page against the real engine routes (#1642): a real tona-server without a model, a real tona-app,
a headless Chromium, every button once. The fake engine of the other UI tests cannot find a mismatch between the page
and the engine, so this run exists next to them. `just test-ui` runs it when a tona-server is there
(work/build/engine/tona-server or TONA_REAL_SERVER) and prints one SKIP line when not.

    TONA_REAL_SERVER=<tona-server> work/venv-ui/bin/python app/uitest/memory_real.py [--phone]

Both programs run on private ports with their own HOME and data folders, never the user's.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from harness import ROOT, Fail, expect, wait_until

TMP_BASE = ROOT / "work" / "tmp"
WORK = TMP_BASE / "memory-real"
ENGINE_PORT = 0
APP_PORT = 0
PROJECT = "0123456789abcdef"
OLD_PROJECT = "fedcba9876543210"
WAIT = 15000
# Built from parts so that no secret scanner sees a literal one in this file.
NOTED = "Prefer small functions."
SECRET = "pass" + "word = " + "hunter2" * 2


def engine_call(method: str, path: str, body: dict | None = None) -> dict | None:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{ENGINE_PORT}/tona/v1/memory/{path}", data=data, method=method)
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=10) as resp:
        raw = resp.read()
    return json.loads(raw) if raw else None


def texts_in_engine() -> str:
    return json.dumps(engine_call("GET", PROJECT))


def program_env() -> dict[str, str]:
    return {
        **os.environ,
        "HOME": str(WORK / "home"),
        "XDG_DATA_HOME": str(WORK / "home" / "data"),
        "XDG_CONFIG_HOME": str(WORK / "home" / "cfg"),
        "TONA_LOOKBACK_CACHE_DIR": str(WORK / "lookback"),
    }


def alloc_ports(count: int) -> list[int]:
    """Bind `count` loopback sockets simultaneously so the assigned ephemeral ports are distinct."""
    socks = []
    try:
        for _ in range(count):
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            socks.append(sock)
        return [sock.getsockname()[1] for sock in socks]
    finally:
        for sock in socks:
            sock.close()


def start_engine(server: Path, log_fh) -> subprocess.Popen:
    return subprocess.Popen(
        [str(server), "/nonexistent.gguf", "--backend", "cpu", "--host", "127.0.0.1", "--port", str(ENGINE_PORT),
         "--allow-no-auth", "--lazy-load"],
        env=program_env(), stdout=log_fh, stderr=subprocess.STDOUT,
    )  # fmt: skip


def start_app(log_fh) -> subprocess.Popen:
    return subprocess.Popen(
        [str(ROOT / "work" / "tona-app-real"), "--port", str(APP_PORT), "--engine", f"http://127.0.0.1:{ENGINE_PORT}",
         "--data-dir", str(WORK / "data"), "--token-file", str(WORK / "home" / "app-token"),
         "--engine-control", "off", "--print-url"],
        env=program_env(), stdout=log_fh, stderr=subprocess.STDOUT,
    )  # fmt: skip


def wait_app(proc: subprocess.Popen) -> None:
    end = time.monotonic() + 20
    url = f"http://127.0.0.1:{APP_PORT}/"
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise Fail(f"tona-app exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.1)
    raise Fail("tona-app did not answer HTTP 200 on /")


def wait_token(proc: subprocess.Popen) -> str:
    tokfile = WORK / "home" / "app-token"
    end = time.monotonic() + 20
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise Fail(f"tona-app exited before writing token (code {proc.returncode})")
        if tokfile.exists():
            text = tokfile.read_text().strip()
            if text:
                return text.split()[0]
        time.sleep(0.1)
    raise Fail("the app wrote no token")


def stop_procs(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=5)


def make_one_entry_noted(text: str) -> None:
    """The memory store file of the project, with one entry marked noted: only the judge writes such entries, and no
    model runs here. The server is stopped while the file changes."""
    files = list((WORK / "lookback" / "projects").glob(f"*-{PROJECT}.json"))
    expect(len(files) == 1, f"one store file of the project, found {len(files)}")
    doc = json.loads(files[0].read_text())
    hit = [e for e in doc["entries"] if e["text"] == text]
    expect(len(hit) == 1, "the entry to mark as noted is in the store file")
    hit[0]["strength"] = "noted"
    files[0].write_text(json.dumps(doc))


def wait_engine() -> None:
    end = time.monotonic() + 20
    while time.monotonic() < end:
        try:
            engine_call("GET", "projects")
            return
        except OSError:
            time.sleep(0.3)
    raise Fail("the real server did not start")


def seed() -> None:
    """A project and an older one whose folder no longer exists, made only through the memory routes."""
    engine_call("PUT", PROJECT, {"enabled": True, "name": "shop", "path": str(WORK / "folder")})
    for kind, text in [
        ("rule", "All text in the code is in English."),
        ("decision", "The database is SQLite."),
        ("fact", "The test server has 8 GB of memory."),
        ("dead_end", "Weather data from the old service failed."),
    ]:
        engine_call("POST", f"{PROJECT}/entries", {"kind": kind, "text": text})
    engine_call("POST", f"{PROJECT}/entries", {"kind": "rule", "text": NOTED})
    engine_call("PUT", OLD_PROJECT, {"enabled": True, "name": "old-shop", "path": str(WORK / "gone")})
    engine_call("POST", f"{OLD_PROJECT}/entries", {"kind": "rule", "text": "Ask before adding a package."})


def sign_in(page, token: str) -> None:
    page.goto(f"http://127.0.0.1:{APP_PORT}/#token={token}")
    page.wait_for_selector("#app:not([hidden])", timeout=WAIT)


def rows(page) -> list[str]:
    return [t.strip() for t in page.locator("#mem-list .mem-text").all_text_contents()]


def open_page(page, phone: bool) -> None:
    page.wait_for_timeout(1500)
    welcome = page.get_by_role("button", name="Continue")
    if welcome.is_visible():
        welcome.click()
        page.wait_for_timeout(1000)
    if phone and page.locator("#back").is_visible():
        page.click("#back")
    page.click("#memory-open", timeout=5000)
    page.wait_for_selector("#mem-body:not([hidden]), #mem-state:not([hidden])", timeout=WAIT)


def pick(page, name: str) -> None:
    page.select_option("#mem-project", label=name)
    page.wait_for_selector("#mem-body:not([hidden])", timeout=WAIT)


def buttons(page) -> None:
    """Every button of the page once, with the engine's own state as the check."""
    expect(page.inner_text("#mem-heading") == "Project memory", "heading")
    pick(page, "shop")
    wait_until(lambda: "The database is SQLite." in rows(page), "the entries of the project show")
    # switch off and on
    page.click("#mem-enabled")
    wait_until(lambda: page.get_attribute("#mem-enabled", "aria-checked") == "false", "off in the page")
    expect(engine_call("GET", PROJECT)["enabled"] is False, "off in the engine")
    page.click("#mem-enabled")
    wait_until(lambda: page.get_attribute("#mem-enabled", "aria-checked") == "true", "on in the page")
    expect(engine_call("GET", PROJECT)["enabled"] is True, "on in the engine")
    # all projects (on by default: turn off, then back on)
    expect(page.get_attribute("#mem-default", "aria-checked") == "true", "all projects starts on in the page")
    expect(engine_call("GET", "projects")["default_enabled"] is True, "all projects starts on in the engine")
    page.click("#mem-default")
    wait_until(lambda: page.get_attribute("#mem-default", "aria-checked") == "false", "all projects off in the page")
    expect(engine_call("GET", "projects")["default_enabled"] is False, "all projects off in the engine")
    page.click("#mem-default")
    wait_until(lambda: page.get_attribute("#mem-default", "aria-checked") == "true", "all projects back on")
    expect(engine_call("GET", "projects")["default_enabled"] is True, "all projects back on in the engine")
    # add, refused secret, edit
    page.fill("#mem-text", "Keep the watering plan simple.")
    page.click("#mem-add-btn")
    wait_until(lambda: "Keep the watering plan simple." in rows(page), "add shows the entry")
    expect("Keep the watering plan simple." in texts_in_engine(), "add reached the engine")
    page.fill("#mem-text", SECRET)
    page.click("#mem-add-btn")
    wait_until(
        lambda: (
            "password" in page.inner_text("#mem-msg").lower()
            or "key" in page.inner_text("#mem-msg").lower()
            or page.locator("#mem-error:not([hidden])").count() > 0
        ),
        "a secret is refused in plain words",
    )
    expect(SECRET not in texts_in_engine(), "the secret was not stored")
    row = '#mem-list li:has-text("The database is SQLite.")'
    page.locator(f"{row} [data-act=edit]").click()
    page.fill(".mem-edit", "The database is Postgres.")
    page.locator("#mem-list [data-act=save]").click()
    wait_until(lambda: "The database is Postgres." in rows(page), "edit shows the new text")
    expect("Replaced: The database is SQLite." in page.inner_text("#mem-list"), "the old text shows as replaced")
    # make firm: the noted rule becomes a sure one in the engine
    row = f'#mem-list li:has-text("{NOTED}")'
    expect(page.locator(f"{row} .mem-tag:not(.is-sure)").count() == 1, "the noted rule is labeled")
    page.locator(f"{row} [data-act=firm]").click()
    wait_until(lambda: page.locator(f"{row} [data-act=firm]").count() == 0, "make firm removes the button")
    entry = next(e for e in engine_call("GET", PROJECT)["entries"] if e["text"] == NOTED)
    expect(entry["strength"] == "sure", f"make firm reached the engine: {entry['strength']}")
    # delete with undo, then delete for real
    target = "The test server has 8 GB of memory."
    page.locator(f'#mem-list li:has-text("{target}") [data-act=delete]').click()
    wait_until(lambda: target not in rows(page), "delete hides the row")
    expect(target in texts_in_engine(), "nothing is sent during the undo time")
    page.click("#mem-undo")
    wait_until(lambda: target in rows(page), "undo brings it back")
    expect(target in texts_in_engine(), "undo left it in the engine")
    page.locator(f'#mem-list li:has-text("{target}") [data-act=delete]').click()
    wait_until(lambda: "Deleted" in page.inner_text("#mem-msg"), "the undo time ends with Deleted", 20)
    expect(target not in texts_in_engine(), "the engine erased it")
    # preview
    page.fill("#mem-req", "Which database do we use")
    wait_until(lambda: "Entries used" in page.inner_text("#mem-sum"), "the preview answers")


def adopt(page) -> None:
    wait_until(
        lambda: page.locator("#mem-adopt:not([hidden])").count() > 0, "a project with a missing folder is offered"
    )
    page.locator("#mem-adopt button").first.click()
    page.wait_for_selector("#mem-adopt-dialog[open]", timeout=WAIT)
    page.click("#mem-adopt-confirm")
    wait_until(lambda: "Ask before adding a package." in rows(page), "the entries were taken over")
    expect("old-shop" not in json.dumps(engine_call("GET", "projects")), "the old project is gone")


def wipe(page) -> None:
    page.click("#mem-wipe")
    page.wait_for_selector("#mem-wipe-dialog[open]", timeout=WAIT)
    page.click("#mem-wipe-confirm")
    wait_until(lambda: not engine_call("GET", "projects")["projects"], "delete all removed the project in the engine")
    wait_until(lambda: page.locator("#mem-state:not([hidden])").count() > 0, "the page says there is no project yet")
    expect("No project yet" in page.inner_text("#mem-state"), "the page names the state")
    done = page.inner_text("#mem-done")
    expect(done == "Everything about shop is deleted.", f"the page says it worked: {done!r}")


def build_app() -> None:
    """tona-app of this checkout, next to the fixture build; the pinned Go toolchain, two threads at most."""
    env = {**os.environ, "GOMAXPROCS": "2"}
    subprocess.run(
        [str(ROOT / "scripts" / "go.sh"), "-C", "app", "build", "-o", "../work/tona-app-real", "./cmd/tona-app"],
        cwd=ROOT, env=env, check=True,
    )  # fmt: skip


def run(server: Path, phone: bool) -> bool:
    """One run at one width; True when every button worked."""
    global WORK, ENGINE_PORT, APP_PORT
    from playwright.sync_api import sync_playwright

    build_app()
    TMP_BASE.mkdir(parents=True, exist_ok=True)
    WORK = Path(tempfile.mkdtemp(prefix="memory-real-", dir=TMP_BASE))
    ENGINE_PORT, APP_PORT = alloc_ports(2)
    for sub in ("home", "data", "lookback", "folder"):
        (WORK / sub).mkdir(parents=True)
    procs: list[subprocess.Popen] = []
    with contextlib.ExitStack() as stack:
        try:
            srv_log = stack.enter_context((WORK / "server.log").open("a"))
            app_log = stack.enter_context((WORK / "app.log").open("a"))
            engine = start_engine(server, srv_log)
            procs.append(engine)
            wait_engine()
            seed()
            stop_procs([engine])
            make_one_entry_noted(NOTED)
            procs[0] = start_engine(server, srv_log)
            wait_engine()
            app_proc = start_app(app_log)
            procs.append(app_proc)
            token = wait_token(app_proc)
            wait_app(app_proc)
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                size = {"width": 400, "height": 800} if phone else {"width": 1280, "height": 800}
                page = browser.new_context(viewport=size, locale="en-US").new_page()
                sign_in(page, token)
                open_page(page, phone)
                if page.locator("#mem-adopt:not([hidden])").count() == 0:
                    pick(page, "shop")
                buttons(page)
                adopt(page)
                wipe(page)
                browser.close()
            print("ok    memory page against the real server", "(phone)" if phone else "(desktop)")
            return True
        except Exception as err:
            import traceback

            traceback.print_exc()
            print(f"FAIL  memory page against the real server: {str(err)[:200]}")
            return False
        finally:
            stop_procs(procs)
            stack.close()
            shutil.rmtree(WORK, ignore_errors=True)


def find_server() -> Path | None:
    """TONA_REAL_SERVER, else the engine build of this checkout."""
    given = os.environ.get("TONA_REAL_SERVER")
    for path in ([Path(given)] if given else []) + [ROOT / "work" / "build" / "engine" / "tona-server"]:
        if path.is_file():
            return path
    return None


def run_both() -> bool:
    """The step of just test-ui: both widths, or one clear line when there is no server binary."""
    server = find_server()
    if server is None:
        print("SKIP  memory page against the real server: no tona-server (build the engine or set TONA_REAL_SERVER)")
        return True
    return all([run(server, False), run(server, True)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phone", action="store_true")
    args = ap.parse_args()
    server = find_server()
    expect(server is not None, "set TONA_REAL_SERVER to a tona-server binary")
    return 0 if run(server, args.phone) else 1


if __name__ == "__main__":
    sys.exit(main())
