#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The project memory page against the real engine routes (#1642): a real tona-server without a model, a real tona-app,
a headless Chromium, every button once. The fake engine of the other UI tests cannot find a mismatch between the page
and the engine, so this run exists next to them. It is not part of `just test-ui`: it needs a tona-server binary.

    TONA_REAL_SERVER=<tona-server> work/venv-ui/bin/python app/uitest/memory_real.py [--phone]

Both programs run on private ports with their own HOME and data folders, never the user's.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from harness import ROOT, Fail, expect, wait_until

WORK = ROOT / "work" / "tmp" / "memory-real"
ENGINE_PORT = 47231
APP_PORT = 47232
PROJECT = "0123456789abcdef"
OLD_PROJECT = "fedcba9876543210"
WAIT = 15000
# Built from parts so that no secret scanner sees a literal one in this file.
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


def start_programs(server: Path) -> list[subprocess.Popen]:
    shutil.rmtree(WORK, ignore_errors=True)
    for sub in ("home", "data", "lookback", "folder"):
        (WORK / sub).mkdir(parents=True)
    env = {
        **os.environ,
        "HOME": str(WORK / "home"),
        "XDG_DATA_HOME": str(WORK / "home" / "data"),
        "XDG_CONFIG_HOME": str(WORK / "home" / "cfg"),
        "TONA_LOOKBACK_CACHE_DIR": str(WORK / "lookback"),
    }
    eng = subprocess.Popen(
        [str(server), "/nonexistent.gguf", "--backend", "cpu", "--host", "127.0.0.1", "--port", str(ENGINE_PORT),
         "--allow-no-auth", "--lazy-load"],
        env=env, stdout=(WORK / "server.log").open("w"), stderr=subprocess.STDOUT,
    )  # fmt: skip
    app = subprocess.Popen(
        [str(ROOT / "work" / "tona-app-real"), "--port", str(APP_PORT), "--engine", f"http://127.0.0.1:{ENGINE_PORT}",
         "--data-dir", str(WORK / "data"), "--token-file", str(WORK / "home" / "app-token"),
         "--engine-control", "off", "--print-url"],
        env=env, stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    return [eng, app]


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
    # all projects
    page.click("#mem-default")
    wait_until(lambda: page.get_attribute("#mem-default", "aria-checked") == "true", "all projects on in the page")
    expect(engine_call("GET", "projects")["default_enabled"] is True, "all projects on in the engine")
    page.click("#mem-default")
    wait_until(lambda: page.get_attribute("#mem-default", "aria-checked") == "false", "all projects off")
    # add, refused secret, edit
    page.fill("#mem-text", "Prefer small functions.")
    page.click("#mem-add-btn")
    wait_until(lambda: "Prefer small functions." in rows(page), "add shows the entry")
    expect("Prefer small functions." in texts_in_engine(), "add reached the engine")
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
    # make firm (an entry that is noted): the engine marks entries made by hand as sure, so only the call is checked
    # when a noted entry exists
    noted = page.locator("#mem-list [data-act=firm]")
    if noted.count():
        noted.first.click()
        wait_until(lambda: page.locator("#mem-list [data-act=firm]").count() == noted.count() - 1, "make firm")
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phone", action="store_true")
    args = ap.parse_args()
    server = Path(os.environ.get("TONA_REAL_SERVER", ""))
    expect(server.is_file(), "set TONA_REAL_SERVER to a tona-server binary")
    from playwright.sync_api import sync_playwright

    procs = start_programs(server)
    try:
        wait_engine()
        seed()
        token = ""
        for _ in range(100):
            tokfile = WORK / "home" / "app-token"
            if tokfile.exists() and tokfile.read_text().strip():
                token = tokfile.read_text().split()[0]
                break
            time.sleep(0.2)
        expect(token, "the app wrote no token")
        time.sleep(1)
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            size = {"width": 400, "height": 800} if args.phone else {"width": 1280, "height": 800}
            page = browser.new_context(viewport=size, locale="en-US").new_page()
            sign_in(page, token)
            open_page(page, args.phone)
            adopt_first = page.locator("#mem-adopt:not([hidden])").count() > 0
            if not adopt_first:
                pick(page, "shop")
            buttons(page)
            adopt(page)
            wipe(page)
            browser.close()
        print("ok    memory page against the real server", "(phone)" if args.phone else "(desktop)")
        return 0
    except Exception as err:
        import traceback

        traceback.print_exc()
        print(f"FAIL  memory page against the real server: {str(err)[:200]}")
        return 1
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    sys.exit(main())
