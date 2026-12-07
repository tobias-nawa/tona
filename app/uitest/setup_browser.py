#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Installs the pinned browser of the UI tests into work/browsers (or $PLAYWRIGHT_BROWSERS_PATH), in the layout that
playwright looks for. Downloads the one file of browser.lock.toml and checks its SHA-256 before it unpacks anything.

    python3 app/uitest/setup_browser.py
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import tomllib
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main() -> int:
    lock = tomllib.loads((HERE / "browser.lock.toml").read_text())
    home = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", ROOT / "work" / "browsers"))
    target = home / f"chromium_headless_shell-{lock['revision']}"
    if (target / "INSTALLATION_COMPLETE").exists():
        print(f"browser {lock['version']} is installed: {target}")
        return 0
    home.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=home, suffix=".zip") as tmp:
        digest = hashlib.sha256()
        with urllib.request.urlopen(lock["url"], timeout=60) as src:
            while chunk := src.read(1 << 20):
                digest.update(chunk)
                tmp.write(chunk)
        tmp.flush()
        if digest.hexdigest() != lock["sha256"]:
            print(
                f"refused: {lock['url']} has SHA-256 {digest.hexdigest()}, the lock says {lock['sha256']}",
                file=sys.stderr,
            )
            return 1
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tmp.name) as z:
            z.extractall(target)
    program = target / "chrome-headless-shell-linux64" / "chrome-headless-shell"
    program.chmod(0o755)
    (target / "INSTALLATION_COMPLETE").touch()
    (target / "DEPENDENCIES_VALIDATED").touch()
    print(f"browser {lock['version']} installed: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
