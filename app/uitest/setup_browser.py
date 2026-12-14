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
import shutil
import sys
import tempfile
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuses any redirect whose resolved target does not use HTTPS."""

    def redirect_request(self, req, *args):  # args: fp, code, msg, headers, newurl
        fp, code, msg, headers, newurl = args
        raw = urllib.parse.urlsplit(newurl)
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        parsed = urllib.parse.urlsplit(resolved)
        if (raw.scheme and not raw.hostname) or parsed.scheme.lower() != "https" or not parsed.hostname:
            raise urllib.error.HTTPError(
                resolved, code, f"refused non-https redirect to {parsed.scheme or 'unknown'}", headers, fp
            )
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _validate_https_url(url: object) -> str:
    if not isinstance(url, str) or not url.startswith("https://") or not urllib.parse.urlsplit(url).hostname:
        raise ValueError(f"refused non-https browser URL: {url!r}")
    return url


def _open_url(url: str, timeout: int = 60):
    _validate_https_url(url)
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    return opener.open(urllib.request.Request(url), timeout=timeout)


def _download_archive(url: str, expected_size: int, expected_sha256: str, home: Path) -> Path | None:
    fd, raw_name = tempfile.mkstemp(dir=home, suffix=".zip")
    tmp_path = Path(raw_name)
    try:
        digest = hashlib.sha256()
        total_bytes = 0
        with os.fdopen(fd, "wb") as tmp_file, _open_url(url, timeout=60) as src:
            while chunk := src.read(1 << 20):
                total_bytes += len(chunk)
                if total_bytes > expected_size:
                    print(
                        f"refused: {url} exceeded locked size {expected_size} bytes",
                        file=sys.stderr,
                    )
                    tmp_path.unlink(missing_ok=True)
                    return None
                digest.update(chunk)
                tmp_file.write(chunk)
        if total_bytes != expected_size:
            print(
                f"refused: {url} has size {total_bytes}, the lock says {expected_size}",
                file=sys.stderr,
            )
            tmp_path.unlink(missing_ok=True)
            return None
        if digest.hexdigest() != expected_sha256:
            print(
                f"refused: {url} has SHA-256 {digest.hexdigest()}, the lock says {expected_sha256}",
                file=sys.stderr,
            )
            tmp_path.unlink(missing_ok=True)
            return None
        return tmp_path
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _extract_atomic(archive: Path, target: Path, home: Path) -> None:
    stage = Path(tempfile.mkdtemp(dir=home, prefix=f".{target.name}.tmp-"))
    try:
        with zipfile.ZipFile(archive) as z:
            z.extractall(stage)
        program = stage / "chrome-headless-shell-linux64" / "chrome-headless-shell"
        program.chmod(0o755)
        (stage / "INSTALLATION_COMPLETE").touch()
        (stage / "DEPENDENCIES_VALIDATED").touch()
        if target.exists():
            shutil.rmtree(target)
        stage.replace(target)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def main() -> int:
    lock = tomllib.loads((HERE / "browser.lock.toml").read_text(encoding="utf-8"))
    home = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", ROOT / "work" / "browsers"))
    target = home / f"chromium_headless_shell-{lock['revision']}"
    if (target / "INSTALLATION_COMPLETE").exists():
        print(f"browser {lock['version']} is installed: {target}")
        return 0
    url = lock.get("url")
    try:
        _validate_https_url(url)
    except ValueError as err:
        print(str(err), file=sys.stderr)
        return 1
    expected_size = lock.get("size")
    if not isinstance(expected_size, int) or isinstance(expected_size, bool) or expected_size <= 0:
        print(f"refused: invalid locked size {expected_size!r}", file=sys.stderr)
        return 1
    home.mkdir(parents=True, exist_ok=True)
    archive = _download_archive(url, expected_size, lock["sha256"], home)
    if archive is None:
        return 1
    try:
        _extract_atomic(archive, target, home)
    finally:
        archive.unlink(missing_ok=True)
    print(f"browser {lock['version']} installed: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
