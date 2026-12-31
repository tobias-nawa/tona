#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Browser tests of tona-app: the real server and UI with a fake engine (cmd/uifixture), a headless Chromium at 1280 and
400 px, content assertions and screenshots against app/uitest/baselines.

    work/venv-ui/bin/python app/uitest/run.py [--update] [--only NAME] [--shots DIR [--draft DIR]]

Setup: see app/uitest/README in docs/contribute/testing.md ("UI tests"). `--update` rewrites the baselines: look at the
pictures before you commit them.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

from compose import side_by_side
from harness import FAILURES, ROOT, VIEWPORTS, Checker, Fixture, clear_stale_fixture_dirs, fixture_binary
from memory_real import run_both
from shots_views import ALL as SHOTS_ONLY
from views import ALL, Env


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true", help="write the baselines instead of comparing")
    ap.add_argument("--only", help="run the tests whose name contains this")
    ap.add_argument("--shots", type=Path, help="recipe mode (just app-shots): every view into this folder")
    ap.add_argument("--draft", type=Path, help="with --shots: the design draft's pictures, put beside ours")
    return ap.parse_args()


def run_one(browser, binary, checker: Checker, test, tag: str, size: tuple[int, int]) -> str | None:
    """One test at one width with its own fixture; returns the failure text, or None."""
    label = f"{test.__name__} [{tag}]"
    fx = Fixture(binary)
    ctx = browser.new_context(
        viewport={"width": size[0], "height": size[1]}, color_scheme="light", reduced_motion="reduce",
        locale="en-US", timezone_id="UTC", device_scale_factor=1,
    )  # fmt: skip
    try:
        test(Env(fx, ctx, checker, tag == "phone"))
        print(f"ok    {label}")
        return None
    except Exception as err:  # every failure of a test is reported, the others still run
        print(f"FAIL  {label}: {err}")
        if not isinstance(err, AssertionError):
            traceback.print_exc()
        return label
    finally:
        ctx.close()
        fx.close()


def note_platform(checker: Checker, update: bool) -> bool:
    """On another system than CI's the pictures are not taken; False when that makes the request impossible."""
    print(f"NOTE  this system is {checker.here}: screenshots are compared only on {checker.there} (the CI image).")
    print("      The content checks run. To change baselines take the pictures of the CI run (ui-failures).")
    if update:
        print(f"--update works only on {checker.there}", file=sys.stderr)
    return not update


def run_all(args: argparse.Namespace, browser, binary, checker: Checker) -> list[str]:
    failed = []
    for test in ALL + (SHOTS_ONLY if args.shots else []):
        if args.only and args.only not in test.__name__:
            continue
        for tag, size in VIEWPORTS.items():
            failure = run_one(browser, binary, checker, test, tag, size)
            if failure:
                failed.append(failure)
    if args.shots and args.draft:
        side_by_side(browser, args.shots, args.draft)
    return failed


def main() -> int:
    args = parse_args()
    from playwright.sync_api import sync_playwright

    binary = fixture_binary()
    clear_stale_fixture_dirs()
    if args.shots:
        for old in args.shots.glob("*.png"):  # no picture of an earlier run stays
            old.unlink()
    with sync_playwright() as pw:
        installed = os.environ.get("TONA_UITEST_CHROMIUM")  # a system browser, for checks that need its codecs
        browser = pw.chromium.launch(executable_path=installed) if installed else pw.chromium.launch()
        checker = Checker(browser.new_context().new_page(), args.update, args.shots)
        if not checker.compared and not note_platform(checker, args.update):
            return 2
        failed = run_all(args, browser, binary, checker)
        browser.close()
    real_ok = True
    if not args.shots and not args.update and (not args.only or "memory" in args.only):
        real_ok = run_both()
    for line in checker.failures:
        print(f"FAIL  screenshot {line}")
    if checker.failures:
        print(f"pictures of the failures: {FAILURES}")
    return 1 if failed or checker.failures or not real_ok else 0


if __name__ == "__main__":
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / "work" / "browsers"))
    sys.exit(main())
