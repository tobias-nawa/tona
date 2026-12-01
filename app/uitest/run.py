#!/usr/bin/env python3
"""Browser tests of tona-app: the real server and UI with a fake engine (cmd/uifixture), a headless Chromium at 1280 and
400 px, content assertions and screenshots against app/uitest/baselines.

    work/venv-ui/bin/python app/uitest/run.py [--update] [--only NAME] [--keep-going]

Setup: see app/uitest/README in docs/contribute/testing.md ("UI tests"). `--update` rewrites the baselines: look at the
pictures before you commit them.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback

from harness import FAILURES, ROOT, VIEWPORTS, Checker, Fixture, fixture_binary
from views import ALL, Env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true", help="write the baselines instead of comparing")
    ap.add_argument("--only", help="run the tests whose name contains this")
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    binary = fixture_binary()
    failed = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        blank = browser.new_context().new_page()
        checker = Checker(blank, args.update)
        if not checker.compared:
            expected = checker.there
            print(f"NOTE  this system is {checker.here}: screenshots are compared only on {expected} (the CI image).")
            print("      The content checks run. To change baselines take the pictures of the CI run (ui-failures).")
            if args.update:
                print(f"--update works only on {expected}", file=sys.stderr)
                return 2
        for test in ALL:
            if args.only and args.only not in test.__name__:
                continue
            for tag, (width, height) in VIEWPORTS.items():
                label = f"{test.__name__} [{tag}]"
                fx = Fixture(binary)
                ctx = browser.new_context(
                    viewport={"width": width, "height": height}, color_scheme="light", reduced_motion="reduce",
                    locale="en-US", timezone_id="UTC", device_scale_factor=1,
                )  # fmt: skip
                try:
                    test(Env(fx, ctx, checker, tag == "phone"))
                    print(f"ok    {label}")
                except Exception as err:  # every failure of a test is reported, the others still run
                    failed.append(label)
                    print(f"FAIL  {label}: {err}")
                    if not isinstance(err, AssertionError):
                        traceback.print_exc()
                finally:
                    ctx.close()
                    fx.close()
        browser.close()
    for line in checker.failures:
        print(f"FAIL  screenshot {line}")
    if checker.failures:
        print(f"pictures of the failures: {FAILURES}")
    return 1 if failed or checker.failures else 0


if __name__ == "__main__":
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / "work" / "browsers"))
    sys.exit(main())
