# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""What the browser tests of tona-app stand on: the fixture program (the real server and UI, a fake engine), a browser
page per viewport, and the comparison of a screenshot with its committed baseline.

The comparison runs in the browser itself (canvas), so no image library is needed: a pixel differs when a colour channel
differs by more than CHANNEL, and a picture passes when at most RATIO of its pixels differ. A failed comparison writes
the picture and a diff next to the baseline in `work/ui-failures/`.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINES = HERE / "baselines"
FAILURES = ROOT / "work" / "ui-failures"
CHANNEL = 24  # of 255: anti-aliasing of text differs by a few steps between machines
RATIO = 0.001  # share of pixels that may differ: a recoloured button of 2500 px on 1280 x 800 must show
VIEWPORTS = {"desktop": (1280, 800), "phone": (400, 800)}

# Runs in a blank page: loads both PNGs, compares them pixel by pixel, returns the count and a diff picture
COMPARE_JS = """
async ([a, b, channel]) => {
  const load = (src) => new Promise((ok, no) => {
    const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = src;
  });
  const [x, y] = await Promise.all([load(a), load(b)]);
  if (x.width !== y.width || x.height !== y.height) return { size: [x.width, x.height, y.width, y.height] };
  const data = (img) => {
    const c = document.createElement("canvas"); c.width = img.width; c.height = img.height;
    const g = c.getContext("2d"); g.drawImage(img, 0, 0); return g.getImageData(0, 0, c.width, c.height);
  };
  const p = data(x), q = data(y), out = new ImageData(x.width, x.height);
  let diff = 0;
  for (let i = 0; i < p.data.length; i += 4) {
    const d = Math.max(Math.abs(p.data[i] - q.data[i]), Math.abs(p.data[i + 1] - q.data[i + 1]),
      Math.abs(p.data[i + 2] - q.data[i + 2]));
    const bad = d > channel;
    diff += bad ? 1 : 0;
    out.data.set(bad ? [255, 0, 0, 255] : [q.data[i], q.data[i + 1], q.data[i + 2], 80], i);
  }
  const c = document.createElement("canvas"); c.width = x.width; c.height = x.height;
  c.getContext("2d").putImageData(out, 0, 0);
  return { diff, total: x.width * x.height, picture: c.toDataURL("image/png") };
}
"""


class Fail(AssertionError):
    pass


def expect(ok: object, what: str) -> None:
    if not ok:
        raise Fail(what)


def parse_ready_line(line: str) -> tuple[str, int, int, int]:
    """Parse `ready <link> control=<port> engine=<port>` printed by uifixture."""
    parts = line.split()
    expect(len(parts) >= 2 and parts[0] == "ready", f"the fixture did not start: {line!r}")
    link = parts[1]
    parsed = urllib.parse.urlsplit(link)
    expect(parsed.port is not None, f"missing app port in fixture link: {line!r}")
    fields = dict(item.split("=", 1) for item in parts[2:] if "=" in item)
    expect("control" in fields and "engine" in fields, f"missing control or engine port: {line!r}")
    return link, parsed.port, int(fields["control"]), int(fields["engine"])


# The fixture's data folders live in the work tree: /tmp is often a RAM disk with a fixed inode count.
FIXTURE_TMP = ROOT / "work" / "tmp" / "uifixture"


def clear_stale_fixture_dirs(max_age_s: float = 3600.0) -> None:
    """Remove data folders that a killed fixture left behind. Younger ones may belong to a run that is still going."""
    if not FIXTURE_TMP.is_dir():
        return
    now = time.time()
    for entry in FIXTURE_TMP.glob("tona-uifixture-*"):
        try:
            if now - entry.stat().st_mtime > max_age_s:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            pass


def _read_ready_line(stream, timeout: float = 30.0) -> str:
    result: list[str] = []
    done = threading.Event()

    def _reader() -> None:
        try:
            result.append(stream.readline())
        finally:
            done.set()

    threading.Thread(target=_reader, daemon=True).start()
    if not done.wait(timeout):
        raise Fail(f"timed out after {timeout:.0f}s waiting for fixture ready line")
    return result[0].strip() if result else ""


class Fixture:
    """The fixture on three ephemeral ports (never 8662). `link` signs in; `engine(state)` switches the engine."""

    def __init__(self, binary: Path, extra_args: list[str] | None = None):
        cmd = [str(binary), "-port", "0", "-control-port", "0", "-engine-port", "0", "-tmp-dir", str(FIXTURE_TMP)]
        cmd.append("-exit-on-stdin-eof")  # a killed test run closes the pipe, and the fixture removes its folder
        if extra_args:
            cmd.extend(extra_args)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            line = _read_ready_line(self.proc.stdout, timeout=30.0)
            self.link, self.port, self.control, self.engine_port = parse_ready_line(line)
        except Exception:
            self.close()
            raise

    def engine(self, state: str) -> None:
        req = urllib.request.Request(f"http://127.0.0.1:{self.control}/engine?state={state}", method="POST")
        urllib.request.urlopen(req, timeout=10).read()

    def slow_hold(self, prefill: bool = False, tail: bool = True) -> None:
        """Arm a one-shot latch on the next slow stream so the test releases prefill/tail deterministically."""
        p, t = ("1" if prefill else "0"), ("1" if tail else "0")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.control}/slow?action=hold&prefill={p}&tail={t}",
            method="POST",
        )
        urllib.request.urlopen(req, timeout=10).read()

    def slow_release(self, phase: str = "tail") -> None:
        """Release a latched slow stream phase ('prefill', 'tail', or 'all')."""
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.control}/slow?action=release&phase={phase}",
            method="POST",
        )
        urllib.request.urlopen(req, timeout=10).read()

    def app(self, state: str) -> None:
        """Stop ("down") or start ("up") the app's server on its port, as a restart of tona-app does: the sessions in
        memory are gone, the ones on disk stay."""
        req = urllib.request.Request(f"http://127.0.0.1:{self.control}/app?state={state}", method="POST")
        urllib.request.urlopen(req, timeout=10).read()

    def models(self, state: str) -> None:
        req = urllib.request.Request(f"http://127.0.0.1:{self.control}/models?state={state}", method="POST")
        urllib.request.urlopen(req, timeout=10).read()

    def update_status(self, available: bool, version: str = "1.0.1") -> None:
        flag = "1" if available else "0"
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.control}/update-status?available={flag}&version={version}",
            method="POST",
        )
        urllib.request.urlopen(req, timeout=10).read()

    def seed_cited_chat(self) -> dict[str, str]:
        req = urllib.request.Request(f"http://127.0.0.1:{self.control}/seed-cited-chat", method="POST")
        return json.loads(urllib.request.urlopen(req, timeout=10).read().decode("utf-8"))

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)


def platform() -> str:
    """The system the pictures are taken on, e.g. ubuntu-24.04: text is drawn a little differently per distribution."""
    info = {}
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            key, _, value = line.partition("=")
            info[key] = value.strip().strip('"')
    except OSError:
        pass
    return f"{info.get('ID', sys.platform)}-{info.get('VERSION_ID', 'unknown')}"


def baseline_platform() -> str:
    return (BASELINES / "PLATFORM").read_text().strip()


def wait_for_fonts(page) -> None:
    page.evaluate("document.fonts.ready.then(() => true)")


def shot(page, checker: Checker, name: str, mask: list | None = None) -> None:
    """Screenshot of the whole page in its viewport, compared with baselines/<name>.png (or written with --update)."""
    if not checker.compared:
        return
    wait_for_fonts(page)
    png = page.screenshot(animations="disabled", caret="hide", mask=mask or [], mask_color="#808080", timeout=15000)
    checker.compare(name, png)


class Checker:
    """Compares pictures with the baselines, which belong to one system (baselines/PLATFORM, the image of CI). Anywhere
    else the content checks run and the pictures are not taken: they would differ in the text rendering alone."""

    def __init__(self, blank_page, update: bool, shots: Path | None = None):
        self.blank, self.update, self.failures = blank_page, update, []
        self.shots = shots  # recipe mode (just app-shots): write every picture here, compare nothing, on any system
        self.here, self.there = platform(), baseline_platform()
        self.compared = shots is not None or self.here == self.there

    def compare(self, name: str, png: bytes) -> None:
        if not self.compared:
            return
        if self.shots is not None:
            self.shots.mkdir(parents=True, exist_ok=True)
            (self.shots / f"{name}.png").write_bytes(png)
            return
        base = BASELINES / f"{name}.png"
        if self.update:
            base.write_bytes(png)
            return
        if not base.exists():
            self.failures.append(f"{name}: no baseline (take {name}.actual.png from the CI artifact ui-failures)")
            self.save(name, png, None)
            return
        uri = lambda data: "data:image/png;base64," + base64.b64encode(data).decode()  # noqa: E731
        got = self.blank.evaluate(COMPARE_JS, [uri(png), uri(base.read_bytes()), CHANNEL])
        if "size" in got:
            self.failures.append(f"{name}: size {got['size'][:2]} but the baseline is {got['size'][2:]}")
            self.save(name, png, None)
        elif got["diff"] > RATIO * got["total"]:
            self.failures.append(f"{name}: {got['diff']} of {got['total']} pixels differ (limit {RATIO:.1%})")
            self.save(name, png, got["picture"])

    @staticmethod
    def save(name: str, png: bytes, diff_uri: str | None) -> None:
        FAILURES.mkdir(parents=True, exist_ok=True)
        (FAILURES / f"{name}.actual.png").write_bytes(png)
        if diff_uri:
            (FAILURES / f"{name}.diff.png").write_bytes(base64.b64decode(diff_uri.split(",", 1)[1]))


def fixture_binary() -> Path:
    path = Path(os.environ.get("TONA_UIFIXTURE", ROOT / "work" / "uifixture"))
    if not path.exists():
        sys.exit(f"{path} is missing: scripts/go.sh -C app build -o ../work/uifixture ./cmd/uifixture")
    return path


def settle(seconds: float = 0.3) -> None:
    time.sleep(seconds)


def wait_until(check, what: str, seconds: float = 15.0) -> None:
    """Polls `check()` until it is true. (wait_for_function evaluates script; the page's CSP forbids that.)"""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.05)
    raise Fail(f"timed out: {what}")
