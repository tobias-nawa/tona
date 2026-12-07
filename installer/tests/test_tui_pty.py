#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The wizard of `tona setup` in a real pseudo-terminal: raw key bytes in (as a terminal sends them), the text it draws
out. Covers what the in-process tests cannot: the event loop, the parsing of escape sequences, the exit code.
Standard library only (Linux and macOS). Usage: test_tui_pty.py PATH-OF-tui_main"""

import fcntl
import os
import re
import select
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import time

# Runs in the child: the pseudo-terminal on stdin becomes the controlling terminal, then the program starts
CONTROLLING_TTY = (
    "import fcntl, os, sys, termios; fcntl.ioctl(0, termios.TIOCSCTTY, 0); os.execv(sys.argv[1], sys.argv[1:])"
)
ANSI = re.compile(rb"\x1b(?:\[[0-?]*[ -/]*[@-~]|[PX^_].*?\x1b\\|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])", re.S)
KEYS = {"enter": b"\r", "esc": b"\x1b", "down": b"\x1b[B", "up": b"\x1b[A", "space": b" "}


class Pty:
    def __init__(self, program: str, machine: str, home: str):
        self.master, slave = os.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": home, "TERM": "xterm-256color"}
        env |= {"LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}
        self.proc = subprocess.Popen(
            [sys.executable, "-c", CONTROLLING_TTY, program, machine, home],
            stdin=slave, stdout=slave, stderr=slave, env=env, start_new_session=True,
        )  # fmt: skip
        os.close(slave)
        self.seen = b""

    def read_for(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            if not select.select([self.master], [], [], min(left, 0.05))[0]:
                continue
            try:
                data = os.read(self.master, 65536)
            except OSError:
                return
            if not data:
                return
            self.seen += data

    def text(self) -> str:
        return ANSI.sub(b"", self.seen).decode("utf-8", "replace")

    def send(self, *keys: str) -> None:
        """Sends the keys and forgets what was drawn before: the next wait sees only the answer."""
        for k in keys:
            self.seen = b""
            os.write(self.master, KEYS.get(k, k.encode()))
            self.read_for(0.4)

    def wait_for(self, what: str, seconds: float = 10.0) -> str:
        end = time.monotonic() + seconds
        while what not in self.text() and time.monotonic() < end:
            self.read_for(0.1)
        if what not in self.text():
            self.close()
            raise AssertionError(f"{what!r} not on the screen:\n{self.text()}")
        return self.text()

    def exit_code(self, seconds: float = 10.0) -> int:
        try:
            return self.proc.wait(seconds)
        except subprocess.TimeoutExpired:
            self.close()
            raise AssertionError(f"the program did not end:\n{self.text()}") from None

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGKILL)
            self.proc.wait()
        os.close(self.master)


def run(program: str, machine: str):
    with tempfile.TemporaryDirectory(prefix="tona-pty-") as home:
        t = Pty(program, machine, home)
        try:
            yield t, home
        finally:
            t.close()


def test_walk_and_quit(program: str) -> None:
    for t, _ in run(program, "amd"):
        t.wait_for("What do you want to do?")
        t.wait_for("Hardware ok")
        t.send("space")  # the first task off, as a space byte
        assert "[ ] Coding with agents" in t.wait_for("Coding with agents")
        t.send("down")  # an arrow, as the escape sequence of the terminal
        assert "▸ [x] Knowledge and research" in t.wait_for("Knowledge and research")
        t.send("up")
        assert "▸ [ ] Coding with agents" in t.wait_for("Coding with agents")
        t.send("space")  # switch Coding back on, then move to Models and back with Esc
        t.send("enter")
        t.wait_for("Models — recommended pre-selected on top")
        t.send("esc")  # a lone Esc is "back"
        t.wait_for("What do you want to do?")
        t.send("?")
        t.wait_for("back, leave a field")
        t.send("esc")
        t.wait_for("What do you want to do?")
        t.send("q")
        assert t.exit_code() == 0


def test_whole_run(program: str) -> None:
    for t, home in run(program, "amd"):
        t.wait_for("What do you want to do?")
        t.send("enter")
        t.wait_for("Models — recommended pre-selected on top")
        t.send("enter")
        t.wait_for("Start at login")
        t.send("enter")
        t.wait_for("Ready to install")
        t.send("enter")
        t.wait_for("Tona is installed")
        t.send("enter")
        t.wait_for("What next")
        assert os.path.exists(os.path.join(home, ".zshrc"))
        t.send("enter")
        assert t.exit_code() == 0


def test_no_gpu(program: str) -> None:
    for t, _ in run(program, "nvidia"):
        t.wait_for("Tona has no backend for this graphics card yet.")
        t.send("enter")
        assert t.exit_code() == 0


def main() -> int:
    program = sys.argv[1]
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(program)
            print(f"{name}: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
