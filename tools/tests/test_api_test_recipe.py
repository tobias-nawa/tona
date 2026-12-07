# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import re
import subprocess
import time

from conftest import ROOT


def server_line() -> str:
    text = (ROOT / "justfile").read_text()
    body = text.split("\n_api-test:\n", 1)[1].split("\n\n", 1)[0]
    return next(line.strip() for line in body.splitlines() if "tona-server" in line and line.rstrip().endswith("&"))


def test_the_server_is_started_with_exec_in_a_subshell():
    # $! must be the server itself, or the EXIT trap kills a shell and leaves the server holding the GPU lock (#93)
    line = server_line()
    assert re.match(r"^\( \{\{env\}\} exec \{\{limited\}\} .*\) &$", line), line


def run_pattern(start: str, tmp_path) -> bool:
    """Start a stand-in server the way the recipe does, kill $!, report whether the stand-in (its own pid) survived."""
    marker = tmp_path / "alive"
    fake = tmp_path / "server.sh"
    fake.write_text(f"#!/bin/sh\necho $$ > {marker}\nexec sleep 30\n")
    fake.chmod(0o755)
    env_sh = tmp_path / "env.sh"
    env_sh.write_text("true\n")
    # The recipe sets its EXIT trap first; with a trap set, bash does not exec the last command of a forked subshell
    # by itself, so the subshell stays between $! and the server.
    script = f"""
set -eu
trap 'true' EXIT
rm -f {marker}
{start.replace("ENV", f"source {env_sh} &&").replace("SERVER", str(fake))}
pid=$!
for _ in $(seq 50); do [ -e {marker} ] && break; sleep 0.1; done
kill "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true
sleep 0.3
srv=$(cat {marker})
kill -0 "$srv" 2>/dev/null && echo survived || echo gone
kill "$srv" 2>/dev/null || true
"""
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30, check=False)
    time.sleep(0.1)
    return "survived" in out.stdout


def test_exec_in_a_subshell_leaves_no_server_and_the_old_form_did(tmp_path):
    assert run_pattern("ENV SERVER >/dev/null 2>&1 &", tmp_path)  # the old form: the server outlived the kill
    assert not run_pattern("( ENV exec SERVER >/dev/null 2>&1 ) &", tmp_path)
