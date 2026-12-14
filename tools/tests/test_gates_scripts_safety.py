# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/gates/scripts_safety.py."""

import pytest
import scripts_safety
from conftest import commit_all, write


@pytest.mark.parametrize(
    "src",
    [
        'import subprocess\nsubprocess.run(["bash", "-c", f"echo {x}"])\n',
        'import subprocess\nsubprocess.Popen(["sh", "-ec", "echo %s" % x])\n',
        'import subprocess\nsubprocess.check_output(["/bin/bash", "-lc", "echo {}".format(x)])\n',
        'import subprocess\nsubprocess.check_call(["bash", "-c", "echo " + x])\n',
        'import subprocess as sp\nsp.run(args=["sh", "-c", f"rm {p}"])\n',
        'from subprocess import Popen\nPopen(["/usr/bin/bash", "-e", "-c", f"cat {p}"])\n',
        (
            "import subprocess\n"
            "def start(files):\n"
            '    loop = f"cat {files}"\n'
            '    cmd = ["systemd-run", "--user", "bash", "-c", loop]\n'
            "    subprocess.Popen(cmd)\n"
        ),
        (
            "import subprocess\n"
            "def start(x):\n"
            '    script: str = f"echo {x}"\n'
            '    subprocess.run(["bash", "-c", script])\n'
        ),
        (
            "import subprocess\n"
            "def start(cond, x):\n"
            "    if cond:\n"
            '        script = f"echo {x}"\n'
            "    else:\n"
            '        script = "echo safe"\n'
            '    subprocess.run(["bash", "-c", script])\n'
        ),
        (
            "import subprocess\n"
            "def start(cond, x):\n"
            '    script = "echo safe"\n'
            "    if cond:\n"
            '        script = f"echo {x}"\n'
            '    subprocess.run(["bash", "-c", script])\n'
        ),
        (
            "import subprocess\n"
            "def start(items):\n"
            "    for item in items:\n"
            '        script = f"echo {item}"\n'
            '    subprocess.run(["bash", "-c", script])\n'
        ),
        (
            "import subprocess\n"
            "def start(x):\n"
            "    try:\n"
            '        script = f"echo {x}"\n'
            "    finally:\n"
            '        subprocess.run(["bash", "-c", script])\n'
        ),
        'import subprocess\nfn = lambda x: subprocess.run(["bash", "-c", f"echo {x}"])\n',
        (
            "import subprocess\n"
            "def start(x):\n"
            '    script = f"echo {x}"\n'
            '    return lambda y: subprocess.run(["bash", "-c", script])\n'
        ),
        ('import subprocess\ndef start(cond, x):\n    if cond:\n        subprocess.run(["bash", "-c", f"echo {x}"])\n'),
    ],
)
def test_rule1_flags_dynamic_shell_c_interpolation(src):
    problems = scripts_safety.check_file("scripts/helper.py", src)
    assert len(problems) == 1
    assert "dynamic string interpolation" in problems[0]


@pytest.mark.parametrize(
    "src",
    [
        (
            "import subprocess\n"
            "def run(x):\n"
            '    cmd = f"echo {x}"\n'
            '    cmd = subprocess.check_output(["bash", "-c", cmd])\n'
            "    return cmd\n"
        ),
        (
            "import subprocess\n"
            "def run(x):\n"
            '    cmd = ["bash", "-c", f"echo {x}"]\n'
            "    cmd = subprocess.run(cmd, check=True)\n"
            "    return cmd\n"
        ),
        (
            "import subprocess\n"
            "def run(x):\n"
            '    cmd = f"echo {x}"\n'
            '    cmd: bytes = subprocess.check_output(["bash", "-c", cmd])\n'
            "    return cmd\n"
        ),
        (
            "import subprocess\n"
            "def run(x):\n"
            '    cmd = f"echo {x}"\n'
            '    cmd += subprocess.check_output(["bash", "-c", cmd], text=True)\n'
            "    return cmd\n"
        ),
    ],
)
def test_rule1_flags_self_reassignment_rhs_before_lhs(src):
    problems = scripts_safety.check_file("scripts/helper.py", src)
    assert len(problems) == 1
    assert "dynamic string interpolation" in problems[0]


@pytest.mark.parametrize(
    "src",
    [
        'import subprocess\nsubprocess.run(["bash", "-c", \'cat "$@" > /dev/null\', "_", *files])\n',
        'import subprocess\nsubprocess.run(["bash", "scripts/check.sh", f"{arg}"])\n',
        'import subprocess\nsubprocess.run(["bash", "-c", "set -e\\n" + "echo ok"])\n',
        'def run(cmd): pass\nrun(["bash", "-c", f"echo {x}"])\n',
        (
            "import subprocess\n"
            "def start(cond, x):\n"
            '    script = f"echo {x}"\n'
            "    if cond:\n"
            '        script = "echo safe"\n'
            '        subprocess.run(["bash", "-c", script])\n'
        ),
        (
            "import subprocess\n"
            "def start(cond, x):\n"
            '    script = f"echo {x}"\n'
            "    if cond:\n"
            '        script = "echo one"\n'
            "    else:\n"
            '        script = "echo two"\n'
            '    subprocess.run(["bash", "-c", script])\n'
        ),
        (
            "import subprocess\n"
            "def start(x):\n"
            '    script = f"echo {x}"\n'
            '    return lambda script: subprocess.run(["bash", "-c", script])\n'
        ),
    ],
)
def test_rule1_allows_positional_args_static_scripts_and_direct_argv(src):
    assert scripts_safety.check_file("tools/helper.py", src) == []


def test_rule1_skips_test_files():
    bad = 'import subprocess\nsubprocess.run(["bash", "-c", f"echo {x}"])\n'
    assert scripts_safety.check_file("tools/tests/test_sample.py", bad) == []
    assert scripts_safety.check_file("scripts/test_sample.py", bad) == []
    assert scripts_safety.check_file("other/script.py", bad) == []


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        ("import sys\ntext = sys.stdin.read()\n", "sys.stdin.read()"),
        ("import sys\nline = sys.stdin.readline()\n", "sys.stdin.readline()"),
        ("import sys\nsys.stdout.write('ok\\n')\n", "sys.stdout.write()"),
        ('import sys\nprint("data")\n', "print() to stdout"),
        ('open("out.txt", "r")\n', 'encoding="utf-8"'),
        ('open("out.txt", "w", encoding="utf-8")\n', 'newline="\\n"'),
        ('from pathlib import Path\nPath("a").open("w")\n', 'encoding="utf-8"'),
        ('from pathlib import Path\nPath("a").read_text()\n', 'encoding="utf-8"'),
        ('from pathlib import Path\nPath("a").write_text("x", encoding="utf-8")\n', 'newline="\\n"'),
        ('from pathlib import Path\nPath("a").write_text("x", newline="\\n")\n', 'encoding="utf-8"'),
    ],
)
def test_rule2_flags_release_script_utf8_lf_violations(src, expected):
    problems = scripts_safety.check_file("scripts/release_example.py", src)
    assert any(expected in p for p in problems), f"expected {expected!r} in {problems}"


def test_rule2_allows_binary_utf8_lf_and_stderr_in_release_scripts():
    src = """\
import sys
from pathlib import Path

def main():
    raw = sys.stdin.buffer.read().decode("utf-8")
    with Path("a.bin").open("rb") as fh:
        _ = fh.read()
    with open("b.bin", "wb") as fh:
        fh.write(b"ok")
    with open("c.txt", "r", encoding="utf-8") as fh:
        _ = fh.read()
    with open("d.txt", "w", encoding="utf-8", newline="\\n") as fh:
        fh.write(raw)
    _ = Path("c.txt").read_text(encoding="utf-8")
    Path("d.txt").write_text(raw, encoding="utf-8", newline="\\n")
    sys.stdout.buffer.write(b"ok\\n")
    print("status message", file=sys.stderr)
"""
    assert scripts_safety.check_file("scripts/release_example.py", src) == []
    # Non-release scripts are not subject to Rule 2.
    assert scripts_safety.check_file("scripts/other_tool.py", 'print("hello")\n') == []


def test_syntax_error_is_reported():
    problems = scripts_safety.check_file("scripts/broken.py", "def bad(:\n")
    assert len(problems) == 1 and "syntax error" in problems[0]


def test_cli_runs_on_repo(repo):
    write(repo, "scripts/ok.py", 'import subprocess\nsubprocess.run(["bash", "-c", \'echo "$1"\', "_", "x"])\n')
    commit_all(repo)
    assert scripts_safety.main([]) == 0
    assert scripts_safety.main(["scripts/ok.py"]) == 0

    write(repo, "scripts/release_bad.py", "import sys\n_ = sys.stdin.read()\n")
    commit_all(repo)
    assert scripts_safety.main([]) == 1


@pytest.mark.parametrize(
    "src",
    [
        (
            "import urllib.request\n"
            'req = urllib.request.Request("https://example.com", headers={"Authorization": "Bearer x"})\n'
            "urllib.request.urlopen(req, timeout=10)\n"
        ),
        (
            "import urllib.request\n"
            'headers = {"authorization": "Bearer x"}\n'
            'urllib.request.urlopen(urllib.request.Request("https://example.com", headers=headers))\n'
        ),
        (
            "from urllib.request import Request, urlopen\n"
            'req = Request("https://example.com", headers={"Authorization": "Bearer x"})\n'
            "urlopen(req, timeout=10)\n"
        ),
        (
            "import urllib.request as ur\n"
            'req = ur.Request("https://example.com", headers={"Authorization": "Bearer x"})\n'
            "ur.urlopen(req, timeout=10)\n"
        ),
        (
            "from urllib import request\n"
            'req = request.Request("https://example.com", headers={"Authorization": "Bearer x"})\n'
            "request.urlopen(req, timeout=10)\n"
        ),
    ],
)
def test_rule3_flags_urlopen_with_authorization_header(src):
    problems = scripts_safety.check_file("tools/fetch.py", src)
    assert len(problems) == 1
    assert "Authorization" in problems[0] and "build_opener" in problems[0]


@pytest.mark.parametrize(
    "src",
    [
        'import urllib.request\nurllib.request.urlopen("https://example.com", timeout=10)\n',
        (
            "import urllib.request\n"
            'req = urllib.request.Request("https://example.com", headers={"Authorization": "Bearer x"})\n'
            "urllib.request.build_opener(urllib.request.HTTPRedirectHandler()).open(req, timeout=10)\n"
        ),
    ],
)
def test_rule3_allows_unauthenticated_urlopen_and_build_opener(src):
    assert scripts_safety.check_file("tools/fetch.py", src) == []
