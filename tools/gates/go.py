# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Go gates of tona-app (app/) and tona-parse (app/parse/) using the pinned Go of scripts/go.sh (toolchain/go.toml).

Usage: go.py fmt [FILE...]   gofmt: every given .go file under app/ is formatted (no files: all of them)
       go.py vet             go vet ./... in app/ and app/parse/, for every target system of the cross-compile check
       go.py vuln            govulncheck ./... in app/ and app/parse/ (toolchain/go.toml); needs the network

Why gofmt and vet and not more: they are part of the pinned toolchain, so they add no dependency. govulncheck reads
the vulnerability database at vuln.go.dev and sends it the names of the modules in use; it runs when go.mod/go.sum
changes and in CI on all files.
"""

import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from common import fail_if_empty, gate_files, repo_root, report

# The Go modules and target systems tona-app/tona-parse build for; vet per system sees files behind build tags too.
MODULES = ("app", "app/parse")
TARGETS = [
    ("linux", "amd64"),
    ("linux", "arm64"),
    ("darwin", "arm64"),
    ("darwin", "amd64"),
    ("windows", "amd64"),
    ("windows", "arm64"),
]


def git_bash() -> str:
    """bash.exe of Git for Windows: PATH may hold WSL's System32 bash, which cannot run scripts/go.sh."""
    git = shutil.which("git")
    if git:
        # <git>/cmd/git.exe or <git>/bin/git.exe: bash.exe is in <git>/bin and <git>/usr/bin
        base = os.path.dirname(os.path.dirname(os.path.realpath(git)))
        for sub in ("bin", "usr/bin"):
            cand = os.path.join(base, sub, "bash.exe")
            if os.path.isfile(cand):
                return cand
    for var in ("ProgramFiles", "ProgramW6432", "LocalAppData"):
        cand = os.path.join(os.environ.get(var, ""), "Git", "bin", "bash.exe")
        if os.environ.get(var) and os.path.isfile(cand):
            return cand
    raise SystemExit(
        "go.py: bash.exe of Git for Windows not found; install Git for Windows (https://gitforwindows.org)"
    )


def is_windows() -> bool:
    return os.name == "nt"


def go_command(root: Path) -> list[str]:
    script = str(root / "scripts/go.sh")
    # Windows cannot execute a shebang script (WinError 193)
    return [git_bash(), script] if is_windows() else [script]


def go(*args: str, cwd: str = "app", env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    root = repo_root()
    return subprocess.run(
        [*go_command(root), *args],
        capture_output=True,
        text=True,
        cwd=root / cwd,
        env={**os.environ, **(env or {})},
        check=False,
    )


def fmt(argv: list[str]) -> int:
    files, explicit = gate_files(argv, (".go",))
    # Only tona-app is Go; bench/ has a Containerfile named .go
    files = [f for f in files if f.startswith("app/")]
    if not explicit:
        fail_if_empty(files, "gofmt")
    if not files:
        return report("gofmt", [], 0, "")
    out = go("gofmt", "-l", *[str(repo_root() / f) for f in files])
    if out.returncode != 0:
        return report("gofmt", [out.stderr.strip()], len(files), "Fix the syntax error.")
    root = str(repo_root()) + os.sep
    problems = [f"{line.removeprefix(root)}: not gofmt-formatted" for line in out.stdout.splitlines()]
    return report("gofmt", problems, len(files), "Run `just fmt` (or scripts/go.sh gofmt -w FILE).")


def vet() -> int:
    problems = []
    for module in MODULES:
        for goos, goarch in TARGETS:
            out = go("vet", "./...", cwd=module, env={"GOOS": goos, "GOARCH": goarch, "CGO_ENABLED": "0"})
            if out.returncode != 0:
                problems.append(f"{module} ({goos}/{goarch}):\n{(out.stdout + out.stderr).strip()}")
    return report("go vet", problems, len(MODULES) * len(TARGETS), "Fix what vet names.")


def vuln() -> int:
    with open(repo_root() / "toolchain/go.toml", "rb") as fh:
        tool = tomllib.load(fh)["tools"]["govulncheck"]
    problems = []
    for module in MODULES:
        # Disable CGO so govulncheck inspects app/parse without needing native PDFium headers.
        out = go("run", tool, "./...", cwd=module, env={"CGO_ENABLED": "0"})
        if out.returncode != 0:
            problems.append(f"{module}:\n{(out.stdout + out.stderr).strip()}")
    return report(
        "govulncheck",
        problems,
        len(MODULES),
        "Update the Go version in toolchain/go.toml and app/go.mod or app/parse/go.mod, or the module.",
    )


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("fmt", "vet", "vuln"):
        print(__doc__, file=sys.stderr)
        return 2
    if argv[0] == "fmt":
        return fmt(argv[1:])
    return vet() if argv[0] == "vet" else vuln()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
