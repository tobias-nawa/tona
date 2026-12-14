# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""What a change of HIP-only CMake files (engine/backends/hip/) does to the golden binaries. A new HIP unit test target
must not trigger the golden checks, a changed compiler flag of the server must trigger the server golden only. So base
and head are configured (not built) in scratch directories with the Linux HIP toolchain and the commands that build
`tona-hip-gen` and `tona-server` are compared, with the source and build directories replaced by placeholders. Non-HIP
and shared CMake files (CUDA, Metal, hardening, engine/CMakeLists.txt, shared module.cmake) are never decided here. The
golden scripts use no other file of the build than these two binaries (scripts/golden.sh, scripts/golden-server.sh);
everything else they read is under work/ or in toolchain/, which triggers everything on its own."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from select_graph import GraphError

GOLDEN_TARGETS = ("tona-hip-gen", "tona-server")
SCRATCH = Path(
    os.environ.get("TONA_SELECT_SCRATCH", str(Path(__file__).resolve().parent.parent / "work/tmp/select-checks"))
)  # not /tmp: that can be RAM
# What engine/CMakeLists.txt and included module/installer CMake files read outside engine/ (plus work/ via symlink)
SOURCE_DIRS = (
    "engine",
    "installer",
    "bench/corpus",
    "toolchain",
    "data/modeldb/offer.json",
    "docs/brand/tona-mark.svg",
    "tools/gen_installer_data.py",
    "tools/gen_offer_data.py",
    "tools/gen_app_icons.py",
)
# Reuse cached FetchContent checkouts from the main engine build so scratch configures stay offline and fast
CACHED_FETCHCONTENT = (
    ("FTXUI", "work/build/engine/_deps/ftxui-src"),
    ("OPUS", "work/build/engine/_deps/opus-src"),
)


def run(cmd: list[str], cwd: Path) -> str:
    done = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if done.returncode:
        raise GraphError(f"{' '.join(cmd)[:80]} failed: {done.stderr.strip()[-300:]}")
    return done.stdout


def _unpack_archive(repo: Path, rev: str, src: Path) -> None:
    if not rev or rev.startswith("-"):
        raise GraphError(f"invalid revision for git archive: {rev!r}")
    archive = subprocess.run(
        ["git", "archive", "--format=tar", rev, "--", *SOURCE_DIRS],
        cwd=repo,
        capture_output=True,
        check=False,
    )
    if archive.returncode:
        raise GraphError(f"git archive failed: {archive.stderr.decode(errors='replace').strip()[-300:]}")
    untar = subprocess.run(
        ["tar", "-x", "-C", str(src)],
        cwd=repo,
        input=archive.stdout,
        capture_output=True,
        check=False,
    )
    if untar.returncode:
        raise GraphError(f"tar -x failed: {untar.stderr.decode(errors='replace').strip()[-300:]}")


def configure(repo: Path, rev: str, dest: Path) -> Path:
    """Unpacks the sources of `rev` and configures them like `just build` does; nothing is compiled."""
    src, build = dest / "src", dest / "build"
    src.mkdir(parents=True)
    _unpack_archive(repo, rev, src)
    (src / "work").symlink_to(repo / "work")  # the model and sources the CMake file looks for
    extra = [
        f"-DFETCHCONTENT_SOURCE_DIR_{name}={repo / rel}" for name, rel in CACHED_FETCHCONTENT if (repo / rel).is_dir()
    ]
    run(
        [
            "bash",
            "-c",
            'source toolchain/env.sh && cmake -S "$1" -B "$2" -G Ninja "${@:3}"',
            "_",
            str(src / "engine"),
            str(build),
            *extra,
        ],
        repo,
    )
    return build


def build_commands(repo: Path, build: Path, target: str) -> list[str]:
    src = str(build.parent / "src")
    lines = run(["ninja", "-C", str(build), "-t", "commands", target], repo).splitlines()
    return sorted(line.replace(src, "@SRC@").replace(str(build), "@BUILD@") for line in lines)


def changed_binaries(repo: Path, base_rev: str, head_rev: str) -> list[str]:
    """The golden binaries whose build commands differ between the two revisions. Raises GraphError if either
    revision does not configure: the caller then checks everything."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=SCRATCH))
    try:
        builds = [configure(repo, rev, work / name) for name, rev in (("base", base_rev), ("head", head_rev))]
        return [t for t in GOLDEN_TARGETS if build_commands(repo, builds[0], t) != build_commands(repo, builds[1], t)]
    finally:
        shutil.rmtree(work, ignore_errors=True)
