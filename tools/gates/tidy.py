# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Lint gate: clang-tidy (.clang-tidy) on the C++/HIP/Objective-C++ files changed against a base.

Usage: tidy.py [--all] [--base REF] [--engine-db DIR] [--installer-db DIR] [-j N] [--shard K/N] [FILE...]
Without FILE: the files changed against the merge base with REF (default origin/main, else main), including
uncommitted and untracked ones. Findings in files that were not changed (headers a changed file includes) do not count.
A changed header is linted through the sources that include it (it needs their context, e.g. the HIP macros), and
findings in those sources count: a header change can make a finding there, such as a copy of a value that is now
returned by reference.

Needs a clang-tidy and a compile database. Linux: the ROCm toolchain's (it parses HIP). macOS: the wheel of
tools/gates/requirements-tidy-macos.txt in work/venv-tidy (`just lint` sets it up), with the SDK from xcrun. The
database comes from configuring only, no build: `source toolchain/env.sh && cmake -S engine -B work/build/engine -G
Ninja` (macOS: without env.sh, with -DTONA_BACKEND_METAL=ON). A missing toolchain or database is an error, never a
silent pass.

--shard K/N: after the plan (changed files plus the sources that include changed headers) this run takes every N-th
entry of the sorted sources, and the same for the headers linted alone. The N parts together are the whole plan, no
source twice, so CI runs the parts as a matrix. A part without a source says so and is ok. -j defaults to 2, and on CI
(CI=true) to the cap: one job per core and per GiB of available memory (tidy_shard.py).

The compile database is read once and written again under <build dir>/tidy-db with one entry per distinct command of
a file (the engine lists a server source once per test program, and clang-tidy checks a file once per entry); only
clang-tidy's -p reads it (tidy_db.py).

--system (CI without ROCm): the clang-tidy and run-clang-tidy of the PATH, and only the translation units of the given
compile database, which then holds the host-only sources (the engine configured without the toolchain, the installer).
Sources and headers that only the GPU build compiles are not linted there; `just lint` lints them with the toolchain.
The system clang-tidy has another major version than the toolchain's, so a finding that only one of them reports is
looked at in `just lint`, which decides.
"""

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple, NoReturn

from common import EXCLUDED_PREFIXES, repo_root
from tidy_db import reduced_database
from tidy_graph import TIDY_SUFFIXES, hip_headers, including_sources, is_header, reverse_includes, shared_gpu_header
from tidy_shard import parse_shard, part_label, resolve_jobs, take_part

# Glob, not a fixed Python version: the venv takes the python3 of whoever ran scripts/setup.sh (3.12 on Ubuntu 24.04)
LLVM_BIN_GLOB = "work/rocm-10.1/lib/python*/site-packages/_rocm_sdk_core/lib/llvm/bin"
# macOS: the wheel's own binaries (its bin/ entries are Python wrappers); the Python version is the venv's
MACOS_LLVM_GLOB = "work/venv-tidy/lib/python*/site-packages/clang_tidy/data/bin"
SYSTEM = platform.system()
# Source tree -> directory with its compile_commands.json (configure only: cmake -S <tree> -B <dir> -G Ninja).
DATABASES = {"engine/": "work/build/engine", "installer/": "work/build/installer"}
FINDING = re.compile(r"^(/\S+?):\d+:\d+: (?:warning|error): ", re.MULTILINE)


def die(message: str) -> NoReturn:
    # Exit 2 = the gate could not run; 1 = it ran and found something.
    print(message, file=sys.stderr)
    sys.exit(2)


def git(*args: str) -> list[str]:
    out = subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=True,
        cwd=repo_root(),
    )
    if "-z" in args:
        return [p for p in out.stdout.split("\0") if p]
    return out.stdout.splitlines()


def pick_base(requested: str | None) -> str:
    candidates = [requested] if requested else ["origin/main", "main"]
    for ref in candidates:
        probe = subprocess.run(
            ["git", "rev-parse", "--verify", "-q", ref], capture_output=True, cwd=repo_root(), check=False
        )
        if probe.returncode == 0:
            return ref
    die(f"tidy: base {' / '.join(candidates)} not found; pass --base REF")


def changed_files(base: str) -> list[str]:
    merge_base = git("merge-base", base, "HEAD")[0]
    names = git("diff", "-z", "--name-only", "--diff-filter=ACMR", merge_base)
    names += git("ls-files", "-z", "--others", "--exclude-standard")
    return sorted(set(names))


# Sources that only build on one platform: their compile database exists only there (the Metal backend needs
# Apple's toolchain; tona-bench and tona-width-nll link it), so this platform can neither configure nor lint them.
# The HIP backend (with its tools and tests) and the Linux-only sources (io_uring, AVX-512 experts, the llama.cpp
# comparison) in turn build only on Linux.
PLATFORM_ONLY = {
    "Linux": (
        "engine/backends/hip/",
        "engine/base/io/uring.cpp",
        "engine/cpu/experts/experts.cpp",
        "engine/cpu/experts/experts_act.h",
        "engine/cpu/experts/experts_avx2.cpp",
        "engine/cpu/experts/experts_decode.h",
        "engine/cpu/experts/experts_decode_avx2.h",
        "engine/cpu/experts/experts_dispatch.cpp",
        "engine/cpu/experts/experts_internal.h",
        "engine/client/window/window_linux.cpp",
        "engine/client/window/window_linux_internal.h",
        "engine/gguf/tests/test_dequant_ggml.cpp",
        # Only Linux builds these: OpenMP is off on Apple and MSVC, AVX-512 is x86, the AAC test helper is built
        # for Windows from another file list (media/audio/module.cmake)
        "engine/base/tests/test_omp_guard.cpp",
        "engine/cpu/ops/gemm_dot_avx512.cpp",
        "engine/media/audio/tests/aac_test_helper.cpp",
        "engine/media/audio/tests/test_aac_isolation.cpp",
    ),
    "Darwin": (
        "engine/backends/metal/",
        "engine/client/window/window_macos.mm",
        "engine/cpu/experts/experts_unsupported.cpp",
        "engine/base/io/uring_pread.cpp",
        "engine/cpu/ops/gemm_neon.cpp",
        "engine/apps/tona_bench.cpp",
        "engine/apps/tona_width_nll.cpp",
        "installer/core/hw/hw_macos_gpu.mm",
    ),
    "Windows": (
        "engine/base/mem_win32.h",
        "engine/base/io/uring_win32.cpp",
        "engine/client/window/window_win.cpp",
        "engine/media/audio/tests/aac_win_child.cpp",
        "engine/media/audio/tests/test_aac_win_isolation.cpp",
        "engine/update/fsutil_win32.cpp",
        "engine/update/proc_win32.cpp",
        "installer/core/hw/hw_win32.cpp",
    ),
}


def other_platform(system: str) -> tuple[str, ...]:
    """Prefixes of the sources this platform does not build: what is built only elsewhere."""
    return tuple(prefix for name, prefixes in PLATFORM_ONLY.items() if name != system for prefix in prefixes)


OTHER_PLATFORM = other_platform(SYSTEM)

# Backends that build only with their option on (and their toolkit installed): a database configured without one
# does not compile its sources, so they are linted by the `just lint` of a machine that has it on.
OPTIONAL_BACKENDS = {
    "engine/backends/cuda/": "TONA_BACKEND_CUDA",
    "engine/apps/tona_prefill_ab.cpp": "TONA_BACKEND_CUDA",
}

# Test sources whose target engine/CMakeLists.txt configures only when an external file exists (the pinned llama.cpp
# build, a model): a database configured without it does not list them, so they are linted where it does.
OPTIONAL_TESTS = {
    "engine/gguf/tests/test_inkling_tokens.cpp": "the Inkling-2-Mini model file (TONA_INKLING_MODEL)",
    "engine/backends/hip/tests/test_gpu_inkling_forward.cpp": "HIP and the Inkling model (TONA_INKLING_MODEL)",
}


def options_off(db: str) -> dict[str, str]:
    """Prefix -> option of the optional backends this database was configured without."""
    cache = repo_root() / db / "CMakeCache.txt"
    text = cache.read_text(errors="replace") if cache.is_file() else ""
    return {
        prefix: option
        for prefix, option in OPTIONAL_BACKENDS.items()
        if not re.search(rf"^{option}:BOOL=(?:ON|TRUE|YES|1)$", text, re.MULTILINE | re.IGNORECASE)
    }


def without_unconfigured(db: str, files: list[str]) -> list[str]:
    off = options_off(db)
    skipped = [f for f in files if f.startswith(tuple(off))]
    if skipped:
        flags = " ".join(sorted({f"-D{off[p]}=ON" for p in off if any(f.startswith(p) for f in skipped)}))
        print(
            f"tidy: {len(skipped)} file(s) of a backend {db} is configured without not linted here "
            f"(configure with {flags} where its toolkit is installed): {', '.join(skipped)}",
            file=sys.stderr,
        )
    return without_unlisted_optional(db, [f for f in files if f not in skipped])


def without_unlisted_optional(db: str, files: list[str]) -> list[str]:
    """Drops the optional test sources the database does not list (their external build is absent)."""
    optional = [f for f in files if f in OPTIONAL_TESTS]
    if not optional or not (repo_root() / db / "compile_commands.json").is_file():
        return files
    known = database_files(db)
    absent = [f for f in optional if str(repo_root() / f) not in known]
    for f in absent:
        print(f"tidy: {f} is not linted here: {db} is configured without {OPTIONAL_TESTS[f]}", file=sys.stderr)
    return [f for f in files if f not in absent]


class Toolchain(NamedTuple):
    clang_tidy: Path
    run_tidy: list[str]  # command that starts run-clang-tidy
    extra: list[str]  # arguments for both (the macOS SDK)


def system_toolchain() -> Toolchain:
    tidy, runner = shutil.which("clang-tidy"), shutil.which("run-clang-tidy")
    if not tidy or not runner:
        die("tidy: --system needs clang-tidy and run-clang-tidy on the PATH (Fedora: clang-tools-extra)")
    return Toolchain(Path(tidy), [runner], [])


def toolchain(system: str, root: Path) -> Toolchain:
    """clang-tidy of this platform; exits 2 when it is missing (lint is never skipped silently)."""
    if system != "Darwin":
        found_llvm = sorted(root.glob(LLVM_BIN_GLOB))
        llvm = found_llvm[-1] if found_llvm else root / "work/rocm-10.1"
        if not (llvm / "run-clang-tidy").is_file():
            die(
                "tidy: ROCm toolchain missing (work/rocm-10.1). Run scripts/setup.sh (--no-gpu without an AMD GPU); "
                "lint is not skipped silently."
            )
        return Toolchain(llvm / "clang-tidy", [str(llvm / "run-clang-tidy")], [])
    found = sorted(root.glob(MACOS_LLVM_GLOB))
    if not found or not (found[-1] / "clang-tidy").is_file():
        die(
            "tidy: clang-tidy missing (work/venv-tidy). Run just lint, which sets it up from "
            "tools/gates/requirements-tidy-macos.txt; lint is not skipped silently."
        )
    llvm = found[-1]
    # The compile database of Apple clang names no SDK; the wheel's clang-tidy needs it for the system headers
    sdk = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True, check=True).stdout.strip()
    return Toolchain(
        llvm / "clang-tidy", [sys.executable, str(llvm / "run-clang-tidy.py")], [f"-extra-arg=-isysroot{sdk}"]
    )


def lintable(names: list[str]) -> list[str]:
    root = repo_root()
    files = [
        n
        for n in names
        if n.endswith(TIDY_SUFFIXES)
        and n.startswith(tuple(DATABASES))
        and not n.startswith(EXCLUDED_PREFIXES)
        and (root / n).is_file()
    ]
    other = [n for n in files if n.startswith(OTHER_PLATFORM)]
    if other:
        print(f"tidy: {len(other)} file(s) of another platform not linted here: {', '.join(other)}", file=sys.stderr)
    return [n for n in files if n not in other]


def database_for(name: str, overrides: dict[str, str | None]) -> str:
    prefix = next(p for p in DATABASES if name.startswith(p))
    return overrides.get(prefix) or DATABASES[prefix]


def database_files(db: str) -> set[str]:
    path = repo_root() / db / "compile_commands.json"
    if not path.is_file():
        die(f"tidy: {path} missing. Configure only: source toolchain/env.sh && cmake -S <tree> -B {db} -G Ninja")
    return {entry["file"] for entry in json.loads(path.read_text())}


def check_database(db: str, sources: list[str]) -> None:
    path = repo_root() / db / "compile_commands.json"
    known = database_files(db)
    if not any(k.startswith(str(repo_root()) + "/") for k in known):
        die(f"tidy: {path} belongs to another checkout; configure it here (cmake -S ... -B {db})")
    for s in sources:
        # Exact path: a database from another checkout (a worktree shares work/) would lint nothing and pass.
        if str(repo_root() / s) not in known:
            die(f"tidy: {s} is not in {path}: run cmake again (cmake -S ... -B {db}) so the database lists new files")


def tidy_header(tc: Toolchain, db: str, header: str, header_filter: str) -> tuple[int, str]:
    cmd = [str(tc.clang_tidy), "-p", db, "-quiet", *tc.extra, f"-header-filter={header_filter}", header]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=repo_root(), check=False)
    return out.returncode, out.stdout + out.stderr


def tidy_sources(tc: Toolchain, db: str, sources: list[str], header_filter: str, jobs: int) -> tuple[int, str]:
    root = repo_root()
    regex = [f"^{re.escape(str(root / s))}$" for s in sources]
    cmd = [*tc.run_tidy, "-clang-tidy-binary", str(tc.clang_tidy), "-p", db, "-quiet", *tc.extra]
    cmd += [f"-j{jobs}", f"-header-filter={header_filter}", *regex]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=root, check=False)
    return out.returncode, out.stdout + out.stderr


def check_tidy_result(returncode: int, output: str) -> str:
    """Fail closed when clang-tidy is killed by a signal or exits non-zero without emitting diagnostics."""
    if returncode < 0:
        if output.strip():
            print(output, file=sys.stderr)
        die(f"tidy: clang-tidy terminated by signal {-returncode}; not reporting green")
    if returncode != 0 and FINDING.search(output) is None:
        if output.strip():
            print(output, file=sys.stderr)
        die(f"tidy: clang-tidy exited with status {returncode} without diagnostics (see above); not reporting green")
    return output


def config_dir(root: Path, name: str) -> Path:
    """Directory of the .clang-tidy that governs the file: the nearest one above it."""
    d = (root / name).parent
    while d != root and not (d / ".clang-tidy").is_file():
        d = d.parent
    return d


def file_filter(files: list[str]) -> str:
    root = repo_root()
    return "^(" + "|".join(re.escape(str(root / f)) for f in files) + ")$"


def tree_of(name: str) -> str:
    return next(p for p in DATABASES if name.startswith(p))


def plan_sources(files: list[str], known: set[str]) -> tuple[list[str], list[str]]:
    """Sources to run clang-tidy on, and headers no source in the database includes (linted on their own).

    A header is linted through the sources that include it: on its own it lacks the context (HIP macros and
    types) its includer provides, and clang-tidy would report parse errors instead of findings. Only includers
    under the same .clang-tidy count, because clang-tidy applies the configuration of the source it runs on.
    """
    root = repo_root()
    sources = {f for f in files if not is_header(f)}
    orphans = []
    headers = [f for f in files if is_header(f)]
    users_by_tree = {tree: reverse_includes(tree) for tree in {tree_of(h) for h in headers}}
    for h in headers:
        tree = tree_of(h)
        governed_by = config_dir(root, h)
        all_includers = {s for s in including_sources(h, tree, users_by_tree[tree]) if str(root / s) in known}
        includers = {s for s in all_includers if config_dir(root, s) == governed_by}
        if not includers and shared_gpu_header(h):
            includers = all_includers
        sources |= includers
        if not includers:
            orphans.append(h)
    return sorted(sources), orphans


def host_only(db: str, files: list[str]) -> list[str]:
    """--system: the files the database compiles (headers go through their includers); the rest is the GPU build's."""
    known = database_files(db)
    root = repo_root()
    kept = [f for f in files if is_header(f) or str(root / f) in known]
    # Only the GPU backends' sources may be missing (their toolchain builds them); any other source the database lacks
    # means it is older than the file, and linting nothing must not pass
    check_database(
        db, [f for f in files if not is_header(f) and f not in kept and not f.startswith("engine/backends/")]
    )
    skipped = len(files) - len(kept)
    if skipped:
        print(
            f"tidy: {skipped} source(s) not in {db} (built only with the GPU toolchain) not linted here",
            file=sys.stderr,
        )
    return kept


# Built only when a llama.cpp build sits next to the engine (engine/gguf/module.cmake); a configure without it has no
# compile command for them
LLAMACPP_ONLY = ("engine/gguf/tests/test_dequant_ggml.cpp",)


def without_llamacpp_only(db: str, files: list[str]) -> list[str]:
    known = database_files(db)
    gone = [f for f in files if f in LLAMACPP_ONLY and str(repo_root() / f) not in known]
    if gone:
        print(f"tidy: {', '.join(gone)} needs a llama.cpp build, not configured here, not linted", file=sys.stderr)
    return [f for f in files if f not in gone]


def check_hip_orphans(db: str, orphans: list[str]) -> None:
    """A HIP header no database source includes has no HIP flags on its own: ask for cmake."""
    if lost := hip_headers(orphans):
        die(
            f"tidy: no source in {db} includes {', '.join(lost)}; a HIP header is linted through its includers. "
            f"Run cmake again with the ROCm toolchain (source toolchain/env.sh && cmake -S engine -B {db} -G Ninja)"
        )


def group_files(db: str, files: list[str], system: bool) -> list[str]:  # the files this run lints
    if system:
        files = host_only(db, files)
    files = without_llamacpp_only(db, files)
    check_database(db, [f for f in files if not is_header(f)])
    return files


def run_group(
    tc: Toolchain, db: str, files: list[str], jobs: int, system: bool = False, shard: tuple[int, int] | None = None
) -> tuple[str, list[str]]:
    """clang-tidy output of the group, and the sources it ran on (the includers of changed headers among them)."""
    files = group_files(db, files, system)
    sources, orphans = plan_sources(files, database_files(db))
    if system:
        orphans = []  # a header no host source includes belongs to the GPU build
    else:
        check_hip_orphans(db, orphans)
    sources, orphans = take_part(sources, orphans, shard)
    root = repo_root()
    if sources or orphans:
        db = str(reduced_database(root / db))  # only clang-tidy's -p reads it; the checks above keep db
    by_config: dict[Path, list[str]] = {}
    for src in sources:
        by_config.setdefault(config_dir(root, src), []).append(src)
    parts = []
    for cfg, group in by_config.items():
        # Header findings only for headers under the same configuration as the sources of this run
        own = [f for f in files if config_dir(root, f) == cfg or (cfg != root and shared_gpu_header(f))]
        parts.append(check_tidy_result(*tidy_sources(tc, db, group, file_filter(own), jobs)))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(lambda h: tidy_header(tc, db, h, file_filter([h])), orphans))
    parts.extend(check_tidy_result(rc, out) for rc, out in results)
    return "\n".join(parts), sources


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", help="ref to compare against (default origin/main, else main)")
    ap.add_argument(
        "--engine-db", help=f"directory with the engine's compile_commands.json (default {DATABASES['engine/']})"
    )
    ap.add_argument("--installer-db", help=f"same for installer/ (default {DATABASES['installer/']})")
    ap.add_argument(
        "-j",
        type=int,
        help="parallel clang-tidy jobs, at most one per core and per GiB of available memory (default 2; CI: that cap)",
    )
    ap.add_argument(
        "--shard", type=parse_shard, metavar="K/N", help="only the K-th of N parts of the planned sources (every N-th)"
    )
    ap.add_argument(
        "--system", action="store_true", help="clang-tidy from the PATH, host-only sources (CI without ROCm)"
    )
    ap.add_argument("--all", action="store_true", help="every tracked C++/HIP file instead of the changed ones")
    ap.add_argument("files", nargs="*")
    return ap.parse_args()


def own_findings(output: str, changed: set[str]) -> set[str]:
    # Findings in headers that were not changed are somebody else's backlog.
    if "Error while processing" in output:
        print(output, file=sys.stderr)
        die("tidy: clang-tidy could not process a file (see above); not reporting green")
    matches = ((FINDING.match(line), line) for line in output.splitlines())
    return {line for m, line in matches if m and m.group(1) in changed}


def group_by_database(files: list[str], overrides: dict[str, str | None]) -> dict[str, list[str]]:
    """Database -> its files, without the sources of backends that database was configured without."""
    groups: dict[str, list[str]] = {}
    for f in files:
        groups.setdefault(database_for(f, overrides), []).append(f)
    return {db: kept for db, group in groups.items() if (kept := without_unconfigured(db, group))}


def main() -> int:
    args = parse_args()
    root = repo_root()
    tc = system_toolchain() if args.system else toolchain(SYSTEM, root)
    names = args.files or (git("ls-files", "-z") if args.all else changed_files(pick_base(args.base)))
    files = lintable([Path(n).resolve().relative_to(root).as_posix() if Path(n).is_absolute() else n for n in names])
    groups = group_by_database(files, {"engine/": args.engine_db, "installer/": args.installer_db})
    files = [f for group in groups.values() for f in group]
    if not files:
        print("tidy: ok (no changed C++/HIP files in engine/ or installer/)")
        return 0
    for db, group in groups.items():  # every database before the first group runs
        group_files(db, group, args.system)
    jobs = resolve_jobs(args.j)
    changed = {str(root / f) for f in files}
    findings: set[str] = set()
    for db, group in groups.items():
        output, sources = run_group(tc, db, group, jobs, args.system, args.shard)
        findings |= own_findings(output, changed | {str(root / src) for src in sources})
    for line in sorted(findings):
        print(line, file=sys.stderr)
    if findings:
        print(f"tidy: {len(findings)} finding(s) in {len(files)} changed file(s).", file=sys.stderr)
        return 1
    print(f"tidy: ok ({len(files)} checked{part_label(args.shard)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
