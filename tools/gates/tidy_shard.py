# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Parts and parallel jobs of tidy.py: `--shard K/N` and the job cap from cores and memory."""

import argparse
import os
import sys

# One clang-tidy process peaked at 714 MiB (engine/context/idle_recal.cpp, measured on the toolchain's clang-tidy);
# a job is counted with 1 GiB, the next power of two, so that the heaviest file does not push the machine into swap.
JOB_BYTES = 1 << 30
DEVELOPER_JOBS = 2  # the default of a developer's machine, which keeps working while the gate runs


def parse_shard(text: str) -> tuple[int, int]:
    """`K/N` with 1 <= K <= N, as (K, N)."""
    try:
        k, n = (int(part) for part in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--shard wants K/N such as 1/4, not {text!r}") from None
    if not 1 <= k <= n:
        raise argparse.ArgumentTypeError(f"--shard K/N needs 1 <= K <= N, not {text!r}")
    return k, n


def take_shard(entries: list[str], shard: tuple[int, int] | None) -> list[str]:
    """Every N-th entry of the sorted list, starting at the K-th: the parts are disjoint and together the whole list."""
    if shard is None:
        return entries
    k, n = shard
    return sorted(entries)[k - 1 :: n]


def take_part(sources: list[str], orphans: list[str], shard: tuple[int, int] | None) -> tuple[list[str], list[str]]:
    """This part's sources and headers linted alone; a part without any says so (the whole plan has some)."""
    planned = len(sources) + len(orphans)
    mine = take_shard(sources, shard), take_shard(orphans, shard)
    if shard and planned and not any(mine):
        say(f"tidy: part {shard[0]}/{shard[1]} has no source (the plan has {planned}), ok")
    return mine


def available_bytes() -> int:
    """Memory that a new process can take: MemAvailable on Linux, else the physical memory."""
    try:
        with open("/proc/meminfo", encoding="ascii") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return JOB_BYTES  # unknown: one job


def job_limit(cores: int | None = None, memory: int | None = None) -> int:
    """Usable cores, limited by the memory that is available divided by what one clang-tidy needs."""
    cores = os.cpu_count() or 1 if cores is None else cores
    memory = available_bytes() if memory is None else memory
    return max(1, min(cores, memory // JOB_BYTES))


def default_jobs(limit: int) -> int:
    """CI uses the whole limit (its runner has no other work); a developer's machine keeps two."""
    return limit if os.environ.get("CI") == "true" else min(DEVELOPER_JOBS, limit)


def resolve_jobs(requested: int | None) -> int:
    """The jobs of a run: the request, else the default, never above the cap."""
    limit = job_limit()
    return max(1, min(requested or default_jobs(limit), limit))


def part_label(shard: tuple[int, int] | None) -> str:
    return f", part {shard[0]}/{shard[1]}" if shard else ""


def say(message: str) -> None:
    print(message, file=sys.stderr)
