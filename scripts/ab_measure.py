# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The server starts of scripts/ab.py: one per arm, round and job, each with its requests."""

import argparse
from dataclasses import replace
from pathlib import Path

import ab_load
import ab_server
import ab_workloads


def add_warmup_args(ap: argparse.ArgumentParser) -> None:
    """The options for what runs unmeasured before the measured requests."""
    ap.add_argument(
        "--start-warmup",
        choices=("on", "off"),
        default="on",
        help="one discarded request of about 2K tokens after every server start, so that no measured request is the "
        "first of its start (the first request of arm B dipped in an A/A run, #1295)",
    )
    ap.add_argument(
        "--round-warmup",
        choices=("auto", "on", "off"),
        default="auto",
        help="a discarded start of each arm before its measured one, every round (auto: on under macOS, where the "
        "other arm's model in the page cache gave an order effect of ~5 %%, 2026-11-12-mac-iq3xxs-repack.md)",
    )
    ap.add_argument(
        "--load-log",
        choices=("auto", "on", "off"),
        default="auto",
        help="load beside each start (ours, system, other; scripts/ab_load.py); auto: on under macOS, Linux: on only",
    )


class Measurer:
    """One server start per arm, round and job (--ctx and environment of a workload); its requests run in it."""

    def __init__(self, cfg, arms: dict, jobs: list, corpora: ab_server.Corpora, log_dir: Path):
        self.cfg, self.arms, self.jobs, self.corpora, self.log_dir = cfg, arms, jobs, corpora, log_dir
        self.start_warmup = True  # one discarded request after every start (warm_request)
        self.several = ab_workloads.suffixes(jobs)
        self.prompts: dict = {}
        self.loads, self.load_log = [], False  # ab_load summary per server start, discarded ones included
        self.proc = None
        self.count = 0
        self.backup = False  # a system backup ran during a start since the last call of backup_seen()

    def __call__(self, key: str) -> tuple:
        metrics, shas, counters = {}, {}, {}
        for job in self.jobs:
            got_m, got_s, got_c = self.serve(key, job)
            metrics.update(got_m)
            shas.update(got_s)
            counters.update(got_c)
        return metrics, shas, counters

    def serve(self, key: str, job) -> tuple:
        self.count += 1
        cfg = replace(self.cfg, ctx=job.ctx, base_env={**self.cfg.base_env, **job.env})
        url = f"http://127.0.0.1:{cfg.port}"
        ctx_suffix = {r.name: f"/ctx{job.ctx}" for r in job.requests if self.several[r.name]}
        log_path = self.log_dir / f"server-{self.count:02d}-{key}.log"
        load = None
        ab_load.wait_backup()
        try:
            ab_server.check_port(cfg.port, wait=60)  # a previous server may still hold the port
            self.proc = ab_server.start_server(cfg, self.arms[key], log_path)
            load = ab_load.LoadLog().start() if self.load_log else None
            ab_server.wait_ready(self.proc, cfg.port, cfg.ready_timeout)
            if load:
                load.ready()
            if self.start_warmup:
                ab_server.warm_request(url, self.corpora.of("sum"))
            counters: dict = {}
            metrics, shas = ab_server.run_context(url, self.corpora, job.requests, self.prompts, ctx_suffix, counters)
            if job.bench_set:
                suffix = f"/ctx{job.ctx}" if self.several["set"] else ""
                metrics.update({f"{m}{suffix}": v for m, v in ab_server.run_bench_set(url, self.cfg.root).items()})
            return metrics, shas, counters
        finally:
            if load:
                self.loads.append({"start": self.count, "arm": key, **load.stop()})
            self.backup |= bool(load and self.loads[-1].get("backup_share")) or ab_load.backup_running()
            self.close()

    def backup_seen(self) -> str | None:
        seen, self.backup = self.backup, False
        return "a system backup ran" if seen else None

    def close(self) -> None:
        ab_server.stop_server(self.proc)
        self.proc = None
