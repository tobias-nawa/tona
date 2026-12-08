# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""CLI entrypoint for the live Playwright UX user-journey harness (Flows 1-9).

Runs all 9 contamination-free real-life user journeys against a live tona-app URL, recording
console errors, uncaught pageerrors, failed HTTP responses (>= 400), horizontal overflow,
per-step latency, screenshots, and a machine-readable JSON + Markdown report.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_AGENT_DIR = str(Path(__file__).resolve().parent)
if _AGENT_DIR not in sys.path:
    sys.path.insert(0, _AGENT_DIR)

import app_ux_fixtures as fixtures_mod  # noqa: E402
from app_ux_flows_chat import run_flow_1, run_flow_2, run_flow_3, run_flow_4  # noqa: E402
from app_ux_flows_workspace import run_flow_5, run_flow_6, run_flow_7, run_flow_8, run_flow_9  # noqa: E402
from app_ux_runner import (  # noqa: E402
    DESKTOP_VP,
    UI_WAIT_MS,
    Explorer,
    RunConfig,
    StepRecord,
    build_report_payload,
    write_reports,
)


@dataclass(frozen=True)
class FlowSpec:
    """Metadata and callable entry point for one live UX journey."""

    flow_id: int
    slug: str
    title: str
    runner: Callable[[Explorer], None]


FLOW_REGISTRY: dict[int, FlowSpec] = {
    1: FlowSpec(1, "customer-notes-crm", "Customer Notes CRM + Synthetic CV", run_flow_1),
    2: FlowSpec(2, "helios-pdf-qa", "Multi-Turn Helios-9 PDF Drop + Formatted Note + Source Chip", run_flow_2),
    3: FlowSpec(3, "local-scope-isolation", "Confidential Contract Local Scope Isolation (#609)", run_flow_3),
    4: FlowSpec(
        4, "web-approval-canvas", "Web Search + Approval + Canvas Chart + Hover Tooltip + Note PNG", run_flow_4
    ),
    5: FlowSpec(5, "ocr-csv-zip", "Document OCR + Budget CSV + Safe ZIP Filing", run_flow_5),
    6: FlowSpec(6, "batch-jobs-preview", "Scheduled Reminder + Folder Batch Job 3-Sample Preview", run_flow_6),
    7: FlowSpec(7, "audio-stt-search", "Audio STT Transcription + Save Note + Ctrl+K Global Search", run_flow_7),
    8: FlowSpec(8, "everyday-robustness", "Mobile / Dark Theme / Model Switch / Reload / About Robustness", run_flow_8),
    9: FlowSpec(9, "screenshot-vision-qa", "Multimodal App Screenshot Drop + 2-Turn Vision Q&A", run_flow_9),
}


def parse_flows(spec: str) -> list[int]:
    """Parse a flow selection string ('all', '1', or '1,4,9') into ordered flow IDs."""
    clean = spec.strip().lower()
    if clean == "all":
        return list(FLOW_REGISTRY.keys())
    selected: list[int] = []
    for part in clean.split(","):
        num = int(part.strip())
        if num not in FLOW_REGISTRY:
            raise ValueError(f"Invalid flow {num!r}; choose 1..9 or 'all'.")
        if num not in selected:
            selected.append(num)
    return selected


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for app_ux_live.py."""
    parser = argparse.ArgumentParser(description="Live Playwright UX user-journey runner for tona-app (Flows 1-9).")
    parser.add_argument("--url", "--app-url", dest="url", help="Signed-in or token-bearing URL printed by tona-app.")
    parser.add_argument("--flow", default="all", help="Flow selection: 1..9, comma-separated (e.g. 1,2), or 'all'.")
    parser.add_argument(
        "--out-dir",
        "--out",
        dest="out_dir",
        type=Path,
        default=Path("work/tmp/ux-live-report"),
        help="Output directory for screenshots, fixtures, and reports.",
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=None,
        help="Existing fixtures directory (default: generate synthetic fixtures under <out-dir>/fixtures).",
    )
    parser.add_argument(
        "--json-report", type=Path, default=None, help="Explicit path for the machine-readable JSON report."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Generate fixtures and emit a dry-run report without launching Chromium."
    )
    parser.add_argument("--list", action="store_true", help="List all 9 registered UX flows and exit.")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-turn live LLM timeout in seconds.")
    parser.add_argument("--headed", action="store_true", help="Show the Chromium window instead of headless mode.")
    parser.add_argument(
        "--f2-chat-drop", action="store_true", help="Attach helios-9-handbuch.pdf directly in Chat in Flow 2."
    )
    parser.add_argument(
        "--no-tts", action="store_true", help="Always use deterministic tone WAV fallback instead of espeak-ng."
    )
    return parser


def _print_flow_list() -> None:
    for flow_id, spec in FLOW_REGISTRY.items():
        print(f"  {flow_id}: {spec.slug} - {spec.title}")


def _run_dry(args: argparse.Namespace, selected: list[int], fixtures_dir: Path) -> int:
    t0 = time.monotonic()
    generated = fixtures_mod.generate_fixtures(fixtures_dir, use_tts=not args.no_tts)
    steps = [
        StepRecord(
            flow=fid,
            step=FLOW_REGISTRY[fid].slug,
            status="info",
            duration_s=0.0,
            detail=f"dry-run ready: {FLOW_REGISTRY[fid].title}",
        )
        for fid in selected
    ]
    total_s = time.monotonic() - t0
    payload = build_report_payload(steps, [], selected, total_s, dry_run=True)
    payload["fixtures_dir"] = str(fixtures_dir)
    payload["fixture_count"] = len(generated)
    json_path, md_path = write_reports(args.out_dir, payload, args.json_report)
    print(f"Dry run complete: {len(selected)} flows ready, {len(generated)} fixtures in {fixtures_dir}")
    print(f"Reports: {json_path} and {md_path}")
    return 0


def _run_live(args: argparse.Namespace, selected: list[int], fixtures_dir: Path) -> int:
    from playwright.sync_api import sync_playwright

    if args.fixtures_dir is None:
        fixtures_mod.generate_fixtures(fixtures_dir, use_tts=not args.no_tts)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_t0 = time.monotonic()
    cfg = RunConfig(args.out_dir, fixtures_dir, llm_timeout_s=args.timeout, f2_chat_drop=args.f2_chat_drop)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not args.headed)
        context = browser.new_context(viewport=DESKTOP_VP)
        page = context.new_page()
        ex = Explorer(page, cfg)

        mark = ex.mark()
        page.goto(args.url, wait_until="domcontentloaded")
        page.wait_for_selector("#app:not([hidden])", timeout=UI_WAIT_MS)
        time.sleep(0.5)
        ex.record("sign-in", "pass", f"Connected to {page.url}", mark, "00-signin-ready")

        for flow_id in selected:
            try:
                FLOW_REGISTRY[flow_id].runner(ex)
            except Exception as exc:
                ex.cur_flow = flow_id
                tb_last = traceback.format_exc().strip().splitlines()[-1]
                ex.record(
                    "unhandled-exception",
                    "fail",
                    f"{type(exc).__name__}: {exc} ({tb_last})",
                    ex.mark(),
                    f"f{flow_id}-crash",
                )
                print(traceback.format_exc(), flush=True)

        total_s = time.monotonic() - run_t0
        payload = build_report_payload(ex.steps, ex.errors, selected, total_s, dry_run=False)
        json_path, md_path = write_reports(args.out_dir, payload, args.json_report)
        browser.close()

    fails = payload["summary"]["fail"]
    print(f"\nDone in {total_s:.1f}s. JSON: {json_path} | MD: {md_path} (fails={fails}, errors={len(ex.errors)})")
    return 1 if fails > 0 else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list:
        _print_flow_list()
        return 0

    selected = parse_flows(args.flow)
    fixtures_dir = args.fixtures_dir or (args.out_dir / "fixtures")
    if args.dry_run:
        return _run_dry(args, selected, fixtures_dir)

    if not args.url:
        print("Error: --url is required unless --list or --dry-run is set.", file=sys.stderr)
        return 2
    return _run_live(args, selected, fixtures_dir)


if __name__ == "__main__":
    raise SystemExit(main())
