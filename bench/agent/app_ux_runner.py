# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright session wrapper, resilient DOM selectors, and report writer for live UX journeys."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

UI_WAIT_MS = 15_000
DESKTOP_VP = {"width": 1440, "height": 900}
PHONE_VP = {"width": 400, "height": 800}

# Canvas selectors covering both pre-#636 (#cv-blocks / .blk) and post-#636 (#cv-widgets / .widget) naming.
CANVAS_CONTAINERS = "#cv-widgets, #cv-blocks"
CANVAS_ITEMS = "#cv-widgets .widget, #cv-widgets .blk, #cv-blocks .widget, #cv-blocks .blk"
CANVAS_CHARTS = "#cv-widgets .chart-svg, #cv-blocks .chart-svg"
CANVAS_DATUM = (
    "#cv-widgets .chart-svg .chart-bar, #cv-widgets .chart-svg .chart-point, "
    "#cv-blocks .chart-svg .chart-bar, #cv-blocks .chart-svg .chart-point"
)
CANVAS_READOUT = "#cv-widgets .chart-readout, #cv-blocks .chart-readout"
CANVAS_INSERT_NOTE = (
    '#cv-widgets .chart-acts button:has-text("Insert into note"), '
    '#cv-blocks .chart-acts button:has-text("Insert into note")'
)
SOURCE_CHIPS = "#note-sources .note-src-chip, #note-sources button, .cite-chip, a[data-doc-id], #note-view a"

# Same sideways scroll check as app/uitest/views.py (code, pre, and table may scroll intentionally).
SIDEWAYS_JS = """
() => [...document.querySelectorAll("body *")]
  .filter((e) => /auto|scroll/.test(getComputedStyle(e).overflowX) && e.scrollWidth > e.clientWidth + 1)
  .filter((e) => !e.closest("pre, code, table"))
  .map((e) => `${e.tagName.toLowerCase()}${e.id ? "#" + e.id : ""}.${String(e.className || "").trim()} `
    + `${e.scrollWidth} in ${e.clientWidth}`)
"""

SCOPE_LOCK_SELECTORS: tuple[str, ...] = (
    '#attach-chips button:has-text("This chat only")',
    '#attach-chips button:has-text("Chat only")',
    "#attach-chips [data-scope]",
    "#attach-chips .attach-scope",
    '#compose button:has-text("This chat only")',
    '#compose label:has-text("This chat only")',
    '#compose [aria-label*="chat only" i]',
    '#compose [aria-label*="confidential" i]',
)


@dataclass(frozen=True)
class RunConfig:
    """Configuration passed to an Explorer session."""

    out_dir: Path
    fixtures_dir: Path
    llm_timeout_s: float = 180.0
    f2_chat_drop: bool = False


@dataclass(frozen=True)
class StepMark:
    """Start timestamp and error count captured before a journey step."""

    start_t: float
    err_before: int


@dataclass
class StepRecord:
    """Measured result of one user-journey step."""

    flow: int
    step: str
    status: str
    duration_s: float
    detail: str
    screenshot: str = ""
    overflow_px: int = 0
    inner_overflow: list[str] = field(default_factory=list)
    new_errors: int = 0


@dataclass
class ErrorEvent:
    """Console error, uncaught pageerror, or HTTP >= 400 response observed during a step."""

    kind: str
    flow: int
    step: str
    message: str
    url: str = ""
    status: int = 0


def contains_all(text: str, needles: Sequence[str]) -> tuple[bool, list[str]]:
    """Return (all_present, missing_needles) using case-insensitive substring matching."""
    low = text.lower()
    missing = [n for n in needles if n.lower() not in low]
    return not missing, missing


def contains_any(text: str, needles: Sequence[str]) -> bool:
    """Return True when at least one needle appears in text (case-insensitive)."""
    low = text.lower()
    return any(n.lower() in low for n in needles)


def snapshot_folder(folder: Path) -> dict[str, tuple[int, str]]:
    """Record (size, sha256) for every file under folder to verify originals stay untouched."""
    snap: dict[str, tuple[int, str]] = {}
    for item in sorted(folder.rglob("*")):
        if item.is_file():
            rel = str(item.relative_to(folder))
            digest = hashlib.sha256(item.read_bytes()).hexdigest()
            snap[rel] = (item.stat().st_size, digest)
    return snap


class Explorer:
    """Wraps a Playwright Page with telemetry, screenshots, and live-LLM chat helpers."""

    def __init__(self, page: Any, cfg: RunConfig) -> None:
        self.page = page
        self.out_dir = cfg.out_dir
        self.fixtures_dir = cfg.fixtures_dir
        self.llm_timeout_s = cfg.llm_timeout_s
        self.f2_chat_drop = cfg.f2_chat_drop
        self.steps: list[StepRecord] = []
        self.errors: list[ErrorEvent] = []
        self.cur_flow = 0
        self.cur_step = "init"
        self.shot_seq = 0
        self._wire_listeners()

    def _wire_listeners(self) -> None:
        def on_console(msg: Any) -> None:
            if msg.type == "error":
                self.errors.append(ErrorEvent("console", self.cur_flow, self.cur_step, msg.text))

        def on_pageerror(err: Any) -> None:
            self.errors.append(ErrorEvent("pageerror", self.cur_flow, self.cur_step, str(err)))

        def on_response(resp: Any) -> None:
            if resp.status >= 400:
                msg = f"{resp.request.method} {resp.status} {resp.status_text}"
                self.errors.append(ErrorEvent("http", self.cur_flow, self.cur_step, msg, resp.url, resp.status))

        self.page.on("console", on_console)
        self.page.on("pageerror", on_pageerror)
        self.page.on("response", on_response)

    def mark(self) -> StepMark:
        """Capture start time and current error count before starting a step."""
        return StepMark(time.monotonic(), len(self.errors))

    def fixture(self, *parts: str) -> Path:
        """Resolve a fixture file under fixtures_dir and raise if absent."""
        path = self.fixtures_dir.joinpath(*parts)
        if not path.exists():
            raise FileNotFoundError(f"Missing fixture: {path}")
        return path

    def check_overflow(self) -> tuple[int, list[str]]:
        """Measure document horizontal overflow and scrollable non-code inner elements."""
        try:
            wide = int(self.page.evaluate("document.documentElement.scrollWidth - window.innerWidth"))
            inner = list(self.page.evaluate(SIDEWAYS_JS))
            return max(0, wide), inner
        except Exception:
            return 0, []

    def snap(self, label: str, full_page: bool = False) -> tuple[str, int, list[str]]:
        """Save a numbered PNG screenshot and return (filename, doc_overflow_px, inner_overflow)."""
        self.shot_seq += 1
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "-", label).strip("-").lower()
        filename = f"{self.shot_seq:02d}_f{self.cur_flow}_{safe}.png"
        target = self.out_dir / filename
        wide, inner = self.check_overflow()
        try:
            self.page.screenshot(path=str(target), full_page=full_page)
        except Exception as exc:
            print(f"  [warn] screenshot {filename} failed: {exc}", flush=True)
            return "", wide, inner
        return filename, wide, inner

    def record(
        self,
        step: str,
        status: str,
        detail: str,
        mark: StepMark,
        shot_label: str | None = None,
    ) -> StepRecord:
        """Record a completed step, check horizontal overflow, and print a status line."""
        self.cur_step = step
        shot_file, wide, inner = self.snap(shot_label) if shot_label else ("", *self.check_overflow())
        new_errs = len(self.errors) - mark.err_before
        dur = round(time.monotonic() - mark.start_t, 2)
        if wide > 0 or inner:
            detail = f"{detail} [OVERFLOW: doc+{wide}px inner={inner}]"
            if status == "pass":
                status = "warn"
        rec = StepRecord(self.cur_flow, step, status, dur, detail, shot_file, wide, inner, new_errs)
        self.steps.append(rec)
        badge = {"pass": "PASS", "warn": "WARN", "fail": "FAIL", "info": "INFO"}.get(status, status.upper())
        print(f"  [{badge}] F{self.cur_flow} {step} ({dur:.2f}s, errs+{new_errs}): {detail}", flush=True)
        return rec

    def wait_until(self, cond: Callable[[], bool], timeout_s: float = 15.0, poll_s: float = 0.2) -> bool:
        """Poll cond until it returns True or timeout_s elapses."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with contextlib.suppress(Exception):
                if cond():
                    return True
            time.sleep(poll_s)
        return False

    def goto_tab(self, tab: str) -> None:
        """Switch desktop or phone sidebar tab (chats, notes, documents, sources)."""
        if self.page.locator("#back").is_visible():
            self.page.click("#back")
        tab_btn = self.page.locator(f"#tab-{tab}")
        if tab == "chats" and not tab_btn.is_visible():
            if self.page.locator("#chat-list .item").count() > 0:
                self.page.locator("#chat-list .item").first.click()
            else:
                self.page.click("#new-chat")
            self.page.wait_for_selector('#app[data-section="chats"]', timeout=UI_WAIT_MS)
        else:
            tab_btn.click()
            self.page.wait_for_selector(f'#app[data-section="{tab}"], #panel-{tab}:not([hidden])', timeout=UI_WAIT_MS)
        time.sleep(0.25)

    def new_chat(self) -> None:
        """Start a fresh chat thread and wait for the composer input."""
        self.page.click("#new-chat")
        self.page.wait_for_selector("#input", state="visible", timeout=UI_WAIT_MS)
        time.sleep(0.2)

    def notice_text(self) -> str:
        """Return visible banner text from #notice, or empty string when hidden."""
        loc = self.page.locator("#notice")
        return loc.inner_text().strip() if loc.is_visible() else ""

    def _approve_card(self, card_sel: str, btn_sel: str, shot_name: str) -> bool:
        cards = self.page.locator(card_sel)
        if cards.count() == 0 or not cards.first.is_visible():
            return False
        self.snap(shot_name)
        btn = cards.first.locator(btn_sel)
        if btn.is_visible() and btn.is_enabled():
            btn.click()
            time.sleep(0.3)
            return True
        return False

    def _extract_last_reply(self, before_asst: int) -> tuple[str, list[str]]:
        asst_nodes = self.page.locator("#messages li.msg.assistant")
        if asst_nodes.count() <= before_asst:
            return "", []
        last = asst_nodes.nth(asst_nodes.count() - 1)
        md = last.locator(".md")
        reply = md.inner_text().strip() if md.count() > 0 else last.inner_text().strip()
        ran_lines = [r.strip() for r in last.locator(".ran-line").all_inner_texts()]
        return reply, ran_lines

    def _stream_state(self, before_asst: int) -> tuple[bool, bool]:
        stop_vis = self.page.locator("#stop").is_visible()
        busy = self.page.locator('#messages li.msg.assistant[aria-busy="true"]').count()
        asst_count = self.page.locator("#messages li.msg.assistant").count()
        unresolved = self.page.locator(".web-card:not(.resolved), .sched-card:not(.resolved)").count()
        active = stop_vis or busy > 0 or asst_count > before_asst
        settled = not stop_vis and busy == 0 and unresolved == 0
        return active, settled

    def _try_approve_pending(
        self,
        approve_web: bool,
        approve_schedule: bool,
        shot_prefix: str,
        counts: list[int],
    ) -> bool:
        if approve_web and self._approve_card(
            ".web-card:not(.resolved)", ".web-actions .send", f"{shot_prefix}-web-approval-{counts[0] + 1}"
        ):
            counts[0] += 1
            return True
        if approve_schedule and self._approve_card(
            ".sched-card:not(.resolved)",
            ".sched-card-acts .send",
            f"{shot_prefix}-sched-approval-{counts[1] + 1}",
        ):
            counts[1] += 1
            return True
        return False

    def send_and_wait(
        self,
        prompt: str,
        *,
        approve_web: bool = False,
        approve_schedule: bool = False,
        shot_prefix: str = "chat",
        timeout_s: float | None = None,
    ) -> dict[str, object]:
        """Submit a chat prompt and wait for the live LLM response, approving cards if requested."""
        max_wait = timeout_s or self.llm_timeout_s
        before_asst = self.page.locator("#messages li.msg.assistant").count()
        self.page.fill("#input", prompt)
        self.page.click("#send")

        t0 = time.monotonic()
        deadline = t0 + max_wait
        counts = [0, 0]
        saw_activity = False

        while time.monotonic() < deadline:
            if self._try_approve_pending(approve_web, approve_schedule, shot_prefix, counts):
                continue
            active, settled = self._stream_state(before_asst)
            saw_activity = saw_activity or active
            if saw_activity and settled:
                time.sleep(0.35)
                if not self.page.locator("#stop").is_visible():
                    break
            if not saw_activity and time.monotonic() - t0 > 5.0 and self.notice_text():
                break
            time.sleep(0.25)

        timed_out = time.monotonic() >= deadline
        if timed_out and self.page.locator("#stop").is_visible():
            self.page.click("#stop")
            time.sleep(0.3)
        reply, ran_lines = self._extract_last_reply(before_asst)
        return {
            "reply": reply,
            "ran": ran_lines,
            "notice": self.notice_text(),
            "web_approved": counts[0],
            "sched_approved": counts[1],
            "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }

    def _is_document_settled(self, path: Path) -> bool:
        notice = self.page.locator("#doc-notice")
        if notice.is_visible() and notice.inner_text().strip():
            return True
        if self.page.locator("#doc-detail-body").is_visible():
            state = self.page.inner_text("#doc-detail-state").strip().lower()
            title = self.page.inner_text("#doc-detail-title").strip().lower()
            path_el = self.page.inner_text("#doc-detail-path").strip().lower()
            if (path.stem.lower() in title or path.name.lower() in path_el) and state != "reading":
                return True
        rows = self.page.locator("#doc-rows .doc-row")
        for i in range(rows.count()):
            txt = rows.nth(i).inner_text()
            if (path.name in txt or path.stem in txt) and "Reading" not in txt:
                return True
        return False

    def upload_document(self, path: Path, wait_s: float = 45.0) -> dict[str, str]:
        """Upload a file in the Documents tab and wait for ingestion or OCR to settle."""
        self.goto_tab("documents")
        self.page.set_input_files("#doc-file-input", str(path))
        self.wait_until(lambda: self._is_document_settled(path), timeout_s=wait_s, poll_s=0.4)
        time.sleep(0.4)
        if not self.page.locator("#doc-detail-body").is_visible():
            row = self.page.locator("#doc-rows .doc-row", has_text=path.stem)
            if row.count() > 0:
                row.first.click()
                self.page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=UI_WAIT_MS)
        visible = self.page.locator("#doc-detail-body").is_visible()
        return {
            "title": self.page.inner_text("#doc-detail-title").strip() if visible else "",
            "state": self.page.inner_text("#doc-detail-state").strip() if visible else "",
            "ocr": self.page.inner_text("#doc-ocr-status").strip()
            if self.page.locator("#doc-ocr-status").is_visible()
            else "",
            "pages_preview": self.page.inner_text("#doc-pages").strip()[:400] if visible else "",
            "notice": self.page.inner_text("#doc-notice").strip()
            if self.page.locator("#doc-notice").is_visible()
            else "",
        }

    def try_chat_attach(self, path: Path) -> tuple[bool, str]:
        """Attach a file via #attach-input in chat; returns (attached, chip_or_notice_text)."""
        self.page.set_input_files("#attach-input", str(path))
        time.sleep(0.6)
        chips = self.page.locator("#attach-chips .attach-chip")
        if chips.count() > 0 and path.name in self.page.inner_text("#attach-chips"):
            return True, self.page.inner_text("#attach-chips").strip()
        return False, self.notice_text()

    def find_scope_lock_control(self) -> Any:
        """Locate the confidential 'This chat only' scope control (#609) if rendered."""
        for sel in SCOPE_LOCK_SELECTORS:
            loc = self.page.locator(sel)
            if loc.count() > 0 and loc.first.is_visible():
                return loc.first
        return None


def build_report_payload(
    steps: Sequence[StepRecord],
    errors: Sequence[ErrorEvent],
    selected_flows: Sequence[int],
    total_s: float,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build the machine-readable JSON report structure."""
    counts = {k: sum(1 for s in steps if s.status == k) for k in ("pass", "warn", "fail", "info")}
    return {
        "dry_run": dry_run,
        "flows": list(selected_flows),
        "total_duration_s": round(total_s, 2),
        "summary": counts,
        "error_counts": {
            "console": sum(1 for e in errors if e.kind == "console"),
            "pageerror": sum(1 for e in errors if e.kind == "pageerror"),
            "http": sum(1 for e in errors if e.kind == "http"),
        },
        "steps": [asdict(s) for s in steps],
        "errors": [asdict(e) for e in errors],
    }


def write_reports(
    out_dir: Path,
    payload: dict[str, Any],
    json_path: Path | None = None,
) -> tuple[Path, Path]:
    """Write JSON and Markdown summaries of a live UX journey run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_json = json_path or (out_dir / "report.json")
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_md = out_dir / "report.md"

    report_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if report_json.resolve() != (out_dir / "report.json").resolve():
        (out_dir / "report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    counts = payload["summary"]
    err_counts = payload["error_counts"]
    lines = [
        "# Tona App Live UX Journey Report",
        "",
        f"- Flows run: `{payload['flows']}`",
        f"- Mode: `{'dry-run' if payload.get('dry_run') else 'live'}`",
        f"- Total duration: `{payload['total_duration_s']:.1f} s`",
        f"- Steps: `{counts['pass']} pass`, `{counts['warn']} warn`, `{counts['fail']} fail`, `{counts['info']} info`",
        f"- Errors captured: `{err_counts['console']} console`, "
        f"`{err_counts['pageerror']} pageerror`, `{err_counts['http']} http>=400`",
        "",
        "## Steps",
        "",
        "| Flow | Step | Status | Time (s) | Overflow | Errs+ | Screenshot | Detail |",
        "|---|---|---|---:|---|---:|---|---|",
    ]
    for s in payload["steps"]:
        ov = f"+{s['overflow_px']}px" if s["overflow_px"] else ("inner" if s["inner_overflow"] else "0")
        shot = f"`{s['screenshot']}`" if s["screenshot"] else ""
        detail = str(s["detail"]).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| F{s['flow']} | `{s['step']}` | **{str(s['status']).upper()}** | "
            f"{float(s['duration_s']):.2f} | {ov} | {s['new_errors']} | {shot} | {detail} |"
        )
    if payload["errors"]:
        lines.extend(["", "## Captured Errors", ""])
        for err in payload["errors"]:
            extra = f" ({err['url']})" if err["url"] else ""
            lines.append(f"- `[F{err['flow']}/{err['step']}]` **{err['kind']}**: {err['message']}{extra}")

    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_json, report_md
