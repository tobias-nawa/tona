# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright live UX journeys 5-9: OCR/CSV/ZIP, Batch Jobs, Audio STT, Robustness, and Vision Q&A."""

from __future__ import annotations

import re
import time

import app_ux_prompts as prompts
from app_ux_runner import DESKTOP_VP, PHONE_VP, UI_WAIT_MS, Explorer, contains_any, snapshot_folder


def run_flow_5(ex: Explorer) -> None:
    """Flow 5: Document OCR invoice scan, budget CSV sum, and safe ZIP filing without extraction."""
    ex.cur_flow = 5
    print("\n=== Flow 5: Document OCR + CSV + ZIP ===", flush=True)

    mark = ex.mark()
    scan_info = ex.upload_document(ex.fixture("rechnung-scan.png"), wait_s=90.0)
    ex.record(
        "upload-ocr-scan",
        "pass" if scan_info["state"].lower() != "failed" else "warn",
        f"state={scan_info['state']!r}, ocr={scan_info['ocr']!r}, preview={scan_info['pages_preview'][:160]!r}",
        mark,
        "f5-ocr-scan",
    )

    mark = ex.mark()
    csv_path = ex.fixture("projekt-budget.csv")
    csv_info = ex.upload_document(csv_path, wait_s=30.0)
    ex.record(
        "upload-budget-csv",
        "pass" if csv_info["state"].lower() != "failed" else "warn",
        f"state={csv_info['state']!r}, title={csv_info['title']!r}",
        mark,
        "f5-budget-csv",
    )

    mark = ex.mark()
    zip_path = ex.fixture("unterlagen-paket.zip")
    zip_info = ex.upload_document(zip_path, wait_s=30.0)
    ex.goto_tab("sources")
    ex.page.set_input_files("#src-file", str(zip_path))
    ex.wait_until(
        lambda: (
            ex.page.locator("#src-body").is_visible() and "unterlagen-paket.zip" in ex.page.inner_text("#src-title")
        ),
        timeout_s=10.0,
    )
    src_text = ex.page.inner_text("#src-view").strip() if ex.page.locator("#src-body").is_visible() else ""
    safe_archive = "cannot open archives" in src_text.lower() or (
        "vertrag-entwurf" not in src_text.lower() and "checkliste" not in src_text.lower()
    )
    ex.record(
        "archive-zip-no-extract",
        "pass" if safe_archive else "fail",
        f"doc_state={zip_info['state']!r}, src_view={src_text[:160]!r}",
        mark,
        "f5-zip-safe",
    )

    mark = ex.mark()
    ex.new_chat()
    ex.try_chat_attach(csv_path)
    res = ex.send_and_wait(prompts.F5_QUERY_PROMPT, shot_prefix="f5-query")
    reply = str(res["reply"])
    has_inv = contains_any(reply, prompts.F5_INVOICE_NUMBER) and contains_any(reply, prompts.F5_INVOICE_AMOUNT)
    has_sum = contains_any(reply, prompts.F5_CSV_TOTAL)
    status = "pass" if (has_inv and has_sum) else ("warn" if (has_inv or has_sum) else "fail")
    ex.record(
        "query-ocr-and-csv-total",
        status,
        f"has_inv={has_inv}, has_csv_sum={has_sum}, ran={res['ran']}, reply={reply[:240]!r}",
        mark,
        "f5-query-answer",
    )


def run_flow_6(ex: Explorer) -> None:
    """Flow 6: Scheduled reminder approval and Folder Batch Job 3-sample preview with untouched originals."""
    ex.cur_flow = 6
    print("\n=== Flow 6: Batch Jobs 3-Sample Preview + Scheduled Reminder ===", flush=True)

    batch_dir = ex.fixture("batch-folder")
    before_hashes = snapshot_folder(batch_dir)

    mark = ex.mark()
    ex.new_chat()
    r1 = ex.send_and_wait(prompts.F6_REMINDER_PROMPT, approve_schedule=True, shot_prefix="f6-reminder")
    ex.record(
        "create-reminder-chat",
        "pass" if (bool(r1["reply"]) and not r1["timed_out"]) else "fail",
        f"sched_approved={r1['sched_approved']}, ran={r1['ran']}, reply={str(r1['reply'])[:200]!r}",
        mark,
        "f6-reminder-chat",
    )

    mark = ex.mark()
    ex.page.click("#scheduled-open")
    ex.page.wait_for_selector("#scheduled-main", state="visible", timeout=UI_WAIT_MS)
    time.sleep(0.5)
    sched_text = ex.page.inner_text("#sched-list")
    has_rem = contains_any(sched_text, prompts.F6_REMINDER_NEEDLES)
    ex.record(
        "verify-scheduled-list",
        "pass" if has_rem else "warn",
        f"has_reminder={has_rem}, items={ex.page.locator('#sched-list li').count()}",
        mark,
        "f6-scheduled-list",
    )

    mark = ex.mark()
    if ex.page.locator("#btn-sched-new").is_visible():
        ex.page.click("#btn-sched-new")
        ex.page.wait_for_selector("#sched-drawer:not([hidden])", timeout=UI_WAIT_MS)
        ex.page.click("#sched-mode-batch")
        ex.page.wait_for_selector("#sched-drawer-batch:not([hidden])", timeout=UI_WAIT_MS)
    else:
        ex.page.click("#sched-mode-batch")
        ex.page.wait_for_selector("#batch-jobs-pane:not([hidden])", timeout=UI_WAIT_MS)
    ex.page.fill("#bj-folder", str(batch_dir))
    ex.page.select_option("#bj-task", "tag_summarize")
    ex.page.fill("#bj-title", prompts.F6_BATCH_TITLE)
    ex.page.click("#bj-preview-btn")
    preview_ok = ex.wait_until(
        lambda: (
            ex.page.locator("#bj-preview").is_visible()
            or (ex.page.locator("#bj-notice").is_visible() and bool(ex.page.inner_text("#bj-notice").strip()))
        ),
        timeout_s=90.0,
        poll_s=0.5,
    )
    summary = ex.page.inner_text("#bj-preview-summary").strip() if ex.page.locator("#bj-preview").is_visible() else ""
    bj_notice = ex.page.inner_text("#bj-notice").strip() if ex.page.locator("#bj-notice").is_visible() else ""
    samples = ex.page.locator("#bj-preview-list .bj-item").count()
    ex.record(
        "batch-folder-preview",
        "pass" if (preview_ok and samples >= 1 and not bj_notice) else "fail",
        f"samples={samples}, summary={summary!r}, notice={bj_notice!r}",
        mark,
        "f6-batch-preview",
    )
    if ex.page.locator("#btn-sched-drawer-close").is_visible():
        ex.page.click("#btn-sched-drawer-close")

    mark = ex.mark()
    after_hashes = snapshot_folder(batch_dir)
    untouched = before_hashes == after_hashes
    ex.record(
        "verify-batch-originals-untouched",
        "pass" if untouched else "fail",
        f"files={len(after_hashes)}, hashes_match={untouched}",
        mark,
    )


def run_flow_7(ex: Explorer) -> None:
    """Flow 7: Audio WAV attachment transcription, saving transcript to Notes, and Ctrl+K global search."""
    ex.cur_flow = 7
    print("\n=== Flow 7: Audio STT + Save Note + Ctrl+K Global Search ===", flush=True)

    ex.new_chat()
    audio_path = ex.fixture("kunden-memo.wav")

    mark = ex.mark()
    ex.page.set_input_files("#attach-input", str(audio_path))
    ex.page.wait_for_selector("#audio-card:not([hidden])", timeout=UI_WAIT_MS)
    ex.snap("f7-audio-card")
    ex.page.click("#audio-transcribe")
    done = ex.wait_until(
        lambda: ex.page.locator("#audio-result").is_visible() or bool(ex.notice_text()),
        timeout_s=120.0,
        poll_s=0.5,
    )
    transcript_ok = done and ex.page.locator("#audio-result").is_visible()
    seg_text = ex.page.inner_text("#audio-segments").strip() if transcript_ok else ""
    ex.record(
        "transcribe-audio-memo",
        "pass" if (transcript_ok and len(seg_text) > 5) else "warn",
        f"ok={transcript_ok}, notice={ex.notice_text()!r}, transcript={seg_text[:200]!r}",
        mark,
        "f7-audio-result",
    )

    mark = ex.mark()
    if transcript_ok:
        ex.page.click("#audio-save-note")
        ex.wait_until(lambda: ex.page.locator("#note-body").is_visible(), timeout_s=10.0)
        title = ex.page.inner_text("#note-title").strip() if ex.page.locator("#note-body").is_visible() else ""
        ex.record(
            "save-transcript-note",
            "pass" if bool(title) else "fail",
            f"note_title={title!r}",
            mark,
            "f7-transcript-note",
        )
    else:
        if ex.page.locator("#audio-close").is_visible():
            ex.page.click("#audio-close")
        ex.record("save-transcript-note", "warn", "Skipped save because transcription returned no segments", mark)

    _run_f7_ctrl_k_search(ex, seg_text)


def _run_f7_ctrl_k_search(ex: Explorer, seg_text: str) -> None:
    mark = ex.mark()
    words = [w for w in re.findall(r"[A-Za-z\xC0-\xFF]{5,}", seg_text) if w.lower() != "speaker"]
    queries = ([words[0]] if words else []) + [prompts.F7_FALLBACK_QUERY]
    hit_summary: list[str] = []
    any_hits = False
    for idx, query in enumerate(queries):
        ex.page.keyboard.press("Control+k")
        ex.page.wait_for_selector('#search-dialog[open], #app[data-section="search"] #search-input', timeout=UI_WAIT_MS)
        ex.page.fill("#search-input", query)
        ex.wait_until(
            lambda: (
                ex.page.locator("#search-results .hit").count() > 0
                or "Nothing found" in ex.page.inner_text("#search-results")
            ),
            timeout_s=8.0,
        )
        n_hits = ex.page.locator("#search-results .hit").count()
        any_hits = any_hits or n_hits > 0
        hit_summary.append(f"{query!r}:{n_hits}")
        if idx == 0:
            ex.snap("f7-ctrl-k-search")
        ex.page.keyboard.press("Escape")
        ex.wait_until(
            lambda: (
                not ex.page.locator("#search-dialog").is_visible()
                and ex.page.get_attribute("#app", "data-section") != "search"
            ),
            timeout_s=4.0,
        )
    ex.record("global-search-ctrl-k", "pass" if any_hits else "warn", f"queries={', '.join(hit_summary)}", mark)


def _f8_switch_model(ex: Explorer) -> None:
    mark = ex.mark()
    model_before = ex.page.inner_text("#model-name").strip()
    switched = False
    names: list[str] = []
    if ex.page.locator("#model-btn").is_enabled():
        ex.page.click("#model-btn")
        ex.page.wait_for_selector("#model-menu:not([hidden])", timeout=UI_WAIT_MS)
        opts = ex.page.locator("#model-menu .model-opt")
        names = [opts.nth(i).locator(".model-opt-name").inner_text().strip() for i in range(opts.count())]
        ex.snap("f8-model-menu")
        other = ex.page.locator('#model-menu .model-opt[aria-selected="false"]')
        if other.count() > 0:
            other.first.click()
            time.sleep(0.5)
            if ex.page.locator("#switch-confirm-dialog[open]").is_visible():
                ex.page.click("#switch-confirm-ok")
            ex.wait_until(
                lambda: ex.page.inner_text("#model-name").strip() not in ("", "Switching..."),
                timeout_s=90.0,
                poll_s=0.5,
            )
            switched = ex.page.inner_text("#model-name").strip() != model_before
            if switched and ex.page.locator("#model-btn").is_enabled():
                ex.page.click("#model-btn")
                ex.page.wait_for_selector("#model-menu:not([hidden])", timeout=UI_WAIT_MS)
                orig = ex.page.locator("#model-menu .model-opt", has_text=model_before)
                if orig.count() > 0:
                    orig.first.click()
                    ex.wait_until(
                        lambda: ex.page.inner_text("#model-name").strip() == model_before, timeout_s=90.0, poll_s=0.5
                    )
        else:
            ex.page.keyboard.press("Escape")
    ex.record(
        "switch-model-mid-chat",
        "pass" if (switched or len(names) == 1) else "warn",
        f"before={model_before!r}, available={names}, switched={switched}",
        mark,
    )


def _f8_rename_and_reload(ex: Explorer) -> None:
    mark = ex.mark()
    if not ex.page.locator("#rename").is_visible() and ex.page.locator("#chat-more-btn").is_visible():
        ex.page.click("#chat-more-btn")
    ex.page.click("#rename")
    ex.page.wait_for_selector("#rename-dialog[open]", timeout=UI_WAIT_MS)
    ex.page.fill("#rename-input", prompts.F8_RENAMED_CHAT)
    ex.page.press("#rename-input", "Enter")
    chat_ok = ex.wait_until(
        lambda: (
            ex.page.inner_text("#chat-title").strip() == prompts.F8_RENAMED_CHAT
            if ex.page.locator("#chat-title").count() > 0
            else prompts.F8_RENAMED_CHAT in ex.page.inner_text("#chat-list")
        ),
        timeout_s=8.0,
    )

    ex.goto_tab("notes")
    if ex.page.locator("#note-tree .pgname").count() == 0:
        ex.page.click("#note-new")
        ex.page.wait_for_selector("#note-name-dialog[open]", timeout=UI_WAIT_MS)
        ex.page.fill("#note-name-input", prompts.F8_TEMP_NOTE)
        ex.page.click("#note-name-ok")
        ex.page.wait_for_selector("#note-body:not([hidden])", timeout=UI_WAIT_MS)
    else:
        ex.page.locator("#note-tree .pgname").last.click()
        ex.page.wait_for_selector("#note-body:not([hidden])", timeout=UI_WAIT_MS)
    if ex.page.locator("#note-done").is_visible():
        ex.page.click("#note-done")
        time.sleep(0.2)
    ex.page.click("#note-rename")
    ex.page.wait_for_selector("#note-name-dialog[open]", timeout=UI_WAIT_MS)
    ex.page.fill("#note-name-input", prompts.F8_RENAMED_NOTE)
    ex.page.click("#note-name-ok")
    note_ok = ex.wait_until(lambda: ex.page.inner_text("#note-title").strip() == prompts.F8_RENAMED_NOTE, timeout_s=8.0)
    ex.record(
        "rename-chat-and-note",
        "pass" if (chat_ok and note_ok) else "fail",
        f"chat_renamed={chat_ok}, note_renamed={note_ok}",
        mark,
        "f8-renamed",
    )

    mark = ex.mark()
    ex.page.reload(wait_until="domcontentloaded")
    ex.page.wait_for_selector("#app:not([hidden])", timeout=UI_WAIT_MS)
    ex.wait_until(lambda: ex.page.locator("#chat-list .item").count() > 0, timeout_s=10.0)
    chat_persists = prompts.F8_RENAMED_CHAT in ex.page.inner_text("#chat-list")
    ex.goto_tab("notes")
    ex.wait_until(lambda: ex.page.locator("#note-tree .pgname").count() > 0, timeout_s=10.0)
    note_persists = prompts.F8_RENAMED_NOTE in ex.page.inner_text("#note-tree")
    ex.record(
        "reload-persistence",
        "pass" if (chat_persists and note_persists) else "fail",
        f"chat_persists={chat_persists}, note_persists={note_persists}",
        mark,
        "f8-after-reload",
    )


def _f8_theme_and_mobile(ex: Explorer) -> None:
    mark = ex.mark()
    ex.page.click("#settings-open")
    ex.page.wait_for_selector('#settings[open], #app[data-section="settings"] #view-settings', timeout=UI_WAIT_MS)
    ex.page.click('#theme-seg [data-theme-opt="dark"]')
    time.sleep(0.2)
    dark_attr = ex.page.evaluate("document.documentElement.dataset.theme || ''")
    ex.snap("f8-settings-dark")
    ex.page.click('#theme-seg [data-theme-opt="light"]')
    time.sleep(0.2)
    light_attr = ex.page.evaluate("document.documentElement.dataset.theme || ''")
    ex.snap("f8-settings-light")

    if ex.page.locator('.settings-cat[data-settings-cat="about"]').is_visible():
        ex.page.click('.settings-cat[data-settings-cat="about"]')
    about_loc = ex.page.locator('#about-licenses-details summary, #settings summary:has-text("Licen")')
    about_found = about_loc.count() > 0
    if about_found:
        about_loc.first.click()
        time.sleep(0.3)
        ex.snap("f8-settings-about-licenses")
    engine_state = ex.page.inner_text("#engine-state").strip()
    ex.page.click("#settings-close") if ex.page.locator("#settings-close").is_visible() else ex.goto_tab("chats")
    ex.record(
        "theme-and-settings-about",
        "pass" if (dark_attr == "dark" and light_attr == "light") else "fail",
        f"dark={dark_attr!r}, light={light_attr!r}, about_found={about_found}, engine={engine_state!r}",
        mark,
    )

    mark = ex.mark()
    ex.page.set_viewport_size(PHONE_VP)
    time.sleep(0.3)
    overflows: list[str] = []
    for label, tab in (
        ("phone-chat", "chats"),
        ("phone-notes", "notes"),
        ("phone-docs", "documents"),
        ("phone-sources", "sources"),
    ):
        ex.goto_tab(tab)
        time.sleep(0.25)
        _, wide, inner = ex.snap(f"f8-{label}")
        if wide > 0 or inner:
            overflows.append(f"{label}:doc+{wide}px,inner={inner}")
    ex.page.set_viewport_size(DESKTOP_VP)
    time.sleep(0.2)
    ex.record(
        "phone-viewport-400x800",
        "pass" if not overflows else "warn",
        "zero horizontal overflow across 4 phone tabs" if not overflows else f"overflows={overflows}",
        mark,
    )


def run_flow_8(ex: Explorer) -> None:
    """Flow 8: Thinking effort, model switch, rename/reload persistence, theme/About, and phone layout."""
    ex.cur_flow = 8
    print("\n=== Flow 8: Mobile / Dark Theme / Model Switch / About Robustness ===", flush=True)
    ex.new_chat()

    mark = ex.mark()
    r0 = ex.send_and_wait(prompts.F8_INIT_PROMPT, shot_prefix="f8-init")
    ex.record(
        "start-chat-for-robustness",
        "pass" if (bool(r0["reply"]) and not r0["timed_out"]) else "fail",
        f"reply={str(r0['reply'])[:140]!r}",
        mark,
    )

    mark = ex.mark()
    ex.page.click("#think-btn")
    ex.page.wait_for_selector("#think-menu:not([hidden])", timeout=UI_WAIT_MS)
    ex.page.click('#think-menu .think-opt[data-effort="low"]')
    lbl_low = ex.page.inner_text("#think-label").strip()
    r_think = ex.send_and_wait(prompts.F8_THINK_PROMPT, shot_prefix="f8-think-low")
    has_391 = "391" in str(r_think["reply"])
    ex.page.click("#think-btn")
    ex.page.wait_for_selector("#think-menu:not([hidden])", timeout=UI_WAIT_MS)
    ex.page.click('#think-menu .think-opt[data-effort="none"]')
    ex.record(
        "switch-thinking-effort",
        "pass" if (lbl_low == "Low" and has_391) else "warn",
        f"label={lbl_low!r}, has_391={has_391}, reply={str(r_think['reply'])[:140]!r}",
        mark,
        "f8-thinking-effort",
    )

    _f8_switch_model(ex)
    _f8_rename_and_reload(ex)
    _f8_theme_and_mobile(ex)


def _f9_check_tooltip(ex: Explorer) -> None:
    mark = ex.mark()
    r1 = ex.send_and_wait(prompts.F9_TURN1_PROMPT, shot_prefix="f9-turn1")
    reply1 = str(r1["reply"])
    has_canvas = contains_any(reply1, prompts.F9_CANVAS_NEEDLES)
    has_wed = contains_any(reply1, prompts.F9_WEDNESDAY_NEEDLES)
    has_two = bool(re.search(r"(?i)(?:^|[^0-9.,-])2(?:\.0|,0)?\s*(?:°\s*c|°|grad\b|c\b)", reply1))
    ok1 = has_canvas and has_two and not r1["timed_out"]
    status1 = "pass" if (ok1 and has_wed) else ("warn" if (has_canvas or has_two) else "fail")
    ex.record(
        "vision-canvas-and-tooltip",
        status1,
        f"canvas={has_canvas}, wed={has_wed}, temp_2c={has_two}, notice={r1['notice']!r}, reply={reply1[:260]!r}",
        mark,
        "f9-turn1-canvas-tooltip",
    )


def _f9_check_sidebar(ex: Explorer) -> None:
    mark = ex.mark()
    r2 = ex.send_and_wait(prompts.F9_TURN2_PROMPT, shot_prefix="f9-turn2")
    reply2 = str(r2["reply"])
    matched = [name for name, aliases in prompts.F9_SIDEBAR_ITEMS if contains_any(reply2, aliases)]
    if len(matched) >= 4 and not r2["timed_out"]:
        status2 = "pass"
    elif len(matched) >= 2 and not r2["timed_out"]:
        status2 = "warn"
    else:
        status2 = "fail"
    ex.record(
        "vision-multiturn-sidebar",
        status2,
        f"matched={len(matched)}/7 ({matched}), notice={r2['notice']!r}, reply={reply2[:260]!r}",
        mark,
        "f9-turn2-sidebar",
    )


def run_flow_9(ex: Explorer) -> None:
    """Flow 9: Multimodal UI screenshot drop and 2-turn vision Q&A on Canvas tooltip and sidebar items."""
    ex.cur_flow = 9
    print("\n=== Flow 9: Multimodal App Screenshot Drop + 2-Turn Vision Q&A ===", flush=True)
    ex.new_chat()

    mark = ex.mark()
    img_path = ex.fixture("tona-ui-screenshot.png")
    attached, chip_info = ex.try_chat_attach(img_path)
    chip_visible = (
        ex.page.locator("#attach-chips .attach-chip").count() > 0 and ex.page.locator("#attach-chips").is_visible()
    )
    ex.record(
        "attach-ui-screenshot",
        "pass" if (attached and chip_visible) else "fail",
        f"attached={attached}, chip_visible={chip_visible}, chips={chip_info!r}",
        mark,
        "f9-attached-chip",
    )
    if not attached:
        return

    _f9_check_tooltip(ex)
    _f9_check_sidebar(ex)
