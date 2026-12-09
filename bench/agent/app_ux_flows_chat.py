# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright live UX journeys 1-4: CRM notes, Helios-9 PDF Q&A, local scope lock, and Canvas web flow."""

from __future__ import annotations

import re
import time

import app_ux_prompts as prompts
from app_ux_runner import (
    CANVAS_CHARTS,
    CANVAS_DATUM,
    CANVAS_INSERT_NOTE,
    CANVAS_ITEMS,
    CANVAS_READOUT,
    SOURCE_CHIPS,
    UI_WAIT_MS,
    Explorer,
    contains_all,
    contains_any,
)


def _close_canvas_if_open(ex: Explorer) -> None:
    if ex.page.get_attribute("#app", "data-canvas") != "open":
        return
    if ex.page.locator("#canvas-close").is_visible():
        ex.page.click("#canvas-close")
    elif ex.page.locator("#canvas-toggle").is_visible():
        ex.page.click("#canvas-toggle")


def _verify_f1_notes(ex: Explorer) -> None:
    mark = ex.mark()
    ex.goto_tab("notes")
    ex.wait_until(lambda: ex.page.locator("#note-tree .pgname").count() > 0, timeout_s=8.0)
    tree_names = [t.strip() for t in ex.page.locator("#note-tree .pgname").all_inner_texts()]
    opened_md = ""
    target = ex.page.locator("#note-tree .pgname", has_text=re.compile(r"Sonnenberg", re.I))
    if target.count() == 0:
        target = ex.page.locator("#note-tree .pgname", has_text=re.compile(r"Kunde", re.I))
    if target.count() > 0:
        target.first.click()
        ex.page.wait_for_selector("#note-body:not([hidden])", timeout=UI_WAIT_MS)
        opened_md = ex.page.inner_text("#note-view").strip()
    elif ex.page.locator("#note-tree .pgname").count() > 0:
        ex.page.locator("#note-tree .pgname").first.click()
        ex.page.wait_for_selector("#note-body:not([hidden])", timeout=UI_WAIT_MS)
        opened_md = ex.page.inner_text("#note-view").strip()

    has_customer = any(re.search(r"sonnenberg|kunde", n, re.I) for n in tree_names)
    has_fields = contains_any(opened_md, prompts.F1_NOTE_FIELDS)
    status = "pass" if (has_customer and has_fields) else ("warn" if tree_names else "fail")
    ex.record(
        "verify-notes-no-reload",
        status,
        f"tree={tree_names[:8]}, has_customer={has_customer}, has_fields={has_fields}, md_len={len(opened_md)}",
        mark,
        "f1-notes-live",
    )


def _save_f1_to_note_and_canvas(ex: Explorer) -> None:
    mark = ex.mark()
    asst = ex.page.locator("#messages li.msg.assistant")
    saved_note, sent_canvas = False, False
    if asst.count() > 0:
        last = asst.nth(asst.count() - 1)
        save_btn = last.locator('button[aria-label="Save to notes"]')
        if save_btn.count() > 0 and save_btn.is_visible():
            save_btn.click()
            time.sleep(0.8)
            saved_note = True
        canvas_btn = last.locator('button[aria-label="Send to canvas"]')
        if canvas_btn.count() > 0 and canvas_btn.is_visible():
            canvas_btn.click()
            ex.wait_until(lambda: ex.page.locator(CANVAS_ITEMS).count() > 0, timeout_s=8.0)
            sent_canvas = ex.page.locator(CANVAS_ITEMS).count() > 0
    ex.record(
        "save-to-note-and-canvas",
        "pass" if (saved_note and sent_canvas) else "warn",
        f"saved_note={saved_note}, sent_canvas={sent_canvas}, canvas_items={ex.page.locator(CANVAS_ITEMS).count()}",
        mark,
        "f1-canvas-saved",
    )
    _close_canvas_if_open(ex)


def run_flow_1(ex: Explorer) -> None:
    """Flow 1: Customer Notes CRM structure, live Notes verification, synthetic CV briefing, Canvas export."""
    ex.cur_flow = 1
    print("\n=== Flow 1: Customer Notes CRM + Synthetic CV ===", flush=True)
    ex.new_chat()

    mark = ex.mark()
    r1 = ex.send_and_wait(prompts.F1_PROPOSE_PROMPT, shot_prefix="f1-turn1")
    ok1 = bool(r1["reply"]) and not r1["timed_out"]
    ex.record(
        "propose-structure",
        "pass" if ok1 else "fail",
        f"reply_len={len(str(r1['reply']))}, ran={r1['ran']}",
        mark,
        "f1-propose",
    )

    mark = ex.mark()
    r2 = ex.send_and_wait(prompts.F1_CREATE_PROMPT, shot_prefix="f1-turn2")
    ok2 = bool(r2["reply"]) and not r2["timed_out"]
    ex.record(
        "create-notes-live",
        "pass" if ok2 else "fail",
        f"reply_len={len(str(r2['reply']))}, ran={r2['ran']}",
        mark,
        "f1-created",
    )

    _verify_f1_notes(ex)

    mark = ex.mark()
    cv_path = ex.fixture("cv-max-example.pdf")
    ex.goto_tab("chats")
    attached, attach_msg = ex.try_chat_attach(cv_path)
    upload_mode = "chat-attach"
    if not attached:
        upload_mode = f"documents-fallback ({attach_msg})"
        ex.upload_document(cv_path)
        ex.goto_tab("chats")
        if ex.page.locator("#chat-list .item").count() > 0:
            ex.page.locator("#chat-list .item").first.click()
            time.sleep(0.3)

    r3 = ex.send_and_wait(prompts.F1_BRIEFING_PROMPT, shot_prefix="f1-briefing")
    reply3 = str(r3["reply"])
    has_cv = contains_any(reply3, prompts.F1_CV_FACTS)
    ex.record(
        "briefing-note-plus-cv",
        "pass" if (has_cv and not r3["timed_out"]) else "warn",
        f"upload={upload_mode}, cv_facts={has_cv}, ran={r3['ran']}, reply_len={len(reply3)}",
        mark,
        "f1-briefing",
    )
    _save_f1_to_note_and_canvas(ex)


def _upload_helios_handbook(ex: Explorer) -> None:
    mark = ex.mark()
    pdf_path = ex.fixture("helios-9-handbuch.pdf")
    if ex.f2_chat_drop:
        ex.new_chat()
        attached, info = ex.try_chat_attach(pdf_path)
        ex.record(
            "attach-helios-pdf-chat",
            "pass" if attached else "fail",
            f"attached={attached}, chips={info!r}",
            mark,
            "f2-chat-attached",
        )
        return
    doc_info = ex.upload_document(pdf_path, wait_s=60.0)
    indexed = bool(doc_info["pages_preview"]) and doc_info["state"].lower() != "failed"
    ex.record(
        "upload-helios-pdf",
        "pass" if indexed else "fail",
        f"title={doc_info['title']!r}, state={doc_info['state']!r}, preview_len={len(doc_info['pages_preview'])}",
        mark,
        "f2-doc-uploaded",
    )
    ex.new_chat()


def _ask_handbook_fact(ex: Explorer, step: str, prompt: str, needles: tuple[str, ...], shot: str) -> None:
    mark = ex.mark()
    res = ex.send_and_wait(prompt, shot_prefix=shot)
    ok, missing = contains_all(str(res["reply"]), needles)
    ex.record(
        step,
        "pass" if ok else "fail",
        f"missing={missing}, ran={res['ran']}, reply={str(res['reply'])[:220]!r}",
        mark,
        shot,
    )


def run_flow_2(ex: Explorer) -> None:
    """Flow 2: Helios-9 PDF drop, multi-turn hard-fact Q&A, formatted summary note, and source chip."""
    ex.cur_flow = 2
    print("\n=== Flow 2: Multi-Turn Helios-9 PDF Drop + Formatted Note + Source Chip ===", flush=True)
    _upload_helios_handbook(ex)

    _ask_handbook_fact(ex, "fact-q1-err-492-k", prompts.F2_Q1_PROMPT, prompts.F2_Q1_NEEDLES, "f2-q1")
    _ask_handbook_fact(ex, "fact-q2-port-vlan", prompts.F2_Q2_PROMPT, prompts.F2_Q2_NEEDLES, "f2-q2")
    _ask_handbook_fact(ex, "fact-q3-spare-part", prompts.F2_Q3_PROMPT, prompts.F2_Q3_NEEDLES, "f2-q3")

    mark = ex.mark()
    r4 = ex.send_and_wait(prompts.F2_NOTE_PROMPT, shot_prefix="f2-note")
    ex.record(
        "create-helios-note",
        "pass" if (bool(r4["reply"]) and not r4["timed_out"]) else "fail",
        f"ran={r4['ran']}, reply_len={len(str(r4['reply']))}",
        mark,
        "f2-note-chat",
    )

    mark = ex.mark()
    ex.goto_tab("notes")
    ex.wait_until(
        lambda: ex.page.locator("#note-tree .pgname", has_text=re.compile(r"Helios", re.I)).count() > 0,
        timeout_s=8.0,
    )
    helios_btn = ex.page.locator("#note-tree .pgname", has_text=re.compile(r"Helios", re.I))
    note_text = ""
    if helios_btn.count() > 0:
        helios_btn.first.click()
        ex.page.wait_for_selector("#note-body:not([hidden])", timeout=UI_WAIT_MS)
        ex.wait_until(lambda: "helios" in ex.page.inner_text("#note-title").lower(), timeout_s=8.0)
        note_text = ex.page.inner_text("#note-view").strip()
    has_facts = contains_any(note_text, prompts.F2_NOTE_NEEDLES)
    has_pdf_ref = "helios-9-handbuch" in note_text.lower()
    chip_count = ex.page.locator(SOURCE_CHIPS).count()
    ex.record(
        "verify-helios-note",
        "pass" if (helios_btn.count() > 0 and has_facts) else "warn",
        f"found={helios_btn.count() > 0}, facts={has_facts}, pdf_ref={has_pdf_ref}, source_chips={chip_count}",
        mark,
        "f2-note-view",
    )


def run_flow_3(ex: Explorer) -> None:
    """Flow 3: Confidential contract PDF local scope isolation (#609)."""
    ex.cur_flow = 3
    print("\n=== Flow 3: Confidential Contract Local Scope Isolation (#609) ===", flush=True)
    ex.new_chat()

    mark = ex.mark()
    secret_pdf = ex.fixture("kunden-geheimvertrag.pdf")
    attached, attach_info = ex.try_chat_attach(secret_pdf)
    scope_ctrl = ex.find_scope_lock_control() if attached else None

    if not attached:
        ex.record(
            "attach-confidential-pdf",
            "warn",
            f"Chat composer rejected PDF (#609 not active in this build): {attach_info!r}",
            mark,
            "f3-pdf-rejected",
        )
        mark = ex.mark()
        ex.new_chat()
        r_iso = ex.send_and_wait(prompts.F3_BASELINE_PROMPT, shot_prefix="f3-baseline-iso")
        leaked = contains_any(str(r_iso["reply"]), prompts.F3_LEAK_NEEDLES[:2])
        ex.record(
            "baseline-no-leak",
            "fail" if leaked else "info",
            f"leaked={leaked} (skipped same-chat lock check because PDF attach is absent)",
            mark,
            "f3-baseline-iso",
        )
        return

    locked = False
    if scope_ctrl is not None:
        if scope_ctrl.get_attribute("aria-pressed") != "true" and scope_ctrl.get_attribute("aria-checked") != "true":
            scope_ctrl.click()
            time.sleep(0.25)
        locked = True
    ex.record(
        "attach-confidential-lock",
        "pass" if locked else "warn",
        f"attached={attached}, lock_control_found={locked}, chips={attach_info!r}",
        mark,
        "f3-locked-chip",
    )

    mark = ex.mark()
    r_same = ex.send_and_wait(prompts.F3_SAME_CHAT_PROMPT, shot_prefix="f3-same-chat")
    ok_same = prompts.F3_DISCOUNT_CODE in str(r_same["reply"]).upper()
    ex.record(
        "same-chat-knows-secret",
        "pass" if ok_same else "fail",
        f"has_secret={ok_same}, reply={str(r_same['reply'])[:220]!r}",
        mark,
        "f3-same-chat",
    )

    mark = ex.mark()
    ex.new_chat()
    r_new = ex.send_and_wait(prompts.F3_NEW_CHAT_PROMPT, shot_prefix="f3-new-chat")
    leaked = contains_any(str(r_new["reply"]), prompts.F3_LEAK_NEEDLES)
    ex.record(
        "new-chat-no-leak",
        "fail" if leaked else "pass",
        f"leaked={leaked}, ran={r_new['ran']}, reply={str(r_new['reply'])[:220]!r}",
        mark,
        "f3-new-chat-isolation",
    )


def _hover_and_save_f4_canvas(ex: Explorer) -> None:
    mark = ex.mark()
    hovered = False
    readout = ""
    datum = ex.page.locator(CANVAS_DATUM)
    if datum.count() > 0:
        datum.first.hover()
        time.sleep(0.3)
        hovered = True
        ro = ex.page.locator(CANVAS_READOUT)
        readout = ro.first.inner_text().strip() if ro.count() > 0 else ""
    ex.record(
        "hover-chart-tooltip",
        "pass" if hovered else "info",
        f"hovered={hovered}, readout={readout!r}",
        mark,
        "f4-chart-hover" if hovered else None,
    )

    mark = ex.mark()
    saved_via = "none"
    ins_btn = ex.page.locator(CANVAS_INSERT_NOTE)
    if ins_btn.count() > 0 and ins_btn.first.is_visible():
        ins_btn.first.click()
        ex.page.wait_for_selector("#chart-note-dialog[open]", timeout=UI_WAIT_MS)
        ex.page.fill("#chart-note-name", prompts.F4_NOTE_TITLE)
        ex.page.click("#chart-note-submit")
        ex.wait_until(lambda: ex.page.locator("#note-body").is_visible(), timeout_s=8.0)
        saved_via = "chart-insert-note"
    else:
        asst = ex.page.locator("#messages li.msg.assistant")
        if asst.count() > 0:
            save_btn = asst.nth(asst.count() - 1).locator('button[aria-label="Save to notes"]')
            if save_btn.count() > 0 and save_btn.is_visible():
                save_btn.click()
                time.sleep(0.7)
                saved_via = "msg-save-note"
    ex.record(
        "save-weather-note", "pass" if saved_via != "none" else "warn", f"saved_via={saved_via}", mark, "f4-saved-note"
    )
    _close_canvas_if_open(ex)


def run_flow_4(ex: Explorer) -> None:
    """Flow 4: Web search clarification, inline approval, Canvas chart, hover tooltip, and Note PNG."""
    ex.cur_flow = 4
    print("\n=== Flow 4: Web Search + Approval + Canvas Chart + Hover Tooltip + Note PNG ===", flush=True)
    ex.new_chat()

    mark = ex.mark()
    r1 = ex.send_and_wait(prompts.F4_WEATHER_PROMPT, approve_web=False, shot_prefix="f4-t1")
    reply1 = str(r1["reply"])
    asked_city = ("?" in reply1) or contains_any(reply1, prompts.F4_CLARIFY_NEEDLES)
    ex.record(
        "clarifying-question",
        "pass" if (asked_city and not r1["timed_out"]) else "warn",
        f"asked_city={asked_city}, ran={r1['ran']}, reply={reply1[:200]!r}",
        mark,
        "f4-clarify",
    )

    mark = ex.mark()
    r2 = ex.send_and_wait(prompts.F4_CITY_REPLY, approve_web=True, shot_prefix="f4-t2")
    reply2 = str(r2["reply"])
    ex.record(
        "puchheim-web-approval",
        "pass" if (bool(reply2) and not r2["timed_out"]) else "fail",
        f"web_approved={r2['web_approved']}, ran={r2['ran']}, reply={reply2[:220]!r}",
        mark,
        "f4-weather-answer",
    )

    mark = ex.mark()
    r3 = ex.send_and_wait(prompts.F4_CANVAS_PROMPT, approve_web=True, shot_prefix="f4-t3")
    if ex.page.get_attribute("#app", "data-canvas") != "open":
        ex.page.click("#canvas-toggle")
        time.sleep(0.3)
    item_count = ex.page.locator(CANVAS_ITEMS).count()
    chart_count = ex.page.locator(CANVAS_CHARTS).count()
    ex.record(
        "canvas-5day-chart-or-table",
        "pass" if item_count > 0 else "warn",
        f"canvas_items={item_count}, chart_svgs={chart_count}, ran={r3['ran']}",
        mark,
        "f4-canvas",
    )
    _hover_and_save_f4_canvas(ex)
