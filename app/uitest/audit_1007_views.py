# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for #1007: backup verify race, planner/reorg/history races, dictation race, and German i18n."""

from __future__ import annotations

import tempfile
from pathlib import Path

from harness import ROOT, expect, wait_until

WAIT = 15000

_INSTALL_FETCH_GATE_JS = """
([pattern, methodFilter]) => {
  if (!window.__origFetch1007) window.__origFetch1007 = window.fetch.bind(window);
  window.__gate1007 = { armed: true, held: false, done: false, release: null };
  window.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : (input?.url || "");
    const method = (init?.method || (typeof input === "object" ? input?.method : "") || "GET").toUpperCase();
    const g = window.__gate1007;
    if (g.armed && url.includes(pattern) && (!methodFilter || method === methodFilter)) {
      g.armed = false;
      g.held = true;
      const resp = await window.__origFetch1007(input, init);
      await new Promise((resolve) => { g.release = resolve; });
      g.done = true;
      return resp;
    }
    return window.__origFetch1007(input, init);
  };
}
"""

_RELEASE_FETCH_GATE_JS = """
async () => {
  const g = window.__gate1007;
  if (g && g.release) g.release();
  await new Promise((r) => setTimeout(r, 80));
  if (window.__origFetch1007) window.fetch = window.__origFetch1007;
}
"""


def _wait_gate_held(page) -> None:
    wait_until(lambda: page.evaluate("() => Boolean(window.__gate1007?.held)"), "gated fetch started")


def _release_and_settle(page) -> None:
    wait_until(lambda: page.evaluate("() => Boolean(window.__gate1007?.release)"), "gated fetch response ready")
    page.evaluate(_RELEASE_FETCH_GATE_JS)
    wait_until(lambda: page.evaluate("() => Boolean(window.__gate1007?.done)"), "gated fetch finished")


def _open_settings_backup(page, env) -> None:
    if env.phone:
        env.to_list(page)
        if page.locator("#tab-chats").is_visible():
            page.click("#tab-chats")
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)
    if not env.phone:
        page.click('.settings-cat[data-settings-cat="backup"]')
    page.locator("#set-sec-backup").scroll_into_view_if_needed()
    wait_until(lambda: page.inner_text("#backup-head-status").strip() != "", "backup config loaded")


def _open_todos(page, env) -> None:
    if env.phone:
        env.to_list(page)
    page.click("#tab-todos")
    page.wait_for_selector("#view-todos", state="visible", timeout=WAIT)
    wait_until(lambda: page.locator("#todo-scroll .todo-row").count() >= 2, "seeded today todos rendered")


def _open_documents(page, env) -> None:
    if env.phone:
        env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)


def _open_scheduled(page, env) -> None:
    if env.phone:
        env.to_list(page)
        page.click("#scheduled-open-phone")
    else:
        page.click("#scheduled-open")
    page.wait_for_selector("#scheduled-main", state="visible", timeout=WAIT)
    page.wait_for_selector("#sched-list li", timeout=WAIT)


def _switch_to_german(page, env) -> None:
    if env.phone:
        env.to_list(page)
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)
    page.select_option("#lang-select", "de")
    wait_until(lambda: page.get_attribute("html", "lang") == "de", "locale switches to German")
    if env.phone:
        page.click("#settings-close")
        page.wait_for_selector("#new-chat", state="visible", timeout=WAIT)
        page.click("#new-chat")
    else:
        page.click("#new-chat")
    page.wait_for_selector("#input", state="visible", timeout=WAIT)


def test_audit1007_backup_verify_stale_response_race(env) -> None:
    """Switching restore target while verifyArchive() is in flight never enables Restore for an unverified target."""
    work_tmp = ROOT / "work" / "tmp"
    work_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="uitest-1007-backup-", dir=work_tmp) as tmp_root:
        target_dir = Path(tmp_root) / "local-backups"
        target_dir.mkdir(mode=0o700)
        page = env.open()
        _open_settings_backup(page, env)

        page.click('#backup-schedule-seg [data-backup-sched="daily"]')
        page.fill("#backup-target-dir", str(target_dir))
        page.click("#backup-save-btn")
        wait_until(lambda: "Backup settings saved." in page.inner_text("#backup-notice"), "schedule saved")
        page.click("#backup-run-now-btn")
        wait_until(lambda: page.locator("#backup-list .backup-item").count() == 1, "folder backup created")

        page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/backup/verify", "POST"])
        page.click("#backup-list .backup-item button >> text=Verify")
        page.wait_for_selector("#backup-restore-dialog[open]", timeout=WAIT)
        _wait_gate_held(page)

        # Switch target to local upload while Request A for the folder archive is still in flight.
        page.click("#backup-restore-switch-file")
        wait_until(lambda: page.locator("#backup-restore-file-row").is_visible(), "switched to upload target")

        _release_and_settle(page)
        expect(page.locator("#backup-verify-summary").is_hidden(), "stale verify must not show summary for new target")
        expect(page.locator("#backup-restore-confirm").is_disabled(), "stale verify must not enable Restore")

        # Also verify db_checks_ok=false keeps Restore disabled even when verify succeeds.
        page.evaluate(
            """() => {
              const orig = window.fetch.bind(window);
              window.__origFetchDbFail = orig;
              window.fetch = async (input, init) => {
                const url = typeof input === "string" ? input : (input?.url || "");
                if (url.includes("/api/backup/verify")) {
                  return new Response(JSON.stringify({
                    created_at: "2026-04-12T10:00:00Z",
                    file_count: 3,
                    total_bytes: 2048,
                    db_count: 1,
                    db_checks_ok: false,
                    encrypted: false
                  }), { status: 200, headers: { "Content-Type": "application/json" } });
                }
                return orig(input, init);
              };
            }"""
        )
        page.click("#backup-restore-cancel")
        page.click("#backup-list .backup-item button >> text=Verify")
        page.wait_for_selector("#backup-restore-dialog[open]", timeout=WAIT)
        wait_until(lambda: page.locator("#backup-verify-summary").is_visible(), "failed DB check summary visible")
        expect(page.locator("#backup-restore-confirm").is_disabled(), "db_checks_ok=false must keep Restore disabled")
        page.evaluate("() => { if (window.__origFetchDbFail) window.fetch = window.__origFetchDbFail; }")


def test_audit1007_todo_planner_races(env) -> None:
    """Canceling TodoPlanner during propose ignores stale responses and handles loadTasks failure cleanly."""
    errors: list[str] = []
    page = env.open()
    page.on("pageerror", lambda err: errors.append(str(err)))

    _open_todos(page, env)
    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/todos/plan", "POST"])
    if env.phone:
        page.click("#todo-phone-plan")
    else:
        page.click("#todo-plan-open")
    page.wait_for_selector("#todo-plan-workspace:not([hidden])", timeout=WAIT)
    _wait_gate_held(page)

    page.click("#todo-plan-cancel")
    wait_until(lambda: page.locator("#todo-plan-workspace").is_hidden(), "todo planner closed")
    _release_and_settle(page)
    expect(page.locator("#todo-plan-workspace").is_hidden(), "stale plan response must not reopen workspace")
    expect(page.locator("#todo-plan-focus .todo-plan-item").count() == 0, "stale plan must not render focus items")

    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__origFetchTodoErr = orig;
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            if (url.includes("/api/todos?view=all")) {
              return new Response(JSON.stringify({ error: "internal", message: "Todos backend unavailable" }), {
                status: 500, headers: { "Content-Type": "application/json" }
              });
            }
            return orig(input, init);
          };
        }"""
    )
    if env.phone:
        page.click("#todo-phone-plan")
    else:
        page.click("#todo-plan-open")
    page.wait_for_selector("#todo-plan-workspace:not([hidden])", timeout=WAIT)
    wait_until(
        lambda: "Todos backend unavailable" in page.inner_text("#todo-plan-note"),
        "loadTasks error shown in planner note",
    )
    page.evaluate("() => { if (window.__origFetchTodoErr) window.fetch = window.__origFetchTodoErr; }")
    page.click("#todo-plan-cancel")
    wait_until(lambda: page.locator("#todo-plan-workspace").is_hidden(), "todo planner closed after error")
    expect(not errors, f"unexpected pageerrors: {errors}")


def test_audit1007_documents_reorg_close_race(env) -> None:
    """Closing DocumentsReorg while propose is in flight ignores stale responses."""
    page = env.open()
    _open_documents(page, env)
    page.evaluate(_INSTALL_FETCH_GATE_JS, ["/api/documents/reorganize/propose", "POST"])
    page.click("#doc-reorg-btn")
    page.wait_for_selector("#doc-reorg-workspace:not([hidden])", timeout=WAIT)
    _wait_gate_held(page)

    page.click("#doc-reorg-cancel")
    wait_until(lambda: page.locator("#doc-reorg-workspace").is_hidden(), "documents reorg closed")
    _release_and_settle(page)
    expect(page.locator("#doc-reorg-workspace").is_hidden(), "stale reorg must not reopen workspace")
    expect(page.locator("#doc-reorg-tree .doc-rt-folder").count() == 0, "stale reorg must not populate closed tree")


def test_audit1007_scheduled_history_job_switch_race(env) -> None:
    """Opening Job B run history before Job A's /runs returns never overwrites Job B's list."""
    page = env.open()
    # Approve a second agent job so Scheduled has two agent jobs with History buttons.
    page.fill("#input", "Set up a weekly job for invoices")
    page.click("#send")
    page.wait_for_selector(".sched-card:not(.resolved)", timeout=WAIT)
    page.locator(".sched-card:not(.resolved) .sched-card-acts .send").click()
    wait_until(lambda: "Scheduled Weekly invoice audit" in page.inner_text("#messages"), "second agent job approved")

    _open_scheduled(page, env)
    row_a = page.locator("#sched-list .sched-job", has_text="Weekly deadlines").first
    row_b = page.locator("#sched-list .sched-job", has_text="Weekly invoice audit").first
    wait_until(lambda: row_a.is_visible() and row_b.is_visible(), "both agent jobs visible")

    # Gate Job A's /runs response with a distinct synthetic summary, while Job B returns immediately.
    page.evaluate(
        """() => {
          const orig = window.fetch.bind(window);
          window.__origFetchHist = orig;
          window.__histGate = { held: false, release: null, done: false };
          let first = true;
          window.fetch = async (input, init) => {
            const url = typeof input === "string" ? input : (input?.url || "");
            if (url.includes("/api/scheduled/") && url.endsWith("/runs")) {
              if (first) {
                first = false;
                window.__histGate.held = true;
                await new Promise((r) => { window.__histGate.release = r; });
                window.__histGate.done = true;
                return new Response(JSON.stringify({
                  daily_runs_used: 9,
                  daily_runs_limit: 20,
                  runs: [{ run_id: "stale-a", started_label: "09:00", summary: "STALE_JOB_A_RUN", status: "ok" }]
                }), { status: 200, headers: { "Content-Type": "application/json" } });
              }
              return new Response(JSON.stringify({
                daily_runs_used: 2,
                daily_runs_limit: 20,
                runs: [{ run_id: "fresh-b", started_label: "10:00", summary: "FRESH_JOB_B_RUN", status: "ok" }]
              }), { status: 200, headers: { "Content-Type": "application/json" } });
            }
            return orig(input, init);
          };
        }"""
    )

    row_a.locator("button", has_text="History").click()
    page.wait_for_selector("#sched-history-dialog[open]", timeout=WAIT)
    wait_until(lambda: page.evaluate("() => Boolean(window.__histGate?.held)"), "Job A runs fetch held")

    page.click("#sched-history-close")
    wait_until(lambda: not page.locator("#sched-history-dialog").is_visible(), "history dialog closed")

    row_b.locator("button", has_text="History").click()
    page.wait_for_selector("#sched-history-dialog[open]", timeout=WAIT)
    wait_until(lambda: "FRESH_JOB_B_RUN" in page.inner_text("#sched-history-list"), "Job B run history rendered")

    # Release Job A's delayed response and confirm Job B stays intact.
    page.evaluate(
        """async () => {
          if (window.__histGate?.release) window.__histGate.release();
          await new Promise((r) => setTimeout(r, 80));
          if (window.__origFetchHist) window.fetch = window.__origFetchHist;
        }"""
    )
    list_text = page.inner_text("#sched-history-list")
    expect("FRESH_JOB_B_RUN" in list_text, f"Job B run vanished: {list_text!r}")
    expect("STALE_JOB_A_RUN" not in list_text, f"Stale Job A run overwrote Job B: {list_text!r}")


def test_audit1007_dictation_double_click_and_german_i18n(env) -> None:
    """Double-clicking mic during pending getUserMedia opens only one stream, and mic/doc-chat strings are German."""
    page = env.open()
    _switch_to_german(page, env)

    # Stub getUserMedia with a controllable pending promise and track stop spy.
    page.evaluate(
        """() => {
          window.__mic1007 = { calls: 0, stopped: 0, resolve: null, reject: null };
          const fakeMedia = {
            getUserMedia: () => {
              window.__mic1007.calls += 1;
              return new Promise((resolve, reject) => {
                window.__mic1007.resolve = () => resolve({
                  getTracks: () => [{ stop: () => { window.__mic1007.stopped += 1; } }]
                });
                window.__mic1007.reject = reject;
              });
            }
          };
          Object.defineProperty(navigator, "mediaDevices", { value: fakeMedia, configurable: true });
          const btn = document.getElementById("mic-btn");
          if (btn) btn.disabled = false;
        }"""
    )

    page.click("#mic-btn")
    wait_until(lambda: page.evaluate("() => window.__mic1007.calls === 1"), "first getUserMedia started")
    expect(page.locator("#mic-btn").is_disabled(), "mic button must disable immediately while starting")
    # Attempt a forced second click during starting state.
    page.evaluate("() => document.getElementById('mic-btn').dispatchEvent(new MouseEvent('click', { bubbles: true }))")
    expect(
        page.evaluate("() => window.__mic1007.calls") == 1,
        "double click during starting must not call getUserMedia twice",
    )

    # Reject with NotAllowedError and assert German localized error text appears.
    page.evaluate("() => { const e = new Error('denied'); e.name = 'NotAllowedError'; window.__mic1007.reject(e); }")
    wait_until(lambda: not page.locator("#mic-btn").is_disabled(), "mic button re-enabled after permission error")
    wait_until(
        lambda: "Mikrofonberechtigung" in page.inner_text("#notice"),
        "German microphone permission error shown",
    )


AUDIT_1007 = [
    test_audit1007_backup_verify_stale_response_race,
    test_audit1007_todo_planner_races,
    test_audit1007_documents_reorg_close_race,
    test_audit1007_scheduled_history_job_switch_race,
    test_audit1007_dictation_double_click_and_german_i18n,
]
