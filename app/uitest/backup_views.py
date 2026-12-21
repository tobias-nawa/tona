# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for Settings -> Backup & Restore: manual download, local scheduled folder backup,
verify and restore dialog, and WCAG 2.2 AA contrast in Light and Dark (#680)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from contrast import assert_wcag_contrast
from harness import ROOT, expect, wait_until

WAIT = 15000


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


def _maybe_shot(page, name: str) -> None:
    shots_dir = os.environ.get("TONA_BACKUP_SHOTS_DIR", "").strip()
    if not shots_dir:
        return
    out = Path(shots_dir)
    out.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(out / f"{name}.png"))


def _check_contrast(page, label: str, shot_name: str = "") -> None:
    rep = assert_wcag_contrast(page, label)
    expect(rep["minRatio"] >= 4.5, f"{label}: contrast {rep['minRatio']} < 4.5")
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{label}: horizontal overflow {wide}px")
    if shot_name:
        _maybe_shot(page, shot_name)


def _set_color_scheme(page, scheme: str) -> None:
    page.emulate_media(color_scheme=scheme, reduced_motion="reduce")
    page.evaluate(
        """() => {
            void getComputedStyle(document.documentElement).backgroundColor;
            const finite = document.getAnimations().filter((a) => {
                const t = a.effect && a.effect.getTiming();
                return t && t.iterations !== Infinity;
            });
            const settled = Promise.all(finite.map((a) => a.finished.catch(() => {})));
            const cap = new Promise((r) => setTimeout(r, 500));
            return Promise.race([settled, cap]).then(
                () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))
            );
        }"""
    )


def _check_light_dark(page, env, prefix: str, shot_prefix: str = "") -> None:
    tag = "phone" if env.phone else "desktop"
    _check_contrast(page, f"{prefix}-light", f"{shot_prefix}-{tag}-light" if shot_prefix else "")
    _set_color_scheme(page, "dark")
    _check_contrast(page, f"{prefix}-dark", f"{shot_prefix}-{tag}-dark" if shot_prefix else "")
    _set_color_scheme(page, "light")


def _restore_live_reloads_page(page, dl_path) -> None:
    """An app that restores live (restart_recommended false) names no restart and reloads on close, so Todos and
    every other view show the restored data. The answer is rewritten in the page: that keeps the upload intact."""
    page.evaluate(
        """() => {
            const real = window.fetch;
            window.fetch = async (...args) => {
                const res = await real(...args);
                if (!String(args[0]).includes("/api/backup/restore")) return res;
                const body = { ...(await res.json()), restart_recommended: false };
                const headers = { "Content-Type": "application/json" };
                return new Response(JSON.stringify(body), { status: res.status, headers });
            };
            window.__beforeRestore = true;
        }"""
    )
    page.click("#backup-restore-open")
    page.wait_for_selector("#backup-restore-dialog[open]", timeout=WAIT)
    page.set_input_files("#backup-restore-file", str(dl_path))
    page.click("#backup-verify-btn")
    wait_until(lambda: page.locator("#backup-verify-summary").is_visible(), "second archive verifies")
    page.click("#backup-restore-confirm")
    wait_until(lambda: page.locator("#backup-restore-done").is_visible(), "second restore completes")
    expect("Restart" not in page.inner_text("#backup-restore-done"), "no restart message after a live restore")
    expect("page reloads" in page.inner_text("#backup-restore-done"), "reload note shown after a live restore")
    page.click("#backup-restore-cancel")
    wait_until(lambda: page.evaluate("window.__beforeRestore === undefined"), "page reloads after a live restore")
    page.wait_for_selector("#backup-restore-open", state="attached", timeout=WAIT)


def test_backup_settings_schedule_verify_and_restore(env) -> None:
    """Manual download, local folder schedule + Run now, Verify & restore dialog, and WCAG 2.2 AA contrast."""
    work_tmp = ROOT / "work" / "tmp"
    work_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="uitest-backup-", dir=work_tmp) as tmp_root:
        target_dir = Path(tmp_root) / "local-backups"
        target_dir.mkdir(mode=0o700)
        dl_path = Path(tmp_root) / "downloaded.zip"

        page = env.open()
        _open_settings_backup(page, env)
        wait_until(lambda: "Schedule off" in page.inner_text("#backup-head-status"), "backup config loads")

        # 1. Manual download produces a valid zip archive.
        with page.expect_download(timeout=WAIT) as dl_info:
            page.click("#backup-download-btn")
        dl = dl_info.value
        expect(dl.suggested_filename.startswith("tona-backup-"), f"filename: {dl.suggested_filename!r}")
        expect(dl.suggested_filename.endswith(".zip"), f"zip ext: {dl.suggested_filename!r}")
        dl.save_as(str(dl_path))
        expect(dl_path.read_bytes()[:4] == b"PK\x03\x04", "downloaded file is a valid zip archive")

        # 2. Configure local daily schedule + Run now.
        page.click('#backup-schedule-seg [data-backup-sched="daily"]')
        page.fill("#backup-target-dir", str(target_dir))
        page.fill("#backup-keep-count", "3")
        page.click("#backup-save-btn")
        wait_until(lambda: "Backup settings saved." in page.inner_text("#backup-notice"), "schedule saves")
        expect("Daily at 02:00" in page.inner_text("#backup-head-status"), "head status reflects Daily")

        page.click("#backup-run-now-btn")
        wait_until(lambda: page.locator("#backup-list .backup-item").count() == 1, "folder backup appears in list")
        expect("Last backup:" in page.inner_text("#backup-last-status"), "last backup status updated")
        page.locator("#set-sec-backup").scroll_into_view_if_needed()
        _check_light_dark(page, env, "backup-section", "backup-section")

        # 3. Verify folder archive inside the Verify & restore dialog.
        page.click("#backup-list .backup-item button >> text=Verify")
        page.wait_for_selector("#backup-restore-dialog[open]", timeout=WAIT)
        wait_until(lambda: page.locator("#backup-verify-summary").is_visible(), "folder archive verifies")
        expect("passed integrity check" in page.inner_text("#backup-verify-summary"), "DB check shown")
        expect("safety copy" in page.inner_text("#backup-verify-summary"), "safety copy warning shown")
        _check_light_dark(page, env, "backup-dialog", "backup-dialog")

        # 4. Switch to uploaded file, verify, and confirm restore.
        page.click("#backup-restore-switch-file")
        page.set_input_files("#backup-restore-file", str(dl_path))
        page.click("#backup-verify-btn")
        wait_until(lambda: page.locator("#backup-verify-summary").is_visible(), "uploaded archive verifies")
        page.click("#backup-restore-confirm")
        wait_until(lambda: page.locator("#backup-restore-done").is_visible(), "restore completes")
        done_text = page.inner_text("#backup-restore-done")
        expect("Restored" in done_text and "Safety copy:" in done_text, f"unexpected restore message: {done_text!r}")
        expect("Restart tona-app" in done_text, "restart hint shown when the app cannot reopen its stores")
        expect(not page.locator("#backup-restore-done-live").is_visible(), "no reload note next to the restart hint")
        page.click("#backup-restore-cancel")

        _restore_live_reloads_page(page, dl_path)

        # 5. Switch through S3, WebDAV, and SFTP target forms and verify WCAG 2.2 AA contrast in Light & Dark.
        for kind, panel_sel in (
            ("s3", "#backup-s3-fields"),
            ("webdav", "#backup-webdav-fields"),
            ("sftp", "#backup-sftp-fields"),
        ):
            page.click(f'#backup-target-seg [data-backup-target="{kind}"]')
            page.wait_for_selector(panel_sel, state="visible", timeout=WAIT)
            expect(page.locator("#backup-remote-enc-note").is_visible(), f"{kind}: remote encryption note visible")
            expect(page.locator("#backup-test-btn").is_visible(), f"{kind}: test connection button visible")
            page.locator(panel_sel).scroll_into_view_if_needed()
            _check_light_dark(page, env, f"backup-{kind}", f"backup-{kind}")
        page.click('#backup-target-seg [data-backup-target="local"]')
        page.wait_for_selector("#backup-local-fields", state="visible", timeout=WAIT)


BACKUP = [test_backup_settings_schedule_verify_and_restore]
