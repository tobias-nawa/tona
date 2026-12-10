# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for issue #777: keyboard nav, focus traps, WCAG 2.2 AA contrast, i18n, and streaming/layout perf."""

from __future__ import annotations

from contrast import assert_wcag_contrast
from harness import expect, wait_until

WAIT = 15000


def _open_scheduled(env, page) -> None:
    if env.phone:
        env.to_list(page)
        page.click("#scheduled-open-phone")
    else:
        page.click("#scheduled-open")
    page.wait_for_selector("#scheduled-main", state="visible", timeout=WAIT)


def _open_settings(env, page) -> None:
    if env.phone:
        env.to_list(page)
        page.click("#settings-open-phone")
    else:
        page.click("#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)


def test_audit777_keyboard_tabs_and_backup_radios(env) -> None:
    """Desktop tabs never lock out keyboard Tab or hidden #tab-chats; backup radiogroups support Arrow keys."""
    page = env.open()
    if not env.phone:
        # On desktop when section="chats", #tab-chats is hidden so #tab-todos must hold tabindex=0.
        state = page.evaluate(
            """() => ({
                chatsHidden: getComputedStyle(document.getElementById('tab-chats')).display === 'none',
                todosTabIndex: document.getElementById('tab-todos').tabIndex,
            })"""
        )
        expect(state["chatsHidden"], f"expected #tab-chats hidden on desktop: {state}")
        expect(state["todosTabIndex"] == 0, f"expected #tab-todos tabIndex=0 on desktop: {state}")

        # ArrowUp from #tab-todos must wrap to #tab-sources (never hidden #tab-chats or body).
        page.locator("#tab-todos").focus()
        page.keyboard.press("ArrowUp")
        active = page.evaluate("() => document.activeElement?.id || ''")
        expect(active == "tab-sources", f"ArrowUp from #tab-todos focused {active!r}, want 'tab-sources'")
        page.keyboard.press("ArrowDown")
        active = page.evaluate("() => document.activeElement?.id || ''")
        expect(active == "tab-todos", f"ArrowDown from #tab-sources focused {active!r}, want 'tab-todos'")

    _open_settings(env, page)
    page.wait_for_selector("#backup-target-seg button", state="visible", timeout=WAIT)
    if env.phone:
        cols = page.evaluate("() => getComputedStyle(document.getElementById('backup-target-seg')).gridTemplateColumns")
        expect(len(cols.split()) == 2, f"phone #backup-target-seg expected 2 columns, got {cols!r}")

    # ArrowRight on #backup-target-seg advances selection and focus from local -> s3.
    first_target = page.locator("#backup-target-seg [data-backup-target='local']")
    first_target.focus()
    page.keyboard.press("ArrowRight")
    checked = page.evaluate(
        """() => {
            const s3 = document.querySelector("#backup-target-seg [data-backup-target='s3']");
            return {
                active: document.activeElement?.dataset?.backupTarget || '',
                s3Checked: s3?.getAttribute('aria-checked'),
            };
        }"""
    )
    expect(checked["active"] == "s3" and checked["s3Checked"] == "true", f"backup target arrow nav failed: {checked}")

    # ArrowRight on #backup-schedule-seg advances selection and focus from off -> daily.
    first_sched = page.locator("#backup-schedule-seg [data-backup-sched='off']")
    first_sched.focus()
    page.keyboard.press("ArrowRight")
    sched_state = page.evaluate(
        """() => {
            const daily = document.querySelector("#backup-schedule-seg [data-backup-sched='daily']");
            return {
                active: document.activeElement?.dataset?.backupSched || '',
                dailyChecked: daily?.getAttribute('aria-checked'),
            };
        }"""
    )
    expect(
        sched_state["active"] == "daily" and sched_state["dailyChecked"] == "true",
        f"backup sched arrow nav failed: {sched_state}",
    )


def test_audit777_modals_labels_and_drawer_errors(env) -> None:
    """Scheduled drawer traps focus with aria-modal + #app inert, shows inline alert on error, and restores focus."""
    page = env.open()
    # Verify hidden file inputs have tabindex=-1 + aria-label and document inputs have explicit <label>.
    a11y = page.evaluate(
        """() => ({
            attachTab: document.getElementById('attach-input')?.getAttribute('tabindex'),
            attachAria: document.getElementById('attach-input')?.getAttribute('aria-label') || '',
            docFileTab: document.getElementById('doc-file-input')?.getAttribute('tabindex'),
            docFileAria: document.getElementById('doc-file-input')?.getAttribute('aria-label') || '',
            docChatLbl: Boolean(document.querySelector('label[for="doc-chat-input"]')),
            docReorgLbl: Boolean(document.querySelector('label[for="doc-reorg-input"]')),
            signinCmd: document.querySelector('#signin code')?.textContent || '',
            drawerModal: document.getElementById('sched-drawer')?.getAttribute('aria-modal'),
        })"""
    )
    expect(a11y["attachTab"] == "-1" and bool(a11y["attachAria"]), f"#attach-input a11y: {a11y}")
    expect(a11y["docFileTab"] == "-1" and bool(a11y["docFileAria"]), f"#doc-file-input a11y: {a11y}")
    expect(a11y["docChatLbl"] and a11y["docReorgLbl"], f"missing document input labels: {a11y}")
    expect(a11y["signinCmd"] == "tona app url", f"signin CLI command mismatch: {a11y['signinCmd']!r}")
    expect(a11y["drawerModal"] == "true", f"#sched-drawer missing aria-modal=true: {a11y}")

    _open_scheduled(env, page)

    # Notification popover Escape restores focus to #btn-sched-notif.
    page.click("#btn-sched-notif")
    page.wait_for_selector("#sched-notif-pop:not([hidden])", timeout=WAIT)
    page.keyboard.press("Escape")
    wait_until(lambda: page.locator("#sched-notif-pop").is_hidden(), "notif popover closes on Escape")
    expect(
        page.evaluate("() => document.activeElement?.id") == "btn-sched-notif",
        "Escape restores focus to #btn-sched-notif",
    )

    # Open #sched-drawer: #app becomes inert and focus moves inside drawer.
    page.click("#btn-sched-new")
    page.wait_for_selector("#sched-drawer:not([hidden])", timeout=WAIT)
    drawer_state = page.evaluate(
        """() => ({
            appInert: Boolean(document.getElementById('app')?.inert),
            inDrawer: document.getElementById('sched-drawer')?.contains(document.activeElement),
        })"""
    )
    expect(drawer_state["appInert"] and drawer_state["inDrawer"], f"drawer open state: {drawer_state}")

    # Inject a failure on POST /api/scheduled to verify inline role=alert error inside the drawer.
    def _fail_create(route) -> None:
        if route.request.method == "POST":
            route.fulfill(
                status=500, content_type="application/json", body='{"error":"disk_full","message":"disk full"}'
            )
        else:
            route.continue_()

    page.route("**/api/scheduled", _fail_create)
    page.fill("#sched-add-title", "Quarterly tax")
    page.fill("#sched-add-when", "tomorrow 9:00")
    wait_until(lambda: page.locator("#sched-add-submit").is_enabled(), "submit enables after parse")
    page.click("#sched-add-submit")
    page.wait_for_selector("#sched-drawer-error:not([hidden])", timeout=WAIT)
    expect("disk full" in page.inner_text("#sched-drawer-error"), "inline drawer error shows server message")
    page.unroute("**/api/scheduled", _fail_create)

    # Closing drawer clears #app.inert and restores focus to #btn-sched-new.
    page.keyboard.press("Escape")
    wait_until(lambda: page.locator("#sched-drawer").is_hidden(), "drawer closes on Escape")
    closed = page.evaluate(
        """() => ({
            appInert: Boolean(document.getElementById('app')?.inert),
            active: document.activeElement?.id || '',
        })"""
    )
    expect(not closed["appInert"] and closed["active"] == "btn-sched-new", f"drawer close state: {closed}")
    assert_wcag_contrast(page, f"audit777-scheduled-{env.tag}")


def test_audit777_streaming_canvas_and_graph_perf(env) -> None:
    """Verify O(N) streaming prefix/open-fence append, lazy mobile Canvas sheet, and spatial grid overlap resolution."""
    page = env.open()

    # 1. Lazy mobile Canvas sheet: #cv-widgets-sheet must stay empty while #canvas-sheet is closed.
    env.to_list(page)
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    sheet_closed_count = page.locator("#cv-widgets-sheet .widget").count()
    expect(sheet_closed_count == 0, f"#cv-widgets-sheet should stay empty when closed, got {sheet_closed_count}")
    if env.phone:
        page.click("#canvas-open")
        page.wait_for_selector("#canvas-sheet[open]", timeout=WAIT)
        wait_until(lambda: page.locator("#cv-widgets-sheet .widget").count() > 0, "sheet populates lazily on open")
        expect(
            page.locator("#cv-widgets .widget").count() == 0, "hidden desktop #cv-widgets clears while sheet is open"
        )
        page.click("#canvas-sheet [data-close]")
        wait_until(lambda: page.locator("#cv-widgets-sheet .widget").count() == 0, "sheet clears on close")
    else:
        wait_until(lambda: page.locator("#cv-widgets .widget").count() > 0, "desktop canvas has widgets")

    # 2. Streaming prefix & open code fence fast path + spatial grid overlap solver via live ES module import.
    perf_res = page.evaluate(
        """async () => {
            const sb = await import('/js/stream-buffer.js');
            const gl = await import('/js/graph-layout.js');

            // splitCompletedMarkdownPrefix from non-zero startIdx matches full prefix behavior.
            const sample = 'Para one.\\n\\n```js\\nconst a = 1;\\n\\nconst b = 2;\\n```\\n\\nPara two.\\n\\nTail';
            const firstBreak = sb.splitCompletedMarkdownPrefix(sample, 0);
            const secondBreak = sb.splitCompletedMarkdownPrefix(sample, 11);
            const fenceTail = sb.parseOpenFenceTail('Intro\\n\\n```python\\ndef f():\\n    return 1');
            const closedTail = sb.parseOpenFenceTail('```python\\nx = 1\\n```\\n');

            // Spatial grid overlap resolution on 160 overlapping entities.
            const entities = Array.from({ length: 160 }, (_, i) => ({
                id: 'e' + i, name: 'Entity ' + i, kind: 'topic', source_count: 1,
            }));
            const edges = Array.from({ length: 40 }, (_, i) => ({
                from_id: 'e0', to_id: 'e' + (i + 1), label: 'rel',
            }));
            const t0 = performance.now();
            const layout = gl.computeEntityLayout(entities, edges);
            const dtMs = performance.now() - t0;

            return {
                firstBreak,
                secondBreak,
                fenceLang: fenceTail?.lang || '',
                fenceCode: fenceTail?.codeText || '',
                closedNull: closedTail === null,
                placedCount: layout.pos.size,
                dtMs,
            };
        }"""
    )
    expect(perf_res["firstBreak"] == perf_res["secondBreak"], f"prefix split mismatch: {perf_res}")
    expect(perf_res["fenceLang"] == "python" and "return 1" in perf_res["fenceCode"], f"open fence parse: {perf_res}")
    expect(perf_res["closedNull"], f"closed fence should return null: {perf_res}")
    expect(perf_res["placedCount"] == 160 and perf_res["dtMs"] < 500, f"spatial graph layout: {perf_res}")


AUDIT_777 = [
    test_audit777_keyboard_tabs_and_backup_radios,
    test_audit777_modals_labels_and_drawer_errors,
    test_audit777_streaming_canvas_and_graph_perf,
]
