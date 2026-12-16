// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package web

import "testing"

func TestAuditA33PairedControlsAndErrorPaths(t *testing.T) {
	assertEmbeddedFileSnippets(t, []fileSnippetCheck{
		{file: "index.html", snippets: []string{
			`<button id="todo-phone-plan" data-desktop-only`,
			`<button id="doc-act-upload-ver" data-desktop-only`,
			`<button id="note-mark-undo" data-desktop-only`,
		}},
		{file: "js/todos.js", snippets: []string{"async openPlan() {\n    if (isPaired()) return;"}},
		{file: "js/documents-versions.js", snippets: []string{`canDrop: () => Boolean(this.doc) && !isPaired()`}},
		{file: "js/web-approval.js", snippets: []string{`btn.dataset.desktopOnly = "";`}},
		{file: "js/chat.js", snippets: []string{`this.notice(t("chat.model_missing_paired"))`}},
		{file: "js/canvas.js", snippets: []string{`reloadOnConflict(() => api.updateChart(`, `this.editing = this.widgets.find((x) => x.id === this.editing?.id) || this.editing;`}},
		{file: "js/scheduled-edit.js", snippets: []string{`this.showError(err?.message`, `$("sched-edit-save").disabled = !this.whenOk;`}},
		{file: "js/documents.js", snippets: []string{"out.failures.push("}},
		{file: "js/backup.js", snippets: []string{`backupErrorText(err, "backup.err_create")`, `lastBackupText(cfg, when)`}},
	})
}
