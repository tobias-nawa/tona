// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package web

import "testing"

func TestAuditA32WebUIPairedAndConflictSnippets(t *testing.T) {
	assertEmbeddedFileSnippets(t, []fileSnippetCheck{
		{file: "js/composer-models.js", snippets: []string{`const { job } = await modelsApi.list();`}},
		{file: "js/main.js", snippets: []string{
			`document.documentElement.dataset.paired = "true"`,
			"engine:ready\", () => {\n    if (view.noticeKind === \"engine\") view.notice(\"\");\n    models.refresh();",
		}},
		{file: "js/i18n.js", snippets: []string{`PAIRED_LOCALE_KEY`, `export async function persistLocale(patch)`}},
		{file: "js/notes-chat.js", snippets: []string{`if (isPaired()) {`}},
		{file: "js/sources.js", snippets: []string{`if (!btn || isPaired()) {`}},
		{file: "js/scope.js", snippets: []string{`btn.dataset.desktopOnly = "";`}},
		{file: "js/canvas.js", snippets: []string{
			`fireClockOnce(api, this.chat, w,`,
			`editReloading(api, this.chat, w, () => this.reload(), { content, rev: w.rev })`,
		}},
		{file: "js/canvas-edit.js", snippets: []string{`if (err?.status !== 409) throw err;`, `return permanent ? "permanent"`}},
		{file: "js/canvas-clock-fmt.js", snippets: []string{`if (res === "permanent")`}},
		{file: "js/chat.js", snippets: []string{
			"this.dropUnsentUserNode(state);\n      this.restoreIfEmpty(state.promptContent, state.promptAttachments);\n    }\n    showFailure(this, state, err);",
		}},
		{file: "js/audio-transcript.js", snippets: []string{`if (err?.status !== 409) throw err;`}},
		{file: "shell.css", snippets: []string{`:root[data-paired="true"] [data-desktop-only]`}},
		{file: "index.html", snippets: []string{
			`<button id="note-ask" data-desktop-only`,
			`<div class="settings-group" id="set-sec-backup" data-desktop-only`,
			`<button id="todo-plan-open" data-desktop-only`,
			`<button id="doc-reorg-btn" data-desktop-only`,
			`<div class="src-auto" data-desktop-only`,
		}},
	})
}
