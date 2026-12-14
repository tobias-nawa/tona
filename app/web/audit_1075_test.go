// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package web

import "testing"

func TestAudit1075ChatCalcTodosGuards(t *testing.T) {
	checks := []fileSnippetCheck{
		{
			file: "js/chat.js",
			snippets: []string{
				"dropUnsentUserNode(state, removeNode = true)",
				"if (hadAnswer && this.activeChatId === id) this.messageCount = Math.max(0, this.messageCount - 1);",
				"this.dropUnsentUserNode(state, false);",
				"this.dropUnsentUserNode(state);",
			},
		},
		{
			file:     "js/scheduler-card.js",
			snippets: []string{"chat.dropUnsentUserNode(state);"},
		},
		{
			file: "js/calc-eval.js",
			snippets: []string{
				"const UNARY_FUNCS = Object.assign(Object.create(null), {",
				"if (Object.hasOwn(UNARY_FUNCS, name)) {",
			},
		},
		{
			file: "js/todos-detail.js",
			snippets: []string{
				"export function todoChatHistory(entries)",
				"export async function streamTodoAsk(run, signal, entry, coalescer)",
				`if (name === "error") {`,
				"entry.error = true;",
			},
		},
		{
			file: "js/todos.js",
			snippets: []string{
				"const history = todoChatHistory(this.listChats);",
				"await streamTodoAsk((onEv) => todosApi.askList(body, ac.signal, onEv), ac.signal, entry, coalescer);",
			},
		},
	}
	assertEmbeddedFileSnippets(t, checks)
}

func TestAudit1075NavCanvasI18nGuards(t *testing.T) {
	checks := []fileSnippetCheck{
		{
			file: "js/main.js",
			snippets: []string{
				"function cancelPendingOpenChat()",
				"cancelPendingOpenChat();",
				"if (!isReload) {",
			},
		},
		{
			file: "js/canvas.js",
			snippets: []string{
				"this.reloadSeq = 0;",
				"this.historySeq = 0;",
				"const seq = ++this.reloadSeq;",
				"if (seq !== this.reloadSeq || chatId !== this.chat) return;",
				"const seq = ++this.historySeq;",
				"if (seq !== this.historySeq || chatId !== this.chat) return;",
				"versionRow(chatId, w, v, current)",
				"await api.restore(chatId, w.id, v.id);",
			},
		},
		{
			file: "js/scheduled.js",
			snippets: []string{
				"this.refreshSeq = 0;",
				"const seq = ++this.refreshSeq;",
				"if (seq !== this.refreshSeq) return;",
			},
		},
		{
			file: "js/batch-jobs.js",
			snippets: []string{
				"this.refreshSeq = 0;",
				"const seq = ++this.refreshSeq;",
				"if (seq !== this.refreshSeq) {",
			},
		},
		{
			file: "js/notes-chat.js",
			snippets: []string{
				`document.querySelectorAll("[data-i18n-prompt], [data-prompt]")`,
				"b.dataset.i18nPrompt ? t(b.dataset.i18nPrompt) : b.dataset.prompt",
			},
		},
		{
			file: "index.html",
			snippets: []string{
				`data-i18n-prompt="notes.prompt_summarize_text"`,
				`data-i18n-prompt="notes.prompt_related_text"`,
				`data-i18n-prompt="notes.prompt_checklist_text"`,
				`data-i18n-prompt="notes.prompt_rename_text"`,
			},
		},
	}
	assertEmbeddedFileSnippets(t, checks)
}

func TestI18nCheckTagAttrsRequiresDataPromptLocalization(t *testing.T) {
	unwired := parseTagAttrs(` class="textlink" type="button" data-prompt="Summarize this page."`)
	errs := unwiredTagAttrErrors("button", unwired)
	if len(errs) != 1 {
		t.Fatalf("expected 1 unwired data-prompt error, got %v", errs)
	}
	wired := parseTagAttrs(` class="textlink" type="button" data-prompt="Summarize this page." data-i18n-prompt="notes.prompt_summarize_text"`)
	if got := unwiredTagAttrErrors("button", wired); len(got) != 0 {
		t.Fatalf("expected wired data-prompt to pass, got %v", got)
	}
}
