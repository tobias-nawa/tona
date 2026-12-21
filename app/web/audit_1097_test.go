// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package web

import "testing"

func TestAudit1097WebUIStateAndRoutingGuards(t *testing.T) {
	checks := []fileSnippetCheck{
		{
			file: "js/main.js",
			snippets: []string{
				"const [chat, canvasState] = await Promise.all([api.chat(id, ac.signal), canvas.fetch(id, ac.signal)]);",
				"canvas.apply(id, displayTitle(chat.title), canvasState);",
				"router.screenFor(\"notes\")",
				"router.screenFor(\"documents\")",
				"router.screenFor(\"sources\")",
				"router.isNavCurrent(seq)",
			},
		},
		{
			file: "js/canvas.js",
			snippets: []string{
				"async fetch(chat, signal)",
				"apply(chat, title, state = null)",
			},
		},
		{
			file: "js/api.js",
			snippets: []string{
				`chatReset: (page = "") => json("POST", "/api/notes/chat/reset", page ? { page } : {}),`,
				`list: (chat, signal) => json("GET", cv(chat), undefined, signal),`,
			},
		},
		{
			file: "js/notes-chat.js",
			snippets: []string{
				`await api.chatReset(this.cb.page?.() || "");`,
			},
		},
		{
			file: "js/chat.js",
			snippets: []string{
				"state.errored = true;",
				"if (keepCard || errored || this.activeChatId !== id || !this.queue.hasItems()) return;",
			},
		},
		{
			file: "js/notes-history.js",
			snippets: []string{
				"const seq = ++this.reqSeq;",
				"const startPath = this.pagePath;",
				"if (seq !== this.reqSeq || this.pagePath !== startPath) {",
			},
		},
		{
			file: "js/router.js",
			snippets: []string{
				"this.navSeq = 0;",
				"isNavCurrent(seq)",
				"setScreen(name, expectedSection = \"\")",
				"screenFor(section)",
			},
		},
		{
			file: "js/graph.js",
			snippets: []string{
				"this.clearSelection();",
				"inspector.hidden = true;",
			},
		},
		{
			file: "js/todos-detail.js",
			snippets: []string{
				"function finishAbortedTodoAsk(st, entry, coalescer)",
				`entry.a = tr("notes.chat_stopped");`,
			},
		},
	}
	assertEmbeddedFileSnippets(t, checks)
}
