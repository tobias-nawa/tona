// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package web

import "testing"

func TestAudit1026WebUIAsyncGuards(t *testing.T) {
	checks := []fileSnippetCheck{
		{
			file: "js/chat-summarize.js",
			snippets: []string{
				"const gen = view.switchGen;",
				"if (gen !== view.switchGen || view.activeChatId !== pending.id) return;",
			},
		},
		{
			file: "js/audio-dictate.js",
			snippets: []string{
				"this.seq = 0;",
				"this.abortController = null;",
				"const seq = ++this.seq;",
				"audioApi.transcribe(file, { diarize: false, signal: controller.signal })",
				"if (seq !== this.seq) {",
			},
		},
		{
			file: "js/api.js",
			snippets: []string{
				"async transcribe(file, { language = \"\", diarize = false, signal, onProgress } = {})",
				"return postForm(\"/api/audio/transcriptions\", form, signal);",
			},
		},
		{
			file: "js/api-http.js",
			snippets: []string{
				"export async function postForm(path, form, signal)",
			},
		},
		{
			file: "js/notes.js",
			snippets: []string{
				"if (!this.page) return;",
			},
		},
		{
			file: "js/notes-chat.js",
			snippets: []string{
				"this.resetGen = 0;",
				"const gen = ++this.resetGen;",
				"this.controller?.abort();",
				"this.coalescer.cancel();",
			},
		},
	}
	assertEmbeddedFileSnippets(t, checks)
}
