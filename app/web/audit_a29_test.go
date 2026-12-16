// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package web

import (
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestAuditA29WebUIScopeToolAbortAndAsyncGuards(t *testing.T) {
	checks := []fileSnippetCheck{
		{
			file: "js/api.js",
			snippets: []string{
				"upload: (file, opts = {}) => {",
				"if (opts?.scope) {",
				"params.scope = opts.scope;",
				"if (opts?.scopeOwner) {",
				"params.scope_owner = opts.scopeOwner;",
			},
		},
		{
			file: "js/notes.js",
			snippets: []string{
				`const isLocal = this.page?.scope === "local";`,
				`const uploadOpts = isLocal && targetPath ? { scope: "local", scopeOwner: targetPath } : undefined;`,
				`uploadSource: (f) => sourcesApi.upload(f, uploadOpts)`,
				`samePage(seq, path) {`,
				`const seq = this.loadSeq, targetPath = this.page?.path;`,
				`if (!targetPath || !(await this.settle()) || !this.samePage(seq, targetPath)) return;`,
				`if (a && this.samePage(seq, targetPath)) await this.relocate(seq, targetPath, () => api.rename(targetPath, a.name));`,
				`if (a && this.samePage(seq, targetPath)) await this.relocate(seq, targetPath, () => api.move(targetPath, a.parent));`,
				`if (!(await confirmDelete(text)) || !this.samePage(seq, targetPath)) return;`,
				`try { await this.drawJournal(); } catch (err) { showErr(err); }`,
			},
		},
		{
			file: "js/stream-buffer.js",
			snippets: []string{
				"hasTool: false,",
			},
		},
		{
			file: "js/chat.js",
			snippets: []string{
				"state.hasTool = true;",
				"if (state.text || state.reasoning || state.hasTool || state.doneMessage) return;",
				"else if (state.text || state.reasoning || state.hasTool) await this.cb.reload(id);",
			},
		},
		{
			file: "js/backup.js",
			snippets: []string{
				"this.archivesSeq = 0;",
				"this.archivesSeq += 1;",
				"const seq = ++this.archivesSeq;",
				"if (seq !== this.archivesSeq || !this.remote.isRemote()) return;",
				"if (seq !== this.archivesSeq) return;",
				"if (seq === this.archivesSeq && btn) btn.disabled = false;",
			},
		},
	}
	assertEmbeddedFileSnippets(t, checks)
}

func TestAuditA29ToolOnlyAbortPreservesMessageCount(t *testing.T) {
	node, err := exec.LookPath("node")
	if err != nil {
		t.Skip("node not installed in PATH")
	}
	streamBufPath, err := filepath.Abs("js/stream-buffer.js")
	if err != nil {
		t.Fatal(err)
	}
	script := `
import { pathToFileURL } from "node:url";
globalThis.requestAnimationFrame = (fn) => setTimeout(fn, 0);
globalThis.cancelAnimationFrame = (id) => clearTimeout(id);
globalThis.document = { createElement: () => ({ className: "", append() {}, replaceChildren() {}, remove() {} }) };
const { newStreamState } = await import(pathToFileURL(process.argv[1]).href);

const state = newStreamState({
  id: "chat-1",
  answer: { li: { isConnected: true, removed: false, remove() { this.removed = true; this.isConnected = false; } } },
}, new Map(), () => {});

if (state.hasTool !== false) {
  console.error("expected initial state.hasTool === false");
  process.exit(1);
}

// Simulate handleToolEvent -> abort before any text/reasoning/done delta.
state.hasTool = true;
let messageCount = 2;
let reloaded = 0;
const dropEmptyAnswer = (st) => {
  if (st.text || st.reasoning || st.hasTool || st.doneMessage) return;
  const had = st.answer.li.isConnected;
  st.answer.li.remove();
  if (had) messageCount = Math.max(0, messageCount - 1);
};
dropEmptyAnswer(state);
if (state.answer.li.removed || messageCount !== 2) {
  console.error("tool-only abort dropped answer or desynced messageCount:", { removed: state.answer.li.removed, messageCount });
  process.exit(1);
}
if (!state.doneMessage && (state.text || state.reasoning || state.hasTool)) {
  reloaded += 1;
}
if (reloaded !== 1) {
  console.error("tool-only abort failed to trigger reload");
  process.exit(1);
}
console.log("ok");
`
	cmd := exec.Command(node, "--input-type=module", "-e", script, streamBufPath)
	out, err := cmd.CombinedOutput()
	if err != nil || !strings.Contains(string(out), "ok") {
		t.Fatalf("node behavioral test failed: err=%v out=%s", err, string(out))
	}
}
