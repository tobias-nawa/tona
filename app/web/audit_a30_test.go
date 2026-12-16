// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package web

import (
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestAuditA30WebUIScopeDeferredUploadAndRecoverySnippets(t *testing.T) {
	checks := []fileSnippetCheck{
		{
			file: "js/api.js",
			snippets: []string{
				`create: (parent, name, text, scope = "") =>`,
				`json("POST", "/api/notes/pages", scope ? { parent, name, text, scope } : { parent, name, text }),`,
			},
		},
		{
			file: "js/chat-actions.js",
			snippets: []string{
				`const isLocal = Boolean(btn.closest("li.msg")?.classList.contains("is-local")) || scope === "local";`,
				`const ok = await onSaveNote(text, { local: isLocal });`,
				`const isLocal = Boolean(b.closest("li.msg")?.classList.contains("is-local")) || scope === "local";`,
				`const ok = await onSendCanvas(text, { local: isLocal });`,
				`const widgetContent = opts?.local ? { text: content, local: true } : { text: content };`,
				`const scope = opts?.local ? "local" : "";`,
				`await notesApi.create("", base, content, scope);`,
			},
		},
		{
			file: "js/composer-attach.js",
			snippets: []string{
				`pendingFile: file,`,
				`export async function uploadPendingAttachments(attachments, chatId, upload = sourcesApi.upload)`,
				`const opts = att.scope === "local" && chatId ? { scope: "local", scopeOwner: chatId } : {};`,
			},
		},
		{
			file: "js/scheduler-card.js",
			snippets: []string{
				`chat.restoreUnsent(state.promptContent, state.promptAttachments || [], {});`,
			},
		},
		{
			file: "js/chat.js",
			snippets: []string{
				`wireAttachments = await uploadPendingAttachments(attachments, id);`,
				`const implicitLocal = content.trim() === "" && attachments.length > 0 && attachments.every((a) => a.scope === "local");`,
				`const userScope = implicitLocal ? "local" : "";`,
				`scope: state.userScope || "",`,
				`this.restoreIfEmpty(state.promptContent, state.promptAttachments);`,
			},
		},
		{
			file: "js/chat-summarize.js",
			snippets: []string{
				`view.restoreIfEmpty(pending.content, pending.attachments);`,
			},
		},
		{
			file: "js/todos-detail.js",
			snippets: []string{
				`this.subtaskQueues = new Map();`,
				`queueSubtaskUpdate(next)`,
				`return this.queueSubtaskUpdate(next);`,
			},
		},
	}
	assertEmbeddedFileSnippets(t, checks)
}

const auditA30NodeScript = `
import { pathToFileURL } from "node:url";

const makeEl = (tag) => {
  const listeners = new Map();
  const classes = new Set();
  const el = {
    tagName: tag.toUpperCase(),
    className: "",
    textContent: "",
    value: "",
    hidden: false,
    disabled: false,
    dataset: {},
    children: [],
    style: {},
    classList: {
      add(...xs) { xs.forEach((x) => classes.add(x)); },
      remove(...xs) { xs.forEach((x) => classes.delete(x)); },
      contains(x) { return classes.has(x); },
      toggle(x, on) { if (on === undefined ? !classes.has(x) : on) classes.add(x); else classes.delete(x); },
    },
    setAttribute() {},
    append(...xs) { this.children.push(...xs); },
    replaceChildren(...xs) { this.children = [...xs]; },
    addEventListener(ev, fn) { listeners.set(ev, fn); },
    click() { return listeners.get("click")?.({ stopPropagation() {}, preventDefault() {} }); },
    closest() { return null; },
  };
  return el;
};

const dom = new Map();
for (const id of [
  "todo-detail", "todo-detail-close", "todo-detail-delete", "todo-detail-chk",
  "todo-detail-title", "todo-due-trigger", "todo-due-trigger-text", "todo-due-popover",
  "todo-list-trigger", "todo-list-trigger-text", "todo-list-popover", "todo-origin-wrap",
  "todo-origin-label", "todo-origin-jump", "todo-origin-excerpt", "todo-subtask-list",
  "todo-subtask-form", "todo-subtask-input", "todo-chat-form", "todo-chat-input", "todo-chat-thread",
]) {
  dom.set(id, makeEl("div"));
}
globalThis.document = {
  createElement: (tag) => makeEl(tag),
  createElementNS: (_ns, tag) => makeEl(tag),
  getElementById: (id) => dom.get(id) || makeEl("div"),
  addEventListener() {},
  activeElement: null,
};
globalThis.window = { addEventListener() {}, location: { protocol: "http:" } };
globalThis.localStorage = { getItem() { return null; }, setItem() {} };

const { saveChatNote, sendChatToCanvas } = await import(pathToFileURL(process.argv[1]).href);
const { uploadPendingAttachments } = await import(pathToFileURL(process.argv[2]).href);
const { TodoDetail } = await import(pathToFileURL(process.argv[3]).href);

// D5-01: saveChatNote passes scope="local" when opts.local is true.
const noteCalls = [];
const okNote = await saveChatNote(
  { create: async (...args) => { noteCalls.push(args); } },
  "Secret Title", "Private body", () => {}, () => {}, { local: true },
);
if (!okNote || noteCalls.length !== 1 || noteCalls[0][3] !== "local") {
  console.error("D5-01 failed:", { okNote, noteCalls });
  process.exit(1);
}

// D5-02: sendChatToCanvas preserves local: true on text widget content.
const canvasCalls = [];
const okCanvas = await sendChatToCanvas(
  { add: async (chatId, body) => { canvasCalls.push({ chatId, body }); } },
  async () => "chat-42", "Private insight", () => {}, () => {}, { local: true },
);
if (!okCanvas || canvasCalls.length !== 1 || canvasCalls[0].body.content.local !== true) {
  console.error("D5-02 failed:", { okCanvas, canvasCalls });
  process.exit(1);
}

// D5-03: uploadPendingAttachments uploads local file with { scope: "local", scopeOwner: chatId } and mutates in place so retry never double-uploads.
const uploadCalls = [];
const fileA = { name: "tax.pdf", size: 2048 };
const fileB = { name: "pub.pdf", size: 1024 };
const staged = [
  { name: "tax.pdf", kind: "document", mime: "application/pdf", size: 2048, scope: "local", pendingFile: fileA },
  { name: "pub.pdf", kind: "document", mime: "application/pdf", size: 1024, pendingFile: fileB },
];
let failSecond = true;
const mockUpload = async (file, opts) => {
  uploadCalls.push({ name: file.name, opts });
  if (file === fileB && failSecond) {
    failSecond = false;
    throw new Error("transient");
  }
  return { id: "src-" + file.name, name: file.name, size: file.size };
};
let threw = false;
try {
  await uploadPendingAttachments(staged, "chat-99", mockUpload);
} catch {
  threw = true;
}
if (!threw || staged[0].pendingFile || staged[0].source_id !== "src-tax.pdf" || !staged[1].pendingFile) {
  console.error("D5-03 partial failure state wrong:", { threw, staged });
  process.exit(1);
}
const wire = await uploadPendingAttachments(staged, "chat-99", mockUpload);
if (uploadCalls.length !== 3 || uploadCalls[0].opts.scope !== "local" || uploadCalls[0].opts.scopeOwner !== "chat-99" || wire[0].source_id !== "src-tax.pdf" || wire[1].source_id !== "src-pub.pdf" || wire[0].pendingFile) {
  console.error("D5-03 retry failed:", { uploadCalls, wire });
  process.exit(1);
}

// D5-05: TodoDetail serializes rapid subtask toggles and preserves optimistic state across intermediate refresh renders.
const patches = [];
const resolvers = [];
const detail = new TodoDetail({
  onClose() {}, onDelete() {}, onToggle() {},
  onPatch(id, patch) {
    patches.push({ id, subtasks: patch.subtasks.map((s) => ({ ...s })) });
    return new Promise((res) => resolvers.push(res));
  },
});
detail.render({
  id: "todo-1", title: "Ship", done: false,
  subtasks: [{ text: "Step A", done: false }, { text: "Step B", done: false }],
}, []);
const p1 = detail.toggleSubtask(0);
const p2 = detail.toggleSubtask(1);
dom.get("todo-subtask-input").value = "Step C";
const p3 = detail.addSubtask({ preventDefault() {} });
await Promise.resolve();
await Promise.resolve();

if (patches.length !== 1) {
  console.error("D5-05 expected serialized patches (only 1 in flight), got:", patches.length);
  process.exit(1);
}
// Simulate refresh from patch 1 returning stale [true, false] while patches 2 & 3 are still queued.
detail.render({
  id: "todo-1", title: "Ship", done: false,
  subtasks: [{ text: "Step A", done: true }, { text: "Step B", done: false }],
}, []);
if (detail.current.subtasks.length !== 3 || !detail.current.subtasks[1].done) {
  console.error("D5-05 intermediate render clobbered optimistic subtasks:", detail.current.subtasks);
  process.exit(1);
}
resolvers.shift()();
await p1;
await Promise.resolve();
await Promise.resolve();
if (patches.length !== 2 || !patches[1].subtasks[0].done || !patches[1].subtasks[1].done) {
  console.error("D5-05 second patch did not compose with first:", patches);
  process.exit(1);
}
resolvers.shift()();
await p2;
await Promise.resolve();
await Promise.resolve();
if (patches.length !== 3 || patches[2].subtasks.length !== 3 || patches[2].subtasks[2].text !== "Step C") {
  console.error("D5-05 third patch did not compose with earlier toggles:", patches);
  process.exit(1);
}
resolvers.shift()();
await p3;

console.log("ok");
`

func TestAuditA30WebUIBehaviorsInNode(t *testing.T) {
	node, err := exec.LookPath("node")
	if err != nil {
		t.Skip("node not installed in PATH")
	}
	absPath := func(rel string) string {
		p, err := filepath.Abs(rel)
		if err != nil {
			t.Fatal(err)
		}
		return p
	}
	cmd := exec.Command(
		node, "--input-type=module", "-e", auditA30NodeScript,
		absPath("js/chat-actions.js"),
		absPath("js/composer-attach.js"),
		absPath("js/todos-detail.js"),
	)
	out, err := cmd.CombinedOutput()
	if err != nil || !strings.Contains(string(out), "ok") {
		t.Fatalf("node behavioral test failed: err=%v out=%s", err, string(out))
	}
}
