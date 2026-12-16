// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package web

import (
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestAuditA31WebUIPairedBrowserAndUXSnippets(t *testing.T) {
	checks := []fileSnippetCheck{
		{
			file: "js/engine.js",
			snippets: []string{
				`if (err?.status === 403 || err?.code === "desktop_only")`,
				`this.desktopOnly = true;`,
			},
		},
		{
			file: "js/devices.js",
			snippets: []string{
				`info = await api.devicesInfo();`,
				`if (info?.paired_device)`,
				`const listRes = await api.devices();`,
				`if (err?.status === 403 || err?.code === "desktop_only")`,
			},
		},
		{
			file: "js/main.js",
			snippets: []string{
				`pairedDevice = Boolean(devInfo?.paired_device);`,
				`docs.notice(err?.message || t("error.load_chats"));`,
			},
		},
		{
			file: "js/todos.js",
			snippets: []string{
				`async refresh({ keepNotice = false } = {})`,
				`this.detail.dropPendingSubtasks(id);`,
				`await this.refresh({ keepNotice: true });`,
			},
		},
		{
			file: "js/documents-detail.js",
			snippets: []string{
				`this.editing = sameDoc && this.editing;`,
				`this.fillEditForm(this.doc);`,
				`this.renderEditFormNotes(d);`,
			},
		},
		{
			file: "js/model-card.js",
			snippets: []string{
				`async startPreview({ preserveStatus = false } = {})`,
				`this.startPreview({ preserveStatus: true });`,
			},
		},
		{
			file: "js/audio-dictate.js",
			snippets: []string{
				`onLocaleChange(() => this.paintAvailability());`,
				`this.button.title = t("audio.mic_unavailable");`,
			},
		},
	}
	assertEmbeddedFileSnippets(t, checks)
}

const auditA31NodeScript = `
import { pathToFileURL } from "node:url";

const makeEl = (tag) => {
  const listeners = new Map();
  const classes = new Set();
  const attrs = new Map();
  const el = {
    tagName: tag.toUpperCase(),
    className: "",
    textContent: "",
    value: "",
    title: "",
    hidden: false,
    disabled: false,
    isConnected: true,
    dataset: {},
    children: [],
    style: {},
    classList: {
      add(...xs) { xs.forEach((x) => classes.add(x)); },
      remove(...xs) { xs.forEach((x) => classes.delete(x)); },
      contains(x) { return classes.has(x); },
      toggle(x, on) { if (on === undefined ? !classes.has(x) : on) classes.add(x); else classes.delete(x); },
    },
    setAttribute(k, v) { attrs.set(k, v); },
    getAttribute(k) { return attrs.get(k); },
    removeAttribute(k) { attrs.delete(k); },
    append(...xs) { this.children.push(...xs); },
    prepend(...xs) { this.children.unshift(...xs); },
    replaceChildren(...xs) { this.children = [...xs]; },
    addEventListener(ev, fn) { listeners.set(ev, fn); },
    focus() {},
    scrollIntoView() {},
    querySelectorAll() { return []; },
    querySelector() { return null; },
    closest(sel) { return this._closest?.(sel) || null; },
    click() { return listeners.get("click")?.({ stopPropagation() {}, preventDefault() {} }); },
  };
  return el;
};

const dom = new Map();
const getEl = (id) => {
  if (!dom.has(id)) dom.set(id, makeEl("div"));
  return dom.get(id);
};
const pairedSection = makeEl("div");
getEl("devices-list")._closest = (sel) => (sel === ".devices-paired-section" ? pairedSection : null);
getEl("rail-status").hidden = true;

let scheduledTimers = 0;
const origSetTimeout = globalThis.setTimeout;
globalThis.setTimeout = (fn, ms) => {
  scheduledTimers++;
  return origSetTimeout(fn, ms);
};

globalThis.document = {
  documentElement: { lang: "en" },
  visibilityState: "visible",
  createElement: (tag) => makeEl(tag),
  createElementNS: (_ns, tag) => makeEl(tag),
  createTextNode: (t) => ({ nodeType: 3, textContent: t }),
  getElementById: (id) => getEl(id),
  querySelectorAll: () => [],
  addEventListener() {},
  activeElement: null,
};
globalThis.window = { addEventListener() {}, location: { protocol: "http:", search: "" } };
globalThis.localStorage = { getItem() { return null; }, setItem() {} };

const { api, docsApi, modelsApi, todosApi } = await import(pathToFileURL(process.argv[1]).href);
const { EngineControl } = await import(pathToFileURL(process.argv[2]).href);
const { DevicesPanel } = await import(pathToFileURL(process.argv[3]).href);
const { Todos } = await import(pathToFileURL(process.argv[4]).href);
const { DocumentsDetail } = await import(pathToFileURL(process.argv[5]).href);
const { buildModelCard } = await import(pathToFileURL(process.argv[6]).href);
const { DictationController } = await import(pathToFileURL(process.argv[7]).href);
const { initI18n } = await import(pathToFileURL(process.argv[8]).href);

// D5-2a: EngineControl on 403 desktop_only keeps rail-status hidden and stops polling.
api.status = async () => {
  const err = new Error("Desktop only");
  err.status = 403;
  err.code = "desktop_only";
  throw err;
};
const timersBefore = scheduledTimers;
const eng = new EngineControl(() => {});
await eng.refresh();
if (eng.engineDown || eng.seenStatus || !getEl("rail-status").hidden || scheduledTimers !== timersBefore) {
  console.error("D5-2 engine failed:", { down: eng.engineDown, seen: eng.seenStatus, hidden: getEl("rail-status").hidden, timers: scheduledTimers - timersBefore });
  process.exit(1);
}

// D5-2b: DevicesPanel loads devicesInfo independently and hides desktop-only sections without error on 403.
api.devicesInfo = async () => ({ lan_enabled: true, https: true, base_url: "https://tona.local", active_sessions: 2, paired_device: false });
api.devices = async () => {
  const err = new Error("Desktop only");
  err.status = 403;
  err.code = "desktop_only";
  throw err;
};
const devPanel = new DevicesPanel();
await devPanel.load();
if (!getEl("devices-error").hidden || getEl("devices-base-url").textContent !== "https://tona.local" || !getEl("devices-qr-btn").hidden || !pairedSection.hidden) {
  console.error("D5-2 devices failed:", { errHidden: getEl("devices-error").hidden, url: getEl("devices-base-url").textContent, qrHidden: getEl("devices-qr-btn").hidden, pairedHidden: pairedSection.hidden });
  process.exit(1);
}

// D5-3: Failed Todo subtask PATCH preserves notice, clears optimistic subtask state, and reverts detail.
const serverTodo = { id: "t1", title: "Buy milk", done: false, subtasks: [{ text: "Step 1", done: false }] };
todosApi.list = async () => ({ todos: [structuredClone(serverTodo)], counts: { today: 1, upcoming: 0, all: 1, completed: 0 }, lists: [] });
todosApi.update = async () => {
  const err = new Error("Conflict updating todo");
  err.status = 409;
  throw err;
};
const todos = new Todos({});
await todos.show();
todos.selectTodo("t1");
await todos.detail.toggleSubtask(0);
if (getEl("todo-notice").hidden || !getEl("todo-notice").textContent.includes("Conflict")) {
  console.error("D5-3 lost error notice:", getEl("todo-notice").textContent);
  process.exit(1);
}
if (todos.detail.current.subtasks[0].done !== false) {
  console.error("D5-3 did not revert optimistic subtask:", todos.detail.current.subtasks);
  process.exit(1);
}

// D5-5: DocumentsDetail preserves unsaved form edits across toggleScope, setDocument(sameDoc), and locale change.
const docA = { id: "d1", title: "Original Title", sender: "ACME", doc_date: "2026-01-01", amount: "10", deadline: "", tags: [], scope: "shared", version: 1, pages: [] };
docsApi.setScope = async () => ({ document: { ...docA, scope: "local" } });
const detail = new DocumentsDetail({
  getFolders: () => [], onMove() {}, onChanged() {}, onOpenDoc() {}, onDeleted() {}, onBack() {}, onNotice() {}, onChatRender() {},
});
detail.setDocument(docA, [{ id: "v1" }]);
detail.startEdit("doc-f-title");
getEl("doc-f-title").value = "Unsaved Draft Title";
await detail.toggleScope();
detail.setDocument({ ...docA, scope: "local" }, [{ id: "v1" }]);
if (!detail.editing || getEl("doc-f-title").value !== "Unsaved Draft Title") {
  console.error("D5-5 wiped unsaved document edit:", { editing: detail.editing, val: getEl("doc-f-title").value });
  process.exit(1);
}
// Switching to a different document resets editing.
detail.setDocument({ ...docA, id: "d2", title: "Other" }, [{ id: "v1" }]);
if (detail.editing) {
  console.error("D5-5 did not exit editing on document switch");
  process.exit(1);
}

// D5-6a: Model card preserves licence_first warning when startPreview({ preserveStatus: true }) runs.
modelsApi.preview = async () => ({});
modelsApi.job = async () => ({ job: { id: "m1", state: "needs_confirm" } });
modelsApi.install = async () => {
  const err = new Error("Accept licence before downloading.");
  err.code = "licence_first";
  throw err;
};
const card = buildModelCard({ model: { id: "m1", name: "TestModel", size_gb: 2 } });
const statusEl = card.children.find((c) => c.className.includes("mc-status"));
const btnsEl = card.children.find((c) => c.className === "mc-btns");
const dlBtn = btnsEl.children[0];
await dlBtn.click();
if (statusEl.hidden || !statusEl.textContent.includes("Accept licence")) {
  console.error("D5-6a model card cleared licence warning:", { hidden: statusEl.hidden, text: statusEl.textContent });
  process.exit(1);
}

// D5-6b: DictationController avoids raw key pre-initI18n and updates tooltip via onLocaleChange.
const micBtn = makeEl("button");
micBtn.title = "Dictate";
new DictationController({ button: micBtn, bar: makeEl("div"), statusEl: makeEl("span"), stopBtn: makeEl("button"), cancelBtn: makeEl("button"), target: makeEl("textarea"), onError() {} });
if (micBtn.title === "audio.mic_unavailable") {
  console.error("D5-6b set raw i18n key before initI18n");
  process.exit(1);
}
api.i18n = async () => ({ locale: "en", locales: [{ code: "en", name: "English", nativeName: "English" }], onboarded: true, needs_onboarding: false, strings: { "audio.mic_unavailable": "Microphone requires HTTPS" } });
await initI18n();
if (micBtn.title !== "Microphone requires HTTPS") {
  console.error("D5-6b did not localize unavailable tooltip on locale load:", micBtn.title);
  process.exit(1);
}

console.log("ok");
process.exit(0);
`

func TestAuditA31WebUIBehaviorsInNode(t *testing.T) {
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
		node, "--input-type=module", "-e", auditA31NodeScript,
		absPath("js/api.js"),
		absPath("js/engine.js"),
		absPath("js/devices.js"),
		absPath("js/todos.js"),
		absPath("js/documents-detail.js"),
		absPath("js/model-card.js"),
		absPath("js/audio-dictate.js"),
		absPath("js/i18n.js"),
	)
	out, err := cmd.CombinedOutput()
	if err != nil || !strings.Contains(string(out), "ok") {
		t.Fatalf("node behavioral test failed: err=%v out=%s", err, string(out))
	}
}
