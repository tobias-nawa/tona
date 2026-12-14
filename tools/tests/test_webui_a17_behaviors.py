# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Behavioral Node ESM tests for Attempt 17 Domain 5 WebUI fixes (#1153)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_webui_behaviors import DOM_SHIM

REPO_ROOT = Path(__file__).resolve().parents[2]
JS_DIR = REPO_ROOT / "app" / "web" / "js"

SHIM_EXT = r"""
globalThis.Option = function Option(text = "", value = "") {
  const opt = globalThis.document.createElement("option");
  opt.textContent = String(text);
  opt.value = String(value);
  return opt;
};
const origProto = Object.getPrototypeOf(globalThis.document.body);
const origReplaceChildren = origProto.replaceChildren;
const SELECT_IDS = new Set(["wgt-source", "wgt-chart-sheet", "wgt-chart-x", "wgt-chart-y", "wgt-type"]);
function makeSelectRealistic(node) {
  let current = node.value || "";
  Object.defineProperty(node, "value", {
    configurable: true,
    get() { return current; },
    set(v) {
      const s = String(v);
      const opts = node.children.filter((c) => c.tagName === "OPTION");
      if (opts.length === 0) { current = s; return; }
      current = opts.some((o) => o.value === s) ? s : "";
    },
  });
  node.replaceChildren = function replaceChildren(...nodes) {
    origReplaceChildren.call(this, ...nodes);
    const opts = this.children.filter((c) => c.tagName === "OPTION");
    current = opts.length > 0 ? opts[0].value : "";
  };
}
for (const id of SELECT_IDS) makeSelectRealistic(globalThis.document.getElementById(id));
globalThis.getComputedStyle = () => ({ display: "block" });
"""

CHARTS_AND_SOURCES_TEST = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;
const el = (id) => globalThis.document.getElementById(id);
const okJson = (data) => ({ ok: true, status: 200, json: async () => data });

const seenUrls = [];
let sourcesByOwner = {};
let sheetsByKey = {};
globalThis.fetch = async (url) => {
  seenUrls.push(String(url));
  const parsed = new URL(String(url), "http://127.0.0.1");
  if (parsed.pathname === "/api/sources") {
    const owner = parsed.searchParams.get("owner") || "";
    return okJson({ sources: sourcesByOwner[owner] || [] });
  }
  const m = parsed.pathname.match(/^\/api\/sources\/(.+)\/sheets$/);
  if (m) {
    const id = decodeURIComponent(m[1]);
    const chatId = parsed.searchParams.get("chat_id") || "";
    const key = `${id}|${chatId}`;
    if (!sheetsByKey[key]) {
      return {
        ok: false, status: 400, statusText: "Bad Request",
        json: async () => ({ error: "bad_spreadsheet", message: `forbidden ${key}` }),
      };
    }
    return okJson(sheetsByKey[key]);
  }
  return okJson({ widgets: [], deleted: [] });
};

const { sourcesApi } = await import(u("api.js"));
const { Canvas } = await import(u("canvas.js"));
const { ChartDialogHelper } = await import(u("canvas-chart-dialog.js"));

// 1a. sourcesApi.list and sourcesApi.sheets forward optional owner and chat_id query params.
sourcesByOwner = {
  "": [{ id: "shared-csv", name: "shared.csv" }],
  "chat-a": [
    { id: "shared-csv", name: "shared.csv" },
    { id: "local-a-csv", name: "private-a.csv" },
    { id: "local-a-img", name: "private-a.png" },
  ],
  "chat-b": [{ id: "local-b-csv", name: "private-b.csv" }],
};
sheetsByKey = {
  "local-a-csv|chat-a": { sheets: [{ name: "Sales", headers: ["Region", "Revenue"] }] },
  "shared-csv|": { sheets: [{ name: "Summary", headers: ["Month", "Total"] }] },
  "shared-csv|chat-a": { sheets: [{ name: "Summary", headers: ["Month", "Total"] }] },
  "doc:doc42|chat-a": { sheets: [{ name: "Q1", headers: ["Dept", "Spend", "Budget"] }] },
};

seenUrls.length = 0;
await sourcesApi.list("q1", "uploaded");
assert.equal(seenUrls.at(-1), "/api/sources?q=q1&kind=uploaded");
await sourcesApi.list("", "", "chat-a");
assert.equal(seenUrls.at(-1), "/api/sources?q=&kind=&owner=chat-a");
await sourcesApi.sheets("local-a-csv", "chat-a");
assert.equal(seenUrls.at(-1), "/api/sources/local-a-csv/sheets?chat_id=chat-a");
await sourcesApi.sheets("shared-csv");
assert.equal(seenUrls.at(-1), "/api/sources/shared-csv/sheets");

// 1b. Canvas passes this.chat as owner for image/audio/transcript and chart pickers, and forwards chat_id on change.
const canvas = new Canvas({});
canvas.apply("chat-a", "Chat A", { widgets: [], deleted: [], err: "" });
el("wgt-type").replaceChildren(new Option("Image", "image"), new Option("Chart", "chart"));
el("wgt-type").value = "image";
await canvas.sources("image");
assert.ok(seenUrls.at(-1).includes("owner=chat-a"), `image sources missed owner: ${seenUrls.at(-1)}`);
const imgOpts = el("wgt-source").children.map((o) => o.value);
assert.ok(imgOpts.includes("local-a-img"), "chat-a local image must be listed");
assert.ok(!imgOpts.includes("local-b-csv"), "other chat local source must not leak");

seenUrls.length = 0;
el("wgt-type").value = "chart";
await canvas.chartHelper.loadSources(null, canvas.chat);
assert.ok(seenUrls.some((u) => u === "/api/sources?q=&kind=&owner=chat-a"), "chart loadSources must pass owner");
const chartOptVals = el("wgt-source").children.map((o) => o.value);
assert.ok(chartOptVals.includes("local-a-csv"), "chat-a local CSV listed");
assert.ok(!chartOptVals.includes("local-b-csv"), "chat-b local CSV excluded");

// Selecting chat-a local CSV triggers sheets fetch with ?chat_id=chat-a.
el("wgt-source").value = "local-a-csv";
el("wgt-source").dispatchEvent({ type: "change" });
await new Promise((r) => setTimeout(r, 10));
assert.ok(
  seenUrls.includes("/api/sources/local-a-csv/sheets?chat_id=chat-a"),
  `source change must forward chat_id, got ${JSON.stringify(seenUrls)}`,
);
assert.equal(el("wgt-chart-sheet").value, "Sales");
assert.equal(el("wgt-chart-x").value, "Region");
assert.equal(el("wgt-chart-y").value, "Revenue");
assert.equal(el("wgt-error").hidden, true);

// 2. Editing a Document-backed (doc:<docID>) chart widget preserves option, loads sheets, and saves cleanly.
const docWidget = {
  id: "w-doc",
  type: "chart",
  title: "Q1 Spend",
  rev: 2,
  content: {
    chart: {
      file: "q1-budget.xlsx",
      spec: { source: "doc:doc42", sheet: "Q1", kind: "line", x: "Dept", y: ["Budget"], agg: "sum", filters: [] },
    },
  },
};
seenUrls.length = 0;
const helper = new ChartDialogHelper();
await helper.loadSources(docWidget, "chat-a");
assert.equal(el("wgt-source").value, "doc:doc42", "doc: source must be added and selected");
const docOpt = el("wgt-source").children.find((o) => o.value === "doc:doc42");
assert.equal(docOpt?.textContent, "q1-budget.xlsx", "doc: option should display chart file label");
assert.ok(
  seenUrls.includes("/api/sources/doc%3Adoc42/sheets?chat_id=chat-a"),
  `doc: chart must load sheets with chat_id, got ${JSON.stringify(seenUrls)}`,
);
assert.equal(el("wgt-chart-sheet").value, "Q1");
assert.equal(el("wgt-chart-x").value, "Dept");
assert.equal(el("wgt-chart-y").value, "Budget");
const editedSpec = helper.readSpec(docWidget);
assert.deepEqual(editedSpec, {
  source: "doc:doc42",
  sheet: "Q1",
  kind: "line",
  x: "Dept",
  y: ["Budget"],
  agg: "sum",
  filters: [],
});

// Fallback in readSpec when sheet/x/y selects are still empty for the same source.
el("wgt-chart-sheet").replaceChildren();
el("wgt-chart-x").replaceChildren();
el("wgt-chart-y").replaceChildren();
const fallbackSpec = helper.readSpec(docWidget);
assert.equal(fallbackSpec.source, "doc:doc42");
assert.equal(fallbackSpec.sheet, "Q1");
assert.equal(fallbackSpec.x, "Dept");
assert.deepEqual(fallbackSpec.y, ["Budget"]);

// Switching to a different source must NOT reuse stale sheet/x/y from the previous widget.
el("wgt-source").value = "shared-csv";
const switchedSpec = helper.readSpec(docWidget);
assert.equal(switchedSpec.source, "shared-csv");
assert.equal(switchedSpec.sheet, "");
assert.equal(switchedSpec.x, "");
assert.equal(switchedSpec.y, undefined);

console.log("OK");
"""

BATCH_TODOS_PHONE_TEST = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;
const el = (id) => globalThis.document.getElementById(id);
const okJson = (data) => ({ ok: true, status: 200, json: async () => data });

const todoPosts = [];
let batchShouldFail = false;
globalThis.fetch = async (url, init) => {
  const s = String(url);
  if (s.includes("/api/batch-jobs/preview") || (s === "/api/batch-jobs" && init?.method === "POST")) {
    if (batchShouldFail) {
      return {
        ok: false, status: 400, statusText: "Bad Request",
        json: async () => ({ error: "bad_folder", message: "Folder not found" }),
      };
    }
    return okJson({ sampled_count: 1, total_matched: 1, estimated_seconds: 2, samples: [] });
  }
  if (s === "/api/batch-jobs") {
    return okJson({ jobs: [] });
  }
  if (s === "/api/todos" && init?.method === "POST") {
    const body = JSON.parse(init.body);
    todoPosts.push(body);
    return okJson({ id: `t-${todoPosts.length}`, title: body.raw, list_name: body.list_name || "" });
  }
  if (s.startsWith("/api/todos")) {
    return okJson({ todos: [], counts: { today: 0, upcoming: 0, all: 0, completed: 0 }, lists: [] });
  }
  return okJson({});
};

const { BatchJobs } = await import(u("batch-jobs.js"));
const { wireScheduledDrawer } = await import(u("scheduled-notify.js"));
const { Todos, parseQuickAddTokens } = await import(u("todos.js"));
const { createRouter } = await import(u("router.js"));
const { ShellChrome } = await import(u("shell.js"));

// 3. Batch drawer errors go to #sched-drawer-error, never #bj-notice, and clear on mode switch and drawer close.
const batch = new BatchJobs({});
el("bj-notice").hidden = true;
el("sched-drawer-error").hidden = true;
el("bj-folder").value = "";

await batch.runPreview();
assert.equal(el("sched-drawer-error").hidden, false, "empty preview folder writes to #sched-drawer-error");
assert.ok(el("sched-drawer-error").textContent.length > 0);
assert.equal(el("bj-notice").hidden, true, "#bj-notice stays hidden for drawer preview validation");

batch.setMode("reminders");
assert.equal(el("sched-drawer-error").hidden, true, "setMode clears #sched-drawer-error");
assert.equal(el("sched-drawer-error").textContent, "");

batch.setMode("batch");
batchShouldFail = true;
el("bj-folder").value = "/missing/dir";
await batch.runPreview();
assert.equal(el("sched-drawer-error").hidden, false, "preview API error writes to #sched-drawer-error");
assert.equal(el("sched-drawer-error").textContent, "Folder not found");
assert.equal(el("bj-notice").hidden, true, "#bj-notice stays hidden for preview API error");

el("bj-folder").value = "";
await batch.startJob();
assert.equal(el("sched-drawer-error").hidden, false, "empty startJob folder writes to #sched-drawer-error");
assert.equal(el("bj-notice").hidden, true, "#bj-notice stays hidden for startJob validation");

el("bj-folder").value = "/missing/dir";
await batch.startJob();
assert.equal(el("sched-drawer-error").hidden, false, "startJob API error writes to #sched-drawer-error");
assert.equal(el("sched-drawer-error").textContent, "Folder not found");
assert.equal(el("bj-notice").hidden, true, "#bj-notice stays hidden for startJob API error");

const drawer = wireScheduledDrawer({ onOpen: () => {} });
el("sched-drawer").hidden = false;
drawer.close();
assert.equal(el("sched-drawer-error").hidden, true, "drawer.close clears #sched-drawer-error");
assert.equal(el("sched-drawer-error").textContent, "");

// Outside-drawer refresh errors still use #bj-notice.
const origFetch = globalThis.fetch;
globalThis.fetch = async () => ({
  ok: false, status: 500, statusText: "Err", json: async () => ({ message: "Queue load failed" }),
});
await batch.refresh();
assert.equal(el("bj-notice").hidden, false, "outside-drawer refresh error writes to #bj-notice");
assert.equal(el("bj-notice").textContent, "Queue load failed");
globalThis.fetch = origFetch;

// 4. Todos quick-add from Today preserves all 14 English and German weekdays without adding due_bucket: "today".
const todos = new Todos({});
todos.view = "today";
const weekdays = [
  "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
  "montag", "dienstag", "mittwoch", "donnerstag", "freitag", "samstag", "sonntag",
  "Friday", "MONTAG",
];
for (const wd of weekdays) {
  const raw = `Call Alex ${wd}`;
  assert.equal(parseQuickAddTokens(raw).hasDue, true, `parseQuickAddTokens missed ${wd}`);
  el("todo-quick-add-input").value = raw;
  todos.updateQuickHint();
  assert.equal(el("todo-quick-add-hint").hidden, false);
  todoPosts.length = 0;
  await todos.submitQuickAdd({ preventDefault() {} });
  assert.equal(todoPosts.length, 1);
  assert.equal(todoPosts[0].due_bucket, undefined, `${wd} must not set due_bucket=today`);
}

// Plain task without date token in Today view DOES set due_bucket: "today".
todoPosts.length = 0;
el("todo-quick-add-input").value = "Buy oat milk";
await todos.submitQuickAdd({ preventDefault() {} });
assert.equal(todoPosts[0].due_bucket, "today");

// Hashtag matching a weekday name is stripped as list tag (like Go ParseQuickAdd), so Today still applies.
todoPosts.length = 0;
el("todo-quick-add-input").value = "Buy oat milk #friday";
await todos.submitQuickAdd({ preventDefault() {} });
assert.equal(todoPosts[0].due_bucket, "today");

// 5. Phone #back syncs data-section, tab aria-selected, and stops batchJobs polling.
const appEl = el("app");
appEl.dataset.section = "scheduled";
appEl.dataset.screen = "scheduled";
for (const name of ["chats", "todos", "notes", "documents", "sources"]) {
  el(`tab-${name}`).setAttribute("aria-selected", String(name === "notes"));
}
batch.setPaneVisible(true);
assert.ok(batch.pollTimer !== null, "batch polling started");

const router = createRouter({
  onBeforeTab: () => batch.setPaneVisible(false),
  onAfterSection: () => shell.syncRail(),
});
router.register("chats", () => router.pickTab("chats"));
const shell = new ShellChrome({
  onOpenScheduled: () => {},
  onOpenSettings: () => {},
  onPhoneMenu: () => router.navigate({ section: "chats" }),
  onOpenCanvasSheet: () => {},
});
shell.wire();
el("back").click();
assert.equal(appEl.dataset.section, "chats");
assert.equal(appEl.dataset.screen, "list");
assert.equal(el("tab-chats").getAttribute("aria-selected"), "true");
assert.equal(el("tab-notes").getAttribute("aria-selected"), "false");
assert.equal(batch.pollTimer, null, "#back must stop batchJobs polling");

console.log("OK");
"""


def _run_node(script: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed in PATH")
    proc = subprocess.run(
        [node, "--input-type=module", "-e", DOM_SHIM + "\n" + SHIM_EXT + "\n" + script, str(JS_DIR)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node behavioral test failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_canvas_local_sources_and_doc_chart_edit() -> None:
    _run_node(CHARTS_AND_SOURCES_TEST)


def test_batch_drawer_errors_todos_weekdays_and_phone_back() -> None:
    _run_node(BATCH_TODOS_PHONE_TEST)


def test_main_phone_menu_routes_to_chats_and_cancels_pending_open() -> None:
    src = (JS_DIR / "main.js").read_text(encoding="utf-8")
    m = re.search(r"onPhoneMenu:\s*\(\)\s*=>\s*\{([^\n]+)\},", src)
    assert m, "onPhoneMenu callback missing from main.js"
    body = m.group(1)
    assert "cancelPendingOpenChat()" in body, "onPhoneMenu must cancel pending chat switch"
    assert 'nav({ section: "chats" })' in body, "onPhoneMenu must navigate to chats via router"
