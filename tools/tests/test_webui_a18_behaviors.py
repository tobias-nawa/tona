# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Behavioral Node ESM tests for Attempt 18 Domain 5 WebUI fixes (#1175)."""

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
const origMatches = origProto._matches;
origProto._matches = function _matches(sel) {
  if (sel === "dialog[open]") {
    return this.tagName === "DIALOG" && Boolean(this.open);
  }
  return origMatches.call(this, sel);
};
origProto.select = function select() {};
origProto.scrollIntoView = function scrollIntoView() {};

const docListeners = new Map();
globalThis.document.addEventListener = function addEventListener(ev, fn) {
  if (!docListeners.has(ev)) docListeners.set(ev, []);
  docListeners.get(ev).push(fn);
};
globalThis.document.dispatchEvent = function dispatchEvent(ev) {
  for (const fn of docListeners.get(ev.type) || []) fn(ev);
};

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

ODS_AND_FALLBACK_CHART_TEST = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;
const el = (id) => globalThis.document.getElementById(id);
const okJson = (data) => ({ ok: true, status: 200, json: async () => data });

const seenUrls = [];
let listedSources = [];
const sheetsBySource = {
  "src-ods": { sheets: [{ name: "Budget", headers: ["Team", "Cost"] }] },
  "src-ods-upper": { sheets: [{ name: "Forecast", headers: ["Quarter", "Spend"] }] },
  "src-legacy": { sheets: [{ name: "LegacySheet", headers: ["Item", "Total"] }] },
  "src-deleted": { sheets: [{ name: "Archive", headers: ["Year", "Amount"] }] },
};
globalThis.fetch = async (url) => {
  seenUrls.push(String(url));
  const parsed = new URL(String(url), "http://127.0.0.1");
  if (parsed.pathname === "/api/sources") {
    return okJson({ sources: listedSources });
  }
  const m = parsed.pathname.match(/^\/api\/sources\/(.+)\/sheets$/);
  if (m) {
    const id = decodeURIComponent(m[1]);
    return okJson(sheetsBySource[id] || { sheets: [] });
  }
  return okJson({});
};

const { ChartDialogHelper } = await import(u("canvas-chart-dialog.js"));
const helper = new ChartDialogHelper();
el("wgt-type").replaceChildren(new Option("Chart", "chart"));
el("wgt-type").value = "chart";

// 1a. .ods and .ODS spreadsheets appear in the chart source picker alongside csv/xlsx; non-sheets stay out.
listedSources = [
  { id: "src-ods", name: "budget.ods" },
  { id: "src-ods-upper", name: "Q2-PLAN.ODS" },
  { id: "src-csv", name: "sales.csv" },
  { id: "src-pdf", name: "notes.pdf" },
];
await helper.loadSources(null, "chat-1");
const vals = el("wgt-source").children.map((o) => o.value);
assert.ok(vals.includes("src-ods"), ".ods source must be listed in chart picker");
assert.ok(vals.includes("src-ods-upper"), ".ODS uppercase source must be listed in chart picker");
assert.ok(vals.includes("src-csv"), ".csv source remains listed");
assert.ok(!vals.includes("src-pdf"), "non-spreadsheet .pdf must remain excluded");

// Selecting .ods source loads its sheets and populates sheet/x/y selects.
el("wgt-source").value = "src-ods";
el("wgt-source").dispatchEvent({ type: "change" });
await new Promise((r) => setTimeout(r, 10));
assert.equal(el("wgt-chart-sheet").value, "Budget");
assert.equal(el("wgt-chart-x").value, "Team");
assert.equal(el("wgt-chart-y").value, "Cost");

// 1b. Editing a chart whose non-doc source is not in the filtered list preserves a fallback option and Sheet/X/Y.
listedSources = [
  { id: "src-csv", name: "sales.csv" },
  { id: "src-legacy", name: "custom-data.dat" },
];
const unmatchedWidget = {
  id: "w-legacy",
  type: "chart",
  title: "Legacy Chart",
  content: {
    chart: {
      file: "custom-data.dat",
      spec: { source: "src-legacy", sheet: "LegacySheet", kind: "bar", x: "Item", y: ["Total"], agg: "sum" },
    },
  },
};
await helper.loadSources(unmatchedWidget, "chat-1");
assert.equal(el("wgt-source").value, "src-legacy", "fallback option must keep non-doc source selected");
const legacyOpt = el("wgt-source").children.find((o) => o.value === "src-legacy");
assert.equal(legacyOpt?.textContent, "custom-data.dat");
assert.equal(el("wgt-chart-sheet").value, "LegacySheet");
assert.equal(el("wgt-chart-x").value, "Item");
assert.equal(el("wgt-chart-y").value, "Total");

// 1c. Editing a chart whose source is completely missing from sources still preserves fallback option and selects.
const missingWidget = {
  id: "w-missing",
  type: "chart",
  title: "Archived Chart",
  content: {
    chart: {
      file: "archived.ods",
      spec: { source: "src-deleted", sheet: "Archive", kind: "line", x: "Year", y: ["Amount"], agg: "sum" },
    },
  },
};
await helper.loadSources(missingWidget, "chat-1");
assert.equal(el("wgt-source").value, "src-deleted", "missing non-doc source must remain selectable");
const missingOpt = el("wgt-source").children.find((o) => o.value === "src-deleted");
assert.equal(missingOpt?.textContent, "archived.ods");
assert.equal(el("wgt-chart-sheet").value, "Archive");
assert.equal(el("wgt-chart-x").value, "Year");
assert.equal(el("wgt-chart-y").value, "Amount");

console.log("OK");
"""

SEARCH_MODAL_GUARD_TEST = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;
const el = (id) => globalThis.document.getElementById(id);

const { isModalActive, setModalActive } = await import(u("dialogs.js"));
const { Search } = await import(u("search.js"));

let opens = 0;
let closes = 0;
const appEl = el("app");
appEl.dataset.section = "chats";
appEl.inert = false;

const search = new Search(() => {}, {
  onOpenView: () => {
    opens += 1;
    appEl.dataset.section = "search";
  },
  onCloseView: () => {
    closes += 1;
    appEl.dataset.section = "chats";
  },
});

const fireKey = (opts) => {
  const ev = {
    type: "keydown",
    key: "",
    ctrlKey: false,
    metaKey: false,
    defaultPrevented: false,
    preventDefault() { this.defaultPrevented = true; },
    ...opts,
  };
  globalThis.document.dispatchEvent(ev);
  return ev;
};

// Baseline: no modal active -> Ctrl+K opens search, Escape closes search.
assert.equal(isModalActive(), false);
let ev = fireKey({ key: "k", ctrlKey: true });
assert.equal(ev.defaultPrevented, true);
assert.equal(opens, 1);
assert.equal(search.active, true);

ev = fireKey({ key: "Escape" });
assert.equal(ev.defaultPrevented, true);
assert.equal(closes, 1);
assert.equal(search.active, false);

// Guard 1: open <dialog> blocks Ctrl+K and Escape.
const dlg = globalThis.document.createElement("dialog");
dlg.open = true;
globalThis.document.body.append(dlg);
assert.equal(isModalActive(), true);

ev = fireKey({ key: "k", ctrlKey: true });
assert.equal(ev.defaultPrevented, false);
assert.equal(opens, 1, "dialog[open] must block Ctrl+K");
ev = fireKey({ key: "k", metaKey: true });
assert.equal(ev.defaultPrevented, false);
assert.equal(opens, 1, "dialog[open] must block Cmd+K");

search.active = true;
appEl.dataset.section = "search";
ev = fireKey({ key: "Escape" });
assert.equal(ev.defaultPrevented, false);
assert.equal(closes, 1, "dialog[open] must block Escape close");
dlg.open = false;
dlg.remove();
assert.equal(isModalActive(), false);

// Guard 2: setModalActive (non-dialog overlay like doc-viewer or sched-drawer) blocks Ctrl+K and Escape.
search.active = false;
appEl.dataset.section = "chats";
setModalActive("doc-viewer", true);
assert.equal(isModalActive(), true);
ev = fireKey({ key: "k", ctrlKey: true });
assert.equal(ev.defaultPrevented, false);
assert.equal(opens, 1, "activeModals must block Ctrl+K");

search.active = true;
appEl.dataset.section = "search";
ev = fireKey({ key: "Escape" });
assert.equal(ev.defaultPrevented, false);
assert.equal(closes, 1, "activeModals must block Escape close");
setModalActive("doc-viewer", false);
assert.equal(isModalActive(), false);

// Guard 3: #app.inert alone blocks Ctrl+K and Escape.
search.active = false;
appEl.dataset.section = "chats";
appEl.inert = true;
assert.equal(isModalActive(), true);
ev = fireKey({ key: "k", metaKey: true });
assert.equal(ev.defaultPrevented, false);
assert.equal(opens, 1, "#app.inert must block Cmd+K");

search.active = true;
appEl.dataset.section = "search";
ev = fireKey({ key: "Escape" });
assert.equal(ev.defaultPrevented, false);
assert.equal(closes, 1, "#app.inert must block Escape close");
const viewEv = { key: "Escape", defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } };
search.keys(viewEv);
assert.equal(viewEv.defaultPrevented, false);
assert.equal(closes, 1, "#app.inert must also block view-level keys() Escape close");
appEl.inert = false;
assert.equal(isModalActive(), false);

// Guard 4: already defaultPrevented events are ignored.
search.active = false;
appEl.dataset.section = "chats";
ev = fireKey({ key: "k", ctrlKey: true, defaultPrevented: true });
assert.equal(opens, 1, "defaultPrevented must block Ctrl+K");

search.active = true;
appEl.dataset.section = "search";
ev = fireKey({ key: "Escape", defaultPrevented: true });
assert.equal(closes, 1, "defaultPrevented must block Escape");

console.log("OK");
"""

MODEL_CARD_DETACH_TEST = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;
const okJson = (data) => ({ ok: true, status: 200, json: async () => data });

const waitFor = async (cond, msg, ms = 5000) => {
  for (const end = Date.now() + ms; Date.now() < end; await new Promise((r) => setTimeout(r, 10))) {
    if (cond()) return;
  }
  assert.fail(`timed out waiting for: ${msg}`);
};

let jobCalls = 0, previewCalls = 0, holdJob = false, holdJobResolve = null, jobState = "running";
globalThis.fetch = async (url, init) => {
  const s = String(url);
  const method = (init?.method || "GET").toUpperCase();
  if (s === "/api/models/install" && method === "POST") {
    previewCalls += 1;
    return okJson({ ok: true });
  }
  if (s === "/api/models/install" && method === "GET") {
    jobCalls += 1;
    if (holdJob) await new Promise((resolve) => { holdJobResolve = resolve; });
    return okJson({ job: { id: "qwen-test", state: jobState, line: "Working..." } });
  }
  return okJson({});
};

const { buildModelCard } = await import(u("model-card.js"));

// 3a. Connected card polls; detaching it (chat switch) stops polling immediately.
let installedCount = 0;
const card = buildModelCard({
  model: { id: "qwen-test", name: "Qwen Test", size_gb: 4.2 },
  task: "coding",
  onInstalled: () => { installedCount += 1; },
});
globalThis.document.body.append(card);

await waitFor(() => jobCalls >= 2, "connected card polls /api/models/install at least twice");
assert.equal(previewCalls, 1);

card.remove();
const callsAfterDetach = jobCalls;
await new Promise((r) => setTimeout(r, 450));
assert.equal(jobCalls, callsAfterDetach, `detached card kept polling: ${jobCalls - callsAfterDetach} extra`);

// 3b. Card detached while /api/models/job is in flight must not call onInstalled or schedule another poll.
jobCalls = 0;
jobState = "ok";
holdJob = true;
holdJobResolve = null;
const card2 = buildModelCard({
  model: { id: "qwen-test", name: "Qwen Test", size_gb: 4.2 },
  onInstalled: () => { installedCount += 1; },
});
globalThis.document.body.append(card2);
await waitFor(() => holdJobResolve !== null, "in-flight job request started");
assert.equal(jobCalls, 1, "in-flight job request started");
card2.remove();
const release = holdJobResolve;
holdJob = false;
holdJobResolve = null;
release();
await new Promise((r) => setTimeout(r, 250));
assert.equal(installedCount, 0, "detached card must not fire onInstalled after in-flight job resolves");
assert.equal(jobCalls, 1, "detached card must not poll again after in-flight job resolves");

// 3c. Card detached before preview resolves never schedules a job poll.
jobCalls = 0;
jobState = "running";
const card3 = buildModelCard({ model: { id: "qwen-test", name: "Qwen Test", size_gb: 4.2 } });
// Deliberately never attached (or removed before preview resolves).
await new Promise((r) => setTimeout(r, 250));
assert.equal(jobCalls, 0, "unattached card must not issue any /api/models/job polls");

console.log("OK");
"""

DOC_VERSION_HIGHLIGHT_TEST = r"""
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;
const el = (id) => globalThis.document.getElementById(id);

const { DocumentsDetail } = await import(u("documents-detail.js"));

const detail = new DocumentsDetail({
  getFolders: () => [],
  onMove: () => {},
  onChanged: () => {},
  onOpenDoc: () => {},
  onDeleted: () => {},
  onBack: () => {},
  onNotice: () => {},
  onChatRender: () => {},
});

const doc = {
  id: "doc-helios",
  title: "Helios Manual",
  orig_name: "helios.txt",
  sender: "Helios",
  doc_date: "2026-05-01",
  amount: "",
  deadline: "",
  tags: [],
  version: 2,
  version_count: 2,
  pages: [{ n: 1, text: "Current v2 manual by Helios: 500 operating hours." }],
};
const fileVersions = [
  {
    version_num: 2,
    is_current: true,
    orig_name: "helios.txt",
    pages: [{ n: 1, text: "Current v2 manual by Helios: 500 operating hours." }],
  },
  {
    version_num: 1,
    is_current: false,
    orig_name: "helios.txt",
    pages: [{ n: 1, text: "Historical v1 manual by Helios: 400 operating hours." }],
  },
];

const collectText = (node) => {
  if (!node) return "";
  if (node.tagName === "#TEXT") return node.textContent || "";
  if (node.children.length === 0) return node.textContent || "";
  return node.children.map(collectText).join("");
};

detail.setDocument(doc, [{ version: 2 }, { version: 1 }], null, fileVersions);
assert.ok(collectText(el("doc-pages")).includes("500 operating hours"), "latest v2 text shown initially");

// Switch to historical v1.
detail.versionUI.selectVersion(fileVersions[1]);
assert.ok(collectText(el("doc-pages")).includes("400 operating hours"), "historical v1 text shown");
assert.ok(!collectText(el("doc-pages")).includes("500 operating hours"), "v2 text replaced by v1");

// Enter metadata edit mode and focus/blur a field (triggers setHighlight("Helios") then setHighlight("")).
detail.startEdit("doc-f-sender");
el("doc-f-sender").dispatchEvent({ type: "focus" });
const focusedText = collectText(el("doc-pages"));
assert.ok(focusedText.includes("400 operating hours"), "focus highlight must preserve historical v1 text");
assert.ok(!focusedText.includes("500 operating hours"), "focus highlight must not revert to v2 text");
const marks = [];
const findMarks = (n) => {
  if (n.tagName === "MARK") marks.push(n.textContent);
  for (const c of n.children) findMarks(c);
};
findMarks(el("doc-pages"));
assert.deepEqual(marks, ["Helios"], "historical v1 page text must highlight focused metadata field");

el("doc-f-sender").dispatchEvent({ type: "blur" });
const blurredText = collectText(el("doc-pages"));
assert.ok(blurredText.includes("400 operating hours"), "blur clear highlight must keep historical v1 text");
assert.ok(!blurredText.includes("500 operating hours"), "blur clear highlight must not revert to v2 text");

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


def test_ods_charts_and_fallback_source_option() -> None:
    _run_node(ODS_AND_FALLBACK_CHART_TEST)


def test_search_shortcuts_respect_active_modals() -> None:
    _run_node(SEARCH_MODAL_GUARD_TEST)


def test_detached_model_card_stops_polling() -> None:
    _run_node(MODEL_CARD_DETACH_TEST)


def test_document_highlight_preserves_historical_version() -> None:
    _run_node(DOC_VERSION_HIGHLIGHT_TEST)
