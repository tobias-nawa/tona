# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Behavioral Node ESM tests for Attempt 20 Domain 5 WebUI fixes (#1209)."""

import shutil
import subprocess
from pathlib import Path

import pytest
from test_webui_a18_behaviors import SHIM_EXT
from test_webui_behaviors import DOM_SHIM

REPO_ROOT = Path(__file__).resolve().parents[2]
JS_DIR = REPO_ROOT / "app" / "web" / "js"

JS_HELPERS = r"""
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;
const el = (id) => globalThis.document.getElementById(id);
const okJson = (data) => ({ ok: true, status: 200, json: async () => data });
const errJson = (status, message) => ({ ok: false, status, json: async () => ({ error: "err", message }) });

const nodeProto = Object.getPrototypeOf(globalThis.document.body);
const prevMatches = nodeProto._matches;
nodeProto._matches = function _matches(sel) {
  if (/^[a-z]+$/i.test(sel)) return this.tagName === sel.toUpperCase();
  if (sel === "[data-backup-target]") return Boolean(this.dataset.backupTarget);
  if (sel === "[data-backup-sched]") return Boolean(this.dataset.backupSched);
  if (sel === "[data-doc-view]") return Boolean(this.dataset.docView);
  if (sel.startsWith("[data-page=")) {
    const val = sel.slice("[data-page=".length, -1).replace(/^"|"$/g, "");
    return String(this.dataset.page) === val;
  }
  return prevMatches.call(this, sel);
};
nodeProto.play = function play() {
  this.playCount = (this.playCount || 0) + 1;
  return Promise.resolve();
};
Object.defineProperty(nodeProto, "options", {
  configurable: true,
  get() { return this.children.filter((c) => c.tagName === "OPTION"); },
});

function makeBrowserImg(node) {
  node.complete = false;
  node.naturalWidth = 0;
  node.loadStarts = 0;
  const origRemoveAttr = node.removeAttribute.bind(node);
  node.removeAttribute = function removeAttribute(k) {
    origRemoveAttr(k);
    if (k === "src") {
      node.complete = false;
      node.naturalWidth = 0;
    }
  };
  Object.defineProperty(node, "src", {
    configurable: true,
    get() { return node.getAttribute("src") || ""; },
    set(v) {
      const next = String(v);
      const prev = node.getAttribute("src");
      if (prev === next && node.complete) return;
      node.setAttribute("src", next);
      node.complete = false;
      node.naturalWidth = 0;
      node.loadStarts += 1;
    },
  });
  return node;
}

function settleImgLoad(img, width = 800) {
  img.complete = true;
  img.naturalWidth = width;
  img.onload?.();
}

function settleImgError(img) {
  img.complete = true;
  img.naturalWidth = 0;
  img.onerror?.();
}
"""

DOC_VIEWER_SETTLED_IMG_TEST = r"""
const { DocumentsViewer } = await import(u("documents-viewer.js"));

const vwImg = makeBrowserImg(el("doc-vw-img"));
const prevImg = makeBrowserImg(el("doc-preview-img"));
el("doc-viewer-modal").hidden = true;

const pdfDoc = {
  id: "doc-pdf-1", title: "Annual Report", orig_name: "report.pdf", file_ext: "pdf",
  folder: "finance", has_preview: true, state: "ready", version_count: 1, page_count: 2,
  pages: [
    { n: 1, text: "Page one summary text" },
    { n: 2, text: "Page two appendix text" },
  ],
};

const viewer = new DocumentsViewer({ onNotice: () => {} });

// 1a. Open -> load -> close clears loadKey and src -> reopen reloads cleanly without getting stuck loading.
viewer.open(pdfDoc, 1);
assert.equal(el("doc-vw-loading").hidden, false);
assert.equal(vwImg.loadStarts, 1);
settleImgLoad(vwImg, 1024);
assert.equal(el("doc-vw-loading").hidden, true);

viewer.close();
assert.equal(vwImg.dataset.loadKey, "");
assert.equal(vwImg.getAttribute("src"), null);

viewer.open(pdfDoc, 1);
assert.equal(vwImg.loadStarts, 2, "reopening after close must initiate a fresh image load");
assert.equal(el("doc-vw-loading").hidden, false);
settleImgLoad(vwImg, 1024);
assert.equal(el("doc-vw-loading").hidden, true);

// 1b. Re-rendering while open with an already-loaded identical src hides #doc-vw-loading immediately.
viewer.renderViewer();
assert.equal(vwImg.loadStarts, 2, "settled identical src must not reassign src and hang");
assert.equal(el("doc-vw-loading").hidden, true);
assert.equal(el("doc-vw-img-wrap").hidden, false);
assert.equal(el("doc-vw-reader").hidden, true);

// 1c. Re-rendering while open after a failed raster load triggers reader fallback immediately.
viewer.stepPage(1);
assert.equal(vwImg.loadStarts, 3);
settleImgError(vwImg);
assert.equal(el("doc-vw-loading").hidden, true);
assert.equal(el("doc-vw-reader").hidden, false);
assert.equal(el("doc-vw-img-wrap").hidden, true);

viewer.renderViewer();
assert.equal(vwImg.loadStarts, 3);
assert.equal(el("doc-vw-loading").hidden, true);
assert.equal(el("doc-vw-reader").hidden, false);
assert.equal(el("doc-vw-img-wrap").hidden, true);

// 1d. Document Preview re-render after failed preview immediately keeps paper fallback visible.
viewer.renderPreview(pdfDoc);
assert.equal(prevImg.loadStarts, 1);
settleImgError(prevImg);
assert.equal(el("doc-preview-img-wrap").hidden, true);
assert.equal(el("doc-preview-paper").hidden, false);

viewer.renderPreview(pdfDoc);
assert.equal(prevImg.loadStarts, 1);
assert.equal(el("doc-preview-img-wrap").hidden, true);
assert.equal(el("doc-preview-paper").hidden, false);

// 1e. Document Preview re-render after successful load keeps raster preview visible.
const imgDoc = { ...pdfDoc, id: "doc-img-2", orig_name: "scan.png", file_ext: "png" };
viewer.renderPreview(imgDoc);
assert.equal(prevImg.loadStarts, 2);
settleImgLoad(prevImg, 600);
assert.equal(el("doc-preview-img-wrap").hidden, false);
assert.equal(el("doc-preview-paper").hidden, true);

viewer.renderPreview(imgDoc);
assert.equal(prevImg.loadStarts, 2);
assert.equal(el("doc-preview-img-wrap").hidden, false);
assert.equal(el("doc-preview-paper").hidden, true);
console.log("OK");
"""

CANVAS_PHONE_JUMP_TEST = r"""
const timers = [];
globalThis.setTimeout = (fn, ms) => { timers.push({ fn, ms }); return timers.length; };
let phoneViewport = true;
globalThis.window.matchMedia = (q) => ({
  matches: q === "(max-width: 760px)" ? phoneViewport : q === "(prefers-reduced-motion: reduce)",
  addEventListener() {},
});

const desktopPane = globalThis.document.createElement("aside");
desktopPane.className = "canvas";
globalThis.document.body.append(desktopPane);
desktopPane.append(el("cv-widgets"));

const sheet = el("canvas-sheet");
sheet.tagName = "DIALOG";
sheet.open = false;
let showModalCalls = 0;
sheet.showModal = function showModal() { showModalCalls += 1; this.open = true; };
sheet.append(el("cv-widgets-sheet"));

const { Canvas } = await import(u("canvas.js"));
let desktopOpenCalls = 0;
const canvas = new Canvas({ onOpen: () => { desktopOpenCalls += 1; } });
canvas.apply("chat-audio", "Call recording", {
  widgets: [
    { id: "w-aud", type: "audio", title: "Call audio", rev: 1, content: { source: "rec-1", caption: "" } },
    {
      id: "w-tr", type: "transcript", title: "Transcript", rev: 1,
      content: {
        source: "rec-1",
        lines: [
          { t: 10, who: "A", text: "Intro" },
          { t: 42, who: "B", text: "Budget numbers" },
          { t: 90, who: "A", text: "Next steps" },
        ],
      },
    },
  ],
  deleted: [],
});

// Before jump on phone: desktop pane held the hidden widgets, sheet is closed and empty.
assert.equal(sheet.open, false);
assert.equal(desktopPane.querySelectorAll("audio").length, 1);
assert.equal(sheet.querySelectorAll("audio").length, 0);

// 2a. Phone jump opens #canvas-sheet, draws widgets into sheet, plays sheet audio, highlights sheet row.
canvas.jump(45, "rec-1");
assert.equal(sheet.open, true, "phone jump must open #canvas-sheet");
assert.equal(showModalCalls, 1);
assert.equal(desktopOpenCalls, 0, "phone jump must not toggle desktop canvas pane");
assert.equal(desktopPane.querySelectorAll("audio").length, 0, "hidden desktop audio must be cleared");

const sheetAudio = sheet.querySelectorAll("audio")[0];
assert.ok(sheetAudio, "sheet must render audio widget before querying");
assert.equal(sheetAudio.currentTime, 45);
assert.equal(sheetAudio.playCount, 1);
const sheetRows = sheet.querySelectorAll(".ln");
assert.equal(sheetRows.length, 3);
assert.equal(sheetRows[1].classList.contains("hit"), true, "42s transcript line must be highlighted");
assert.equal(sheetRows[0].classList.contains("hit"), false);

// 2b. Subsequent jump while sheet is already open reuses sheet without calling showModal again.
canvas.jump(95, "rec-1");
assert.equal(showModalCalls, 1);
assert.equal(sheetAudio.currentTime, 95);
assert.equal(sheetAudio.playCount, 2);
assert.equal(sheetRows[2].classList.contains("hit"), true);

// 2c. Desktop jump still opens desktop pane via cb.onOpen and controls .canvas audio/transcript.
sheet.close();
phoneViewport = false;
assert.equal(desktopPane.querySelectorAll("audio").length, 1);
canvas.jump(12, "rec-1");
assert.equal(sheet.open, false);
assert.equal(desktopOpenCalls, 1);
const deskAudio = desktopPane.querySelectorAll("audio")[0];
assert.equal(deskAudio.currentTime, 12);
assert.equal(deskAudio.playCount, 1);
assert.equal(desktopPane.querySelectorAll(".ln")[0].classList.contains("hit"), true);
assert.equal(timers.length, 3);
assert.equal(timers[0].ms, 2500);
timers[2].fn();
assert.equal(desktopPane.querySelectorAll(".ln")[0].classList.contains("hit"), false);
console.log("OK");
"""

BACKUP_TOGGLE_AND_STALE_LIST_TEST = r"""
const savedPayloads = [];
let archivesMode = "fail";
let serverCfg = {
  target_type: "local", enabled: true, schedule: "daily", hour: 3, target_dir: "/backups",
  keep_count: 7, encrypt_enabled: false, has_passphrase: false,
  backups: [{ filename: "local-1.zip", modified_at: "2026-06-01T03:00:00Z", size: 2048, encrypted: false }],
};
globalThis.fetch = async (url, init) => {
  const s = String(url);
  if (s === "/api/backup/config" && (!init?.method || init.method === "GET")) {
    return okJson(serverCfg);
  }
  if (s === "/api/backup/config" && init?.method === "PATCH") {
    const body = JSON.parse(init.body);
    savedPayloads.push(body);
    serverCfg = { ...serverCfg, ...body, backups: body.target_type === "local" ? serverCfg.backups : [] };
    return okJson(serverCfg);
  }
  if (s === "/api/backup/archives") {
    if (archivesMode === "fail") return errJson(502, "remote unreachable");
    return okJson({
      target_type: serverCfg.target_type,
      archives: [
        { filename: "remote-s3.tona-backup", modified_at: "2026-06-02T03:00:00Z", size: 4096, encrypted: true },
      ],
    });
  }
  return okJson({});
};

const targetSeg = el("backup-target-seg");
const targetBtns = {};
for (const kind of ["local", "s3", "webdav", "sftp"]) {
  const btn = globalThis.document.createElement("button");
  btn.dataset.backupTarget = kind;
  targetSeg.append(btn);
  targetBtns[kind] = btn;
}

const { BackupPanel } = await import(u("backup.js"));
const panel = new BackupPanel();
await panel.load();

// 3a. Initial local config has encryption OFF and 1 local backup row.
assert.equal(el("backup-sched-encrypt").getAttribute("aria-checked"), "false");
assert.equal(el("backup-sched-pass-row").hidden, true);
assert.equal(el("backup-list").children.length, 1);
assert.equal(el("backup-list").hidden, false);

// 3b. Inspecting S3, WebDAV, SFTP then returning to Local must restore local encryption = false.
for (const remoteKind of ["s3", "webdav", "sftp"]) {
  targetBtns[remoteKind].click();
  assert.equal(el("backup-sched-encrypt-row").hidden, true);
  assert.equal(el("backup-sched-pass-row").hidden, false);
}
targetBtns.local.click();
assert.equal(el("backup-sched-encrypt-row").hidden, false);
assert.equal(el("backup-sched-encrypt").getAttribute("aria-checked"), "false");
assert.equal(el("backup-sched-pass-row").hidden, true);

// Saving local config must persist encrypt_enabled: false.
await panel.saveConfig();
assert.equal(savedPayloads[0].target_type, "local");
assert.equal(savedPayloads[0].encrypt_enabled, false);

// 3c. Enabling local encryption persists across inspecting S3 and returning to Local.
panel.toggleSchedEncrypt();
assert.equal(el("backup-sched-encrypt").getAttribute("aria-checked"), "true");
assert.equal(el("backup-sched-pass-row").hidden, false);
targetBtns.s3.click();
targetBtns.local.click();
assert.equal(el("backup-sched-encrypt").getAttribute("aria-checked"), "true");
assert.equal(el("backup-sched-pass-row").hidden, false);

// 3d. Switching to S3 when remote listing fails clears stale local rows from #backup-list.
targetBtns.s3.click();
el("backup-s3-bucket").value = "tona-backups";
archivesMode = "fail";
await panel.saveConfig();
assert.equal(el("backup-list").children.length, 0, "stale local backup row must be cleared on remote save");
assert.equal(el("backup-list").hidden, true);

// 3e. Load S3 remote archive, then switch to WebDAV with failing archive list -> stale S3 row cleared.
archivesMode = "ok";
await panel.loadRemoteArchives(true);
assert.equal(el("backup-list").children.length, 1);
assert.equal(el("backup-list").hidden, false);

targetBtns.webdav.click();
el("backup-webdav-url").value = "https://dav.example/backups";
archivesMode = "fail";
await panel.saveConfig();
assert.equal(el("backup-list").children.length, 0, "stale S3 archive row must be cleared on WebDAV save");
assert.equal(el("backup-list").hidden, true);

// 3f. Manual refresh failure also clears previously rendered remote rows and surfaces notice.
archivesMode = "ok";
await panel.loadRemoteArchives(true);
assert.equal(el("backup-list").children.length, 1);
archivesMode = "fail";
await panel.loadRemoteArchives(true);
assert.equal(el("backup-list").children.length, 0);
assert.equal(el("backup-list").hidden, true);
assert.equal(el("backup-notice").textContent, "remote unreachable");
console.log("OK");
"""

SEARCH_DOC_PAGE_ROUTING_TEST = r"""
const docFixture = {
  id: "doc-multi-9", title: "Compressor Manual", orig_name: "manual.pdf", file_ext: "pdf",
  folder: "manuals", has_preview: true, state: "ready", version_count: 1, page_count: 4, version: 1,
  pages: [
    { n: 1, text: "Cover page" },
    { n: 2, text: "Safety overview" },
    { n: 3, text: "Valve calibration torque 42 Nm" },
    { n: 4, text: "Warranty" },
  ],
};
globalThis.fetch = async (url) => {
  const s = String(url);
  if (s.startsWith("/api/documents/doc-multi-9")) {
    return okJson({ document: docFixture, versions: [{ version: 1 }], file_versions: [] });
  }
  if (s.startsWith("/api/documents")) {
    return okJson({ documents: [docFixture], folders: ["manuals"], counts: { all: 1 } });
  }
  return okJson({});
};
globalThis.window.innerWidth = 1280;

const { createRouter } = await import(u("router.js"));
const { Search } = await import(u("search.js"));
const { Documents } = await import(u("documents.js"));

const mainSrc = readFileSync(`${jsDir}/main.js`, "utf8");
assert.ok(mainSrc.includes("function openKindTarget(kind, id, page = null)"), "openKindTarget must accept page");
assert.ok(
  mainSrc.includes("return nav(page ? { section, id, page } : { section, id });"),
  "openKindTarget must forward page into nav()",
);
assert.ok(
  mainSrc.includes("new Search((hit) => openKindTarget(hit.kind, hit.src, hit.page || null)"),
  "Search callback in main.js must pass hit.page",
);

const router = createRouter();
const docs = new Documents(router.screenFor("documents"));
const routedTargets = [];
const KIND_TO_SECTION = { note: "notes", chat: "chats", document: "documents", source: "sources" };
const openKindTarget = (kind, id, page = null) => {
  const section = KIND_TO_SECTION[kind];
  if (!section || !id) return null;
  const target = page ? { section, id, page } : { section, id };
  routedTargets.push(target);
  return router.navigate(target);
};

router.register("documents", async ({ id, page = null } = {}, seq) => {
  router.pickTab("documents");
  await docs.show();
  if (id && router.isNavCurrent(seq) && el("app").dataset.section === "documents") {
    await docs.open(id, true, page);
  }
});
router.register("notes", async () => { router.pickTab("notes"); });

const search = new Search((hit) => openKindTarget(hit.kind, hit.src, hit.page || null), {
  onOpenView: () => router.setSection("search"),
  onCloseView: () => router.setSection("chats"),
  router,
});

// 4a. Picking a multi-page document hit forwards page=3 to documents router, detail, and viewer.
search.open();
search.show(
  [{ kind: "document", src: "doc-multi-9", title: "Compressor Manual", snippet: "torque 42 Nm", page: 3 }],
  "torque",
);
search.pick(0);
await new Promise((r) => setTimeout(r, 20));
assert.deepEqual(routedTargets[0], { section: "documents", id: "doc-multi-9", page: 3 });
assert.equal(docs.detail.citedPage, 3);
assert.equal(el("doc-extracted-wrap").hidden, false, "matched page opens extracted text section");
docs.detail.openViewer();
assert.equal(docs.detail.viewer.page, 3, "opening viewer jumps directly to matched page 3");

// 4b. Hits without page (or page=0) omit page from nav target and leave citedPage null.
search.open();
search.show([{ kind: "document", src: "doc-multi-9", title: "Compressor Manual", snippet: "cover", page: 0 }], "cover");
search.pick(0);
await new Promise((r) => setTimeout(r, 20));
assert.deepEqual(routedTargets[1], { section: "documents", id: "doc-multi-9" });
assert.equal(docs.detail.citedPage, null);
search.open();
search.show([{ kind: "note", src: "Home", title: "Home", snippet: "welcome" }], "welcome");
search.pick(0);
await new Promise((r) => setTimeout(r, 20));
assert.deepEqual(routedTargets[2], { section: "notes", id: "Home" });
console.log("OK");
"""


def _run_node(script: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed in PATH")
    full = "\n".join([DOM_SHIM, SHIM_EXT, JS_HELPERS, script])
    proc = subprocess.run(
        [node, "--input-type=module", "-e", full, str(JS_DIR)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"node behavioral test failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_document_viewer_close_reopen_and_settled_image_fallbacks() -> None:
    _run_node(DOC_VIEWER_SETTLED_IMG_TEST)


def test_canvas_jump_opens_sheet_on_phone_and_keeps_desktop_pane() -> None:
    _run_node(CANVAS_PHONE_JUMP_TEST)


def test_backup_target_inspect_preserves_local_encrypt_and_clears_stale_rows() -> None:
    _run_node(BACKUP_TOGGLE_AND_STALE_LIST_TEST)


def test_search_forwards_page_field_for_document_hits() -> None:
    _run_node(SEARCH_DOC_PAGE_ROUTING_TEST)
