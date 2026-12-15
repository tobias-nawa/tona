# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Behavioral Node ESM tests for Attempt 22 Domain 5 Documents chat approvals and abort (#1249)."""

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
import { pathToFileURL } from "node:url";

const jsDir = process.argv[1];
const u = (f) => pathToFileURL(`${jsDir}/${f}`).href;
const el = (id) => globalThis.document.getElementById(id);
const allText = (node) => [node?.textContent || "", ...(node?.children || []).map((c) => allText(c))].join(" ");
const okJson = (data) => ({ ok: true, status: 200, json: async () => data });
const deferred = () => {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
};
const encodeEvent = (name, data) => new TextEncoder().encode(`event: ${name}\ndata: ${JSON.stringify(data)}\n\n`);
const makeAbortError = () => {
  const err = new Error("Aborted");
  err.name = "AbortError";
  return err;
};
const controllableSse = (signal) => {
  const queue = [];
  let waiter = null;
  let closed = false;
  const wake = () => {
    if (waiter) {
      const fn = waiter;
      waiter = null;
      fn();
    }
  };
  signal?.addEventListener?.("abort", () => wake());
  return {
    push(name, data) {
      queue.push(encodeEvent(name, data));
      wake();
    },
    close() {
      closed = true;
      wake();
    },
    body: {
      getReader() {
        return {
          async read() {
            while (!queue.length && !closed) {
              if (signal?.aborted) throw makeAbortError();
              await new Promise((res) => { waiter = res; });
              if (signal?.aborted) throw makeAbortError();
            }
            if (queue.length) return { done: false, value: queue.shift() };
            return { done: true, value: undefined };
          },
          async cancel() { closed = true; wake(); },
        };
      },
    },
  };
};
"""

DOC_CHAT_APPROVALS_TEST = r"""
const resolvedCalls = [];
const streams = [];
globalThis.fetch = async (url, init = {}) => {
  const s = String(url);
  if (s === "/api/chats" && init.method === "POST") {
    return okJson({ id: "doc-chat-1249" });
  }
  if (s === "/api/chats/doc-chat-1249/messages" && init.method === "POST") {
    const stream = controllableSse(init.signal);
    streams.push(stream);
    if (streams.length === 1) {
      stream.push("web_approval", {
        id: "web-1",
        kind: "search",
        host: "html.duckduckgo.com",
        queries: ["electricity tariff 2025"],
      });
    } else {
      stream.push("schedule_approval", {
        id: "sched-1",
        action: "add",
        items: [{ title: "Pay bill", kind: "reminder", when_summary: "2025-04-01" }],
      });
    }
    return { ok: true, status: 200, body: stream.body };
  }
  if (s === "/api/web-search/approvals/web-1" && init.method === "POST") {
    const payload = JSON.parse(init.body);
    resolvedCalls.push({ kind: "web", payload });
    streams[0].push("delta", { text: "Current tariff is 0.31 EUR/kWh." });
    streams[0].push("done", { content: "Current tariff is 0.31 EUR/kWh." });
    streams[0].close();
    return okJson({ ok: true });
  }
  if (s === "/api/scheduled/approval" && init.method === "POST") {
    const payload = JSON.parse(init.body);
    resolvedCalls.push({ kind: "schedule", payload });
    streams[1].push("delta", { text: "Skipped scheduling." });
    streams[1].push("done", { content: "Skipped scheduling." });
    streams[1].close();
    return okJson({ ok: true });
  }
  return okJson({});
};

const { DocumentsChat } = await import(u("documents-chat.js"));
const doc = {
  id: "doc-1", title: "Electricity Bill", orig_name: "bill.pdf",
  pages: [{ n: 1, text: "Due 2025-04-01" }],
};
const notices = [];
const dc = new DocumentsChat({
  getDoc: () => doc,
  openChat: () => {},
  onNotice: (m) => notices.push(m),
});
dc.render(doc);

// 1. web_approval renders inline card, resolves on Approve, and finishes stream cleanly.
el("doc-chat-input").value = "Compare with current rates";
const p1 = dc.submit();
await new Promise((r) => setTimeout(r, 15));

assert.equal(el("doc-chat-input").disabled, true);
assert.equal(el("doc-chat-stop").hidden, false);
assert.equal(el("doc-chat-send").hidden, true);
const webCard = el("doc-chat-thread").querySelector(".web-card");
assert.ok(webCard, "web_approval card rendered inside #doc-chat-thread");
assert.equal(webCard.dataset.approvalId, "web-1");
webCard.querySelector(".send").click();
await p1;

assert.equal(resolvedCalls.length, 1);
assert.deepEqual(resolvedCalls[0], {
  kind: "web",
  payload: { allow: true, queries: ["electricity tariff 2025"], always_skip: false },
});
assert.equal(webCard.classList.contains("resolved"), true);
assert.ok(allText(el("doc-chat-thread")).includes("Current tariff is 0.31 EUR/kWh."));
assert.equal(el("doc-chat-input").disabled, false);
assert.equal(el("doc-chat-stop").hidden, true);
assert.equal(el("doc-chat-send").hidden, false);
assert.equal(dc.threads.get("doc-1").contextSent, true);

// 2. schedule_approval renders inline card, resolves on Decline, and finishes stream cleanly.
el("doc-chat-input").value = "Remind me to pay it";
const p2 = dc.submit();
await new Promise((r) => setTimeout(r, 15));

const schedCard = el("doc-chat-thread").querySelector(".sched-card");
assert.ok(schedCard, "schedule_approval card rendered inside #doc-chat-thread");
assert.equal(schedCard.dataset.approvalId, "sched-1");
schedCard.querySelector(".ghost").click();
await p2;

assert.equal(resolvedCalls.length, 2);
assert.deepEqual(resolvedCalls[1], { kind: "schedule", payload: { id: "sched-1", allow: false } });
assert.equal(schedCard.classList.contains("resolved"), true);
assert.ok(allText(el("doc-chat-thread")).includes("Skipped scheduling."));
assert.equal(el("doc-chat-input").disabled, false);
assert.equal(el("doc-chat-stop").hidden, true);
assert.deepEqual(notices, []);
console.log("OK");
"""

DOC_CHAT_STOP_AND_SWITCH_TEST = r"""
const signals = [];
const streams = [];
let chatSeq = 0;
globalThis.fetch = async (url, init = {}) => {
  const s = String(url);
  if (s === "/api/chats" && init.method === "POST") {
    chatSeq += 1;
    return okJson({ id: `doc-chat-${chatSeq}` });
  }
  if (s.endsWith("/messages") && init.method === "POST") {
    signals.push(init.signal);
    const stream = controllableSse(init.signal);
    streams.push(stream);
    if (streams.length === 1) {
      stream.push("web_approval", { id: "web-stale", kind: "search", queries: ["stale query"] });
    } else if (streams.length === 2) {
      stream.push("delta", { text: "Partial answer" });
    } else if (streams.length === 4) {
      stream.push("delta", { text: "Doc B reply." });
      stream.push("done", { content: "Doc B reply." });
      stream.close();
    }
    return { ok: true, status: 200, body: stream.body };
  }
  return okJson({});
};

const { DocumentsChat } = await import(u("documents-chat.js"));
const docA = { id: "doc-a", title: "Doc A", orig_name: "a.pdf", summary: "Fallback summary A" };
const docB = { id: "doc-b", title: "Doc B", orig_name: "b.pdf", summary: "Fallback summary B" };
let currentDoc = docA;
const dc = new DocumentsChat({
  getDoc: () => currentDoc,
  openChat: () => {},
  onNotice: () => {},
});
dc.render(docA);

// 1. Stop button aborts blocked web_approval stream, drops stale card, shows stopped notice, re-enables input.
el("doc-chat-input").value = "Search something";
const p1 = dc.submit();
await new Promise((r) => setTimeout(r, 15));
assert.ok(el("doc-chat-thread").querySelector(".web-card"), "pending approval card shown");
assert.equal(el("doc-chat-stop").hidden, false);

el("doc-chat-stop").click();
await p1;

assert.equal(signals[0].aborted, true, "clicking Stop aborts fetch signal");
assert.equal(el("doc-chat-thread").querySelector(".web-card"), null, "stale unresolved approval card removed");
assert.ok(!allText(el("doc-chat-thread")).includes("Fallback summary A"), "abort does not show fallback summary");
assert.ok(allText(el("doc-chat-thread")).includes("chat.stopped_early"), "abort shows localized stopped message");
assert.equal(el("doc-chat-input").disabled, false);
assert.equal(el("doc-chat-stop").hidden, true);
assert.equal(el("doc-chat-send").hidden, false);
assert.equal(dc.threads.get("doc-a").contextSent, false);

// 2. Stop button mid-stream preserves partial text.
el("doc-chat-input").value = "Stream partial";
const p2 = dc.submit();
await new Promise((r) => setTimeout(r, 15));
el("doc-chat-stop").click();
await p2;

assert.equal(signals[1].aborted, true);
assert.ok(allText(el("doc-chat-thread")).includes("Partial answer"), "partial streamed answer preserved");
assert.equal(el("doc-chat-input").disabled, false);

// 3. Switching documents aborts in-flight stream on Doc A and immediately unlocks Doc B.
el("doc-chat-input").value = "Long request on A";
const p3 = dc.submit();
await new Promise((r) => setTimeout(r, 15));
assert.equal(el("doc-chat-input").disabled, true);

currentDoc = docB;
dc.render(docB);
assert.equal(signals[2].aborted, true, "switching document aborts Doc A stream");
assert.equal(el("doc-chat-input").disabled, false, "Doc B input immediately enabled");
assert.equal(el("doc-chat-stop").hidden, true);

el("doc-chat-input").value = "Ask Doc B";
const p4 = dc.submit();
await Promise.all([p3, p4]);
assert.ok(allText(el("doc-chat-thread")).includes("Doc B reply."));
assert.equal(el("doc-chat-input").disabled, false);
console.log("OK");
"""


def _run_node(body: str) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    script = DOM_SHIM + SHIM_EXT + JS_HELPERS + body
    res = subprocess.run(
        [node, "--input-type=module", "-e", script, str(JS_DIR)],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert res.returncode == 0, f"node failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert res.stdout.strip().endswith("OK")


def test_doc_chat_web_and_schedule_approvals() -> None:
    """DocumentsChat renders inline web_approval and schedule_approval cards and resolves cleanly."""
    _run_node(DOC_CHAT_APPROVALS_TEST)


def test_doc_chat_stop_and_switch_abort() -> None:
    """DocumentsChat Stop button and document switch cleanly abort in-flight requests and unlock input."""
    _run_node(DOC_CHAT_STOP_AND_SWITCH_TEST)
