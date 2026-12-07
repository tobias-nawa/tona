// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inline "Schedule these?" approval card and Run History + 1-click Undo dialog (strict CSP, DOM only).
import { scheduledApi } from "./api.js";

const $ = (id) => document.getElementById(id);

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) {
    node.className = cls;
  }
  if (text !== undefined) {
    node.textContent = text;
  }
  return node;
}

function addFact(dl, label, value, mono = false) {
  if (!value) {
    return;
  }
  dl.append(el("dt", "", label), el("dd", mono ? "mono" : "", value));
}

function formatRunDuration(ms) {
  if (!ms || ms <= 0) {
    return "";
  }
  if (ms < 1000) {
    return `${ms} ms`;
  }
  const sec = Math.round(ms / 1000);
  return sec < 60 ? `${sec} s` : `${Math.floor(sec / 60)} min ${sec % 60} s`;
}

function buildProposalItem(item) {
  const box = el("div", "sched-card-item");
  box.append(el("p", "sched-card-item-name", item.title || "Scheduled entry"));
  const dl = el("dl", "sched-facts");
  addFact(dl, "When", item.when_summary || item.rrule);
  if (item.kind === "agent") {
    addFact(dl, "Reads", item.reads || "No local files");
    addFact(dl, "Writes", item.writes || "None");
    addFact(dl, "Model", item.model || "Active model");
    addFact(dl, "Duration", item.expected_duration || "~45 s");
  }
  const policyText = item.missed_policy === "skip" ? "Skip if missed" : "Catch up at next start";
  addFact(dl, "If closed", policyText);
  box.append(dl);
  if (item.prompt) {
    box.append(el("p", "sched-card-prompt", item.prompt));
  }
  return box;
}

// buildScheduleApprovalCard renders the inline "Schedule these?" approval card in chat (#292).
export function buildScheduleApprovalCard(data, opts = {}) {
  const items = data.items || [];
  const card = el("div", "sched-card");
  card.dataset.approvalId = data.id;

  const head = el("div", "sched-card-head");
  head.append(
    el("p", "sched-card-eyebrow", "Schedule approval"),
    el("h4", "sched-card-title", "Schedule these?"),
  );
  card.append(head);

  const list = el("div", "sched-card-items");
  for (const item of items) {
    list.append(buildProposalItem(item));
  }
  card.append(list);

  const declineBtn = el("button", "ghost", "Don't schedule");
  declineBtn.type = "button";
  const allowBtn = el("button", "send", "Schedule");
  allowBtn.type = "button";
  const acts = el("div", "sched-card-acts");
  acts.append(declineBtn, allowBtn);
  card.append(acts);

  const resolve = async (allow) => {
    allowBtn.disabled = declineBtn.disabled = true;
    try {
      await scheduledApi.resolveApproval(data.id, allow);
      card.classList.add("resolved");
      const noun = items.length === 1 ? "entry" : "entries";
      const heading = allow ? "Scheduled" : "Not scheduled";
      const detail = allow
        ? `Approved ${items.length} ${noun}.`
        : "Declined. Nothing was added to Scheduled.";
      card.replaceChildren(el("h4", "sched-card-title", heading), el("p", "sched-card-status", detail));
      opts.onResolved?.(allow);
    } catch (err) {
      allowBtn.disabled = declineBtn.disabled = false;
      opts.onError?.(err.message);
    }
  };

  allowBtn.addEventListener("click", () => resolve(true));
  declineBtn.addEventListener("click", () => resolve(false));
  return card;
}

function buildRunRow(jobID, run, callbacks) {
  const li = el("li", "sched-run-row");
  const main = el("div", "sched-run-main");
  const top = el("div", "sched-run-top");
  top.append(el("b", "", run.started_label || run.started_at));
  const metaParts = [run.model, formatRunDuration(run.duration_ms)].filter(Boolean);
  if (metaParts.length > 0) {
    top.append(el("span", "", metaParts.join(" · ")));
  }
  main.append(top, el("p", "sched-run-summary", run.summary || run.status));

  const acts = el("div", "sched-run-acts");
  if (run.result_ref && callbacks.onOpenNote) {
    const openBtn = el("button", "textlink", "Open note");
    openBtn.type = "button";
    openBtn.addEventListener("click", () => {
      $("sched-history-dialog").close();
      callbacks.onOpenNote(run.result_ref);
    });
    acts.append(openBtn);
  }
  if (run.can_undo) {
    const undoBtn = el("button", "ghost sm", "Undo");
    undoBtn.type = "button";
    undoBtn.addEventListener("click", () => callbacks.onUndo(jobID, run.run_id, undoBtn));
    acts.append(undoBtn);
  } else if (run.status === "undone") {
    acts.append(el("span", "sched-run-tag", "Undone"));
  } else if (run.status === "capped" || run.status === "needs_approval" || run.status === "error") {
    acts.append(el("span", "sched-run-tag warn", run.status.replaceAll("_", " ")));
  }
  li.append(main, acts);
  return li;
}

// openRunHistoryDialog loads and displays the run history of an agent job with 1-click Undo (#292).
export async function openRunHistoryDialog(item, { onChanged, onOpenNote }) {
  const dlg = $("sched-history-dialog");
  const title = $("sched-history-title");
  const meta = $("sched-history-meta");
  const notice = $("sched-history-notice");
  const list = $("sched-history-list");
  const empty = $("sched-history-empty");
  title.textContent = `Run history: ${item.title}`;
  notice.textContent = "";
  notice.hidden = true;
  list.replaceChildren();
  empty.hidden = true;
  meta.textContent = "Loading run history...";
  dlg.showModal();

  const load = async () => {
    try {
      const data = await scheduledApi.runs(item.id);
      const runs = data.runs || [];
      meta.textContent = `Agent runs today: ${data.daily_runs_used || 0} / ${data.daily_runs_limit || 20}`;
      list.replaceChildren();
      empty.hidden = runs.length > 0;
      for (const run of runs) {
        list.append(buildRunRow(item.id, run, {
          onOpenNote,
          onUndo: async (jobID, runID, btn) => {
            btn.disabled = true;
            notice.hidden = true;
            try {
              await scheduledApi.undoRun(jobID, runID);
              await load();
              onChanged?.();
            } catch (err) {
              btn.disabled = false;
              notice.textContent = err.message;
              notice.hidden = false;
            }
          },
        }));
      }
    } catch (err) {
      meta.textContent = "";
      notice.textContent = err.message;
      notice.hidden = false;
    }
  };
  await load();
}
