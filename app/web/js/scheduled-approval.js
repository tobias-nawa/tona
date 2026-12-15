// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inline "Schedule these?" approval card and Run History + 1-click Undo dialog (strict CSP, DOM only).
import { scheduledApi } from "./api.js";
import { t } from "./i18n.js";

const $ = (id) => document.getElementById(id);
const RUN_STATUS_KEYS = {
  capped: "scheduled.status_capped",
  needs_approval: "scheduled.status_needs_approval",
  error: "scheduled.status_error",
};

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
  box.append(el("p", "sched-card-item-name", item.title || t("scheduled.default_entry_title")));
  const dl = el("dl", "sched-facts");
  addFact(dl, t("scheduled.when"), item.when_summary || item.rrule);
  if (item.kind === "agent") {
    addFact(dl, t("scheduled.reads"), item.reads || t("scheduled.no_local_files"));
    addFact(dl, t("scheduled.writes"), item.writes || t("scheduled.none"));
    addFact(dl, t("scheduled.model"), item.model || t("scheduled.active_model"));
    addFact(dl, t("scheduled.duration"), item.expected_duration || "~45 s");
  }
  const policyText = t(item.missed_policy === "skip" ? "scheduled.policy_skip" : "scheduled.policy_catch_up_next");
  addFact(dl, t("scheduled.if_closed_short"), policyText);
  box.append(dl);
  if (item.prompt) {
    box.append(el("p", "sched-card-prompt", item.prompt));
  }
  return box;
}

const APPROVAL_ACTIONS = {
  add: {
    title: "scheduled.approval_title",
    allow: "scheduled.schedule_btn",
    decline: "scheduled.dont_schedule",
    approvedHeading: "nav.scheduled",
    declinedHeading: "scheduled.not_scheduled",
    approvedOne: "scheduled.approved_one",
    approvedOther: "scheduled.approved_other",
    declinedDetail: "scheduled.declined_detail",
  },
  delete: {
    title: "scheduled.approval_delete_title",
    allow: "common.delete",
    decline: "scheduled.keep_entry",
    approvedHeading: "scheduled.deleted_heading",
    declinedHeading: "scheduled.not_deleted",
    approvedOne: "scheduled.deleted_one",
    approvedOther: "scheduled.deleted_other",
    declinedDetail: "scheduled.declined_unchanged",
  },
  pause: {
    title: "scheduled.approval_pause_title",
    allow: "scheduled.pause",
    decline: "scheduled.keep_active",
    approvedHeading: "scheduled.paused",
    declinedHeading: "scheduled.not_paused",
    approvedOne: "scheduled.paused_one",
    approvedOther: "scheduled.paused_other",
    declinedDetail: "scheduled.declined_unchanged",
  },
  resume: {
    title: "scheduled.approval_resume_title",
    allow: "scheduled.resume",
    decline: "scheduled.keep_paused",
    approvedHeading: "scheduled.resumed_heading",
    declinedHeading: "scheduled.not_resumed",
    approvedOne: "scheduled.resumed_one",
    approvedOther: "scheduled.resumed_other",
    declinedDetail: "scheduled.declined_unchanged",
  },
};

// buildScheduleApprovalCard renders the inline schedule approval card in chat (#292).
export function buildScheduleApprovalCard(data, opts = {}) {
  const items = data.items || [];
  const action = Object.hasOwn(APPROVAL_ACTIONS, data.action) ? data.action : "add";
  const copy = APPROVAL_ACTIONS[action];
  const card = el("div", "sched-card");
  card.dataset.approvalId = data.id;
  card.dataset.approvalAction = action;

  const head = el("div", "sched-card-head");
  head.append(
    el("p", "sched-card-eyebrow", t("scheduled.approval_eyebrow")),
    el("h4", "sched-card-title", t(copy.title)),
  );
  card.append(head);

  const list = el("div", "sched-card-items");
  for (const item of items) {
    list.append(buildProposalItem(item));
  }
  card.append(list);

  const declineBtn = el("button", "ghost", t(copy.decline));
  declineBtn.type = "button";
  const allowBtn = el("button", "send", t(copy.allow));
  allowBtn.type = "button";
  const acts = el("div", "sched-card-acts");
  acts.append(declineBtn, allowBtn);
  card.append(acts);

  const resolve = async (allow) => {
    allowBtn.disabled = declineBtn.disabled = true;
    card.classList.add("resolving");
    try {
      await scheduledApi.resolveApproval(data.id, allow);
      card.classList.add("resolved");
      const heading = t(allow ? copy.approvedHeading : copy.declinedHeading);
      const detail = allow
        ? t(items.length === 1 ? copy.approvedOne : copy.approvedOther, { count: items.length })
        : t(copy.declinedDetail);
      card.replaceChildren(el("h4", "sched-card-title", heading), el("p", "sched-card-status", detail));
      opts.onResolved?.(allow);
    } catch (err) {
      if (err?.status === 404) {
        card.classList.add("resolved");
        card.replaceChildren(
          el("h4", "sched-card-title", t("web.approval_expired")),
          el("p", "sched-card-status", t("web.approval_expired_detail")),
        );
        opts.onResolved?.(false);
        return;
      }
      card.classList.remove("resolving");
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
    const openBtn = el("button", "textlink", t("scheduled.open_note"));
    openBtn.type = "button";
    openBtn.addEventListener("click", () => {
      $("sched-history-dialog").close();
      callbacks.onOpenNote(run.result_ref);
    });
    acts.append(openBtn);
  }
  if (run.can_undo) {
    const undoBtn = el("button", "ghost sm", t("common.undo"));
    undoBtn.type = "button";
    undoBtn.addEventListener("click", () => callbacks.onUndo(jobID, run.run_id, undoBtn));
    acts.append(undoBtn);
  } else if (run.status === "undone") {
    acts.append(el("span", "sched-run-tag", t("scheduled.undone")));
  } else if (RUN_STATUS_KEYS[run.status]) {
    acts.append(el("span", "sched-run-tag warn", t(RUN_STATUS_KEYS[run.status])));
  }
  li.append(main, acts);
  return li;
}

let historySeq = 0;
let historyCloseWired = false;

// openRunHistoryDialog loads and displays the run history of an agent job with 1-click Undo (#292).
export async function openRunHistoryDialog(item, { onChanged, onOpenNote }) {
  const dlg = $("sched-history-dialog");
  if (!historyCloseWired) {
    historyCloseWired = true;
    dlg.addEventListener("close", () => {
      historySeq += 1;
    });
  }
  const seq = ++historySeq;
  const title = $("sched-history-title");
  const meta = $("sched-history-meta");
  const notice = $("sched-history-notice");
  const list = $("sched-history-list");
  const empty = $("sched-history-empty");
  title.textContent = t("scheduled.run_history_for", { title: item.title });
  notice.textContent = "";
  notice.hidden = true;
  list.replaceChildren();
  empty.hidden = true;
  meta.textContent = t("scheduled.loading_history");
  if (!dlg.open) dlg.showModal();

  const load = async () => {
    try {
      const data = await scheduledApi.runs(item.id);
      if (seq !== historySeq || !dlg.open) return;
      const runs = data.runs || [];
      meta.textContent = t("scheduled.agent_runs_today", {
        used: data.daily_runs_used || 0,
        limit: data.daily_runs_limit || 20,
      });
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
              if (seq !== historySeq || !dlg.open) return;
              await load();
              if (seq !== historySeq || !dlg.open) return;
              onChanged?.();
            } catch (err) {
              if (seq !== historySeq || !dlg.open) return;
              btn.disabled = false;
              notice.textContent = err.message;
              notice.hidden = false;
            }
          },
        }));
      }
    } catch (err) {
      if (seq !== historySeq || !dlg.open) return;
      meta.textContent = "";
      notice.textContent = err.message;
      notice.hidden = false;
    }
  };
  await load();
}
