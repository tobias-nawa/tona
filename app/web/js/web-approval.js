// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inline web search and URL fetch approval cards plus citable web source strips (strict CSP, DOM only).
import { webSearchApi } from "./api.js";

const SVG_NS = "http://www.w3.org/2000/svg";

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

function icon(paths) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "ic ic-sm");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  for (const d of paths) {
    const p = document.createElementNS(SVG_NS, "path");
    p.setAttribute("d", d);
    svg.append(p);
  }
  return svg;
}

function guardBanner(reason) {
  const box = el("div", "web-guard");
  box.setAttribute("role", "alert");
  box.append(el("b", "", "Privacy check: review before sending"), el("span", "", reason));
  return box;
}

function resolveCard(card, heading, detail, sentQueries = []) {
  card.classList.add("resolved");
  card.replaceChildren(el("h4", "web-title", heading), el("p", "web-status", detail));
  if (sentQueries.length > 0) {
    const ul = el("ul", "web-sent-list");
    for (const q of sentQueries) {
      ul.append(el("li", "", q));
    }
    card.append(ul);
  }
}

function createQueryRow(value, onSync, onEnter) {
  const row = el("div", "web-q-row");
  const inp = el("input", "web-q-input");
  inp.type = "text";
  inp.value = value;
  inp.maxLength = 300;
  inp.placeholder = "Enter search query";
  inp.setAttribute("aria-label", "Search query");
  inp.addEventListener("input", onSync);
  inp.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      onEnter();
    }
  });
  const rm = el("button", "web-q-rm");
  rm.type = "button";
  rm.title = "Remove query";
  rm.setAttribute("aria-label", "Remove query");
  rm.append(icon(["M18 6 6 18", "M6 6l12 12"]));
  rm.addEventListener("click", () => {
    row.remove();
    onSync();
  });
  row.append(inp, rm);
  return { row, inp };
}

function createQueryList(initialQueries, onSync, onEnter) {
  const list = el("div", "web-q-list");
  const addRow = (val = "", focus = false) => {
    const { row, inp } = createQueryRow(val, onSync, onEnter);
    list.append(row);
    onSync();
    if (focus) {
      inp.focus();
    }
  };
  for (const q of initialQueries || []) {
    addRow(q);
  }
  const addBtn = el("button", "web-add-q");
  addBtn.type = "button";
  addBtn.append(icon(["M12 5v14", "M5 12h14"]), el("span", "", "Add query"));
  addBtn.addEventListener("click", () => addRow("", true));
  const values = () => [...list.querySelectorAll(".web-q-input")].map((i) => i.value.trim()).filter(Boolean);
  return { list, addBtn, values };
}

function createSkipControl(autoApprove) {
  if (autoApprove) {
    return {
      node: el("p", "web-status", "Always skip is on, paused because a query matched your notes or documents."),
      checked: () => false,
    };
  }
  const skip = el("label", "web-skip");
  const inp = el("input");
  inp.type = "checkbox";
  const copy = el("span", "web-skip-copy");
  copy.append(
    el("b", "", "Always skip this step"),
    el("span", "", "Still asks when a query matches your notes or documents."),
  );
  skip.append(inp, copy);
  return { node: skip, checked: () => inp.checked };
}

function buildSearchApprovalCard(data, opts) {
  const card = el("div", data.guard_triggered ? "web-card has-guard" : "web-card");
  card.dataset.approvalKind = "search";
  card.dataset.approvalId = data.id;
  const host = data.host || "html.duckduckgo.com";
  const head = el("div", "web-head");
  const meta = el("p", "web-meta");
  meta.append("Only the queries below will be sent to ", el("code", "", host), ".");
  const eyebrow = data.guard_triggered
    ? data.auto_approve
      ? "Privacy guard paused automatic search"
      : "Privacy check"
    : "Web search approval";
  head.append(
    el("p", "web-eyebrow", eyebrow),
    el("h4", "web-title", "Review search queries before sending"),
    meta,
  );
  card.append(head);
  if (data.guard_triggered && data.guard_reason) {
    card.append(guardBanner(data.guard_reason));
  }
  const submitBtn = el("button", "send", "Search");
  submitBtn.type = "button";
  const cancelBtn = el("button", "ghost", "Don't search");
  cancelBtn.type = "button";
  let qList;
  const sync = () => {
    submitBtn.disabled = !qList || qList.values().length === 0;
  };
  qList = createQueryList(data.queries, sync, () => !submitBtn.disabled && submitBtn.click());
  sync();
  const skip = createSkipControl(Boolean(data.auto_approve));
  const actions = el("div", "web-actions");
  actions.append(cancelBtn, submitBtn);
  card.append(qList.list, qList.addBtn, skip.node, actions);
  const finish = async (allow) => {
    const queries = allow ? qList.values() : [];
    const alwaysSkip = Boolean(allow && skip.checked());
    submitBtn.disabled = cancelBtn.disabled = qList.addBtn.disabled = true;
    try {
      await webSearchApi.resolve(data.id, { allow, queries, always_skip: alwaysSkip });
      if (allow) {
        const noun = queries.length === 1 ? "query" : "queries";
        resolveCard(card, "Search approved", `Sent ${queries.length} ${noun} to ${host}:`, queries);
        if (alwaysSkip) {
          opts.onSettingsChanged?.();
        }
      } else {
        resolveCard(card, "Search declined", "Nothing was sent.");
      }
      opts.onResolved?.();
    } catch (err) {
      opts.onError?.(err.message);
    }
  };
  submitBtn.addEventListener("click", () => finish(true));
  cancelBtn.addEventListener("click", () => finish(false));
  return card;
}

function buildFetchApprovalCard(data, opts) {
  const card = el("div", data.guard_triggered ? "web-card has-guard" : "web-card");
  card.dataset.approvalKind = "fetch";
  card.dataset.approvalId = data.id;
  const head = el("div", "web-head");
  head.append(
    el("p", "web-eyebrow", "External link approval"),
    el("h4", "web-title", `Fetch page from ${data.host || "external host"}?`),
  );
  card.append(head);
  if (data.guard_triggered && data.guard_reason) {
    card.append(guardBanner(data.guard_reason));
  }
  card.append(el("p", "web-url-box", data.url || ""));
  if (data.reason) {
    card.append(el("p", "web-reason", data.reason));
  }
  const cancelBtn = el("button", "ghost", "Don't fetch");
  cancelBtn.type = "button";
  const allowBtn = el("button", "send", "Fetch");
  allowBtn.type = "button";
  const actions = el("div", "web-actions");
  actions.append(cancelBtn, allowBtn);
  card.append(actions);
  const finish = async (allow) => {
    allowBtn.disabled = cancelBtn.disabled = true;
    try {
      await webSearchApi.resolve(data.id, { allow });
      resolveCard(card, allow ? "Link approved" : "Fetch declined", allow ? `Fetching ${data.host || data.url}.` : "Nothing was sent.");
      opts.onResolved?.();
    } catch (err) {
      opts.onError?.(err.message);
    }
  };
  allowBtn.addEventListener("click", () => finish(true));
  cancelBtn.addEventListener("click", () => finish(false));
  return card;
}

export function buildWebApprovalCard(data, opts = {}) {
  return data.kind === "fetch" ? buildFetchApprovalCard(data, opts) : buildSearchApprovalCard(data, opts);
}

// decorateAutoRanLine adds a one-click "Ask before searching" control when a search ran automatically.
export function decorateAutoRanLine(line, onSettingsChanged, onError) {
  const btn = el("button", "ran-action", "Ask before searching");
  btn.type = "button";
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    try {
      await webSearchApi.setSettings(false);
      btn.textContent = "Will ask next time";
      onSettingsChanged?.();
    } catch (err) {
      btn.disabled = false;
      onError?.(err.message);
    }
  });
  line.append(btn);
}

// renderWebSources builds a compact citable source strip under an assistant turn.
export function renderWebSources(sources, onOpenSource) {
  const wrap = el("div", "web-sources");
  wrap.append(el("span", "web-sources-label", "Sources"));
  const list = el("div", "web-sources-list");
  for (const s of sources) {
    if (s.id && onOpenSource) {
      const btn = el("button", "web-src-chip");
      btn.type = "button";
      btn.title = `${s.title} (${s.url})`;
      btn.append(el("span", "web-src-title", s.title || s.host), el("span", "web-src-host", s.host || ""));
      btn.addEventListener("click", () => onOpenSource(s.id));
      list.append(btn);
    } else if (s.url && /^https?:\/\//i.test(s.url)) {
      const a = el("a", "web-src-chip");
      a.href = s.url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.append(el("span", "web-src-title", s.title || s.host), el("span", "web-src-host", s.host || ""));
      list.append(a);
    }
  }
  wrap.append(list);
  return wrap;
}
