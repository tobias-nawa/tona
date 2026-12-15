// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inline web search and URL fetch approval cards plus citable web source strips (strict CSP, DOM only).
import { webSearchApi } from "./api.js";
import { t } from "./i18n.js";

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
  box.append(el("b", "", t("web.guard_heading")), el("span", "", reason));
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

// expireCard replaces a card whose pending request is gone (the turn ended or the server restarted) with a note.
export function expireCard(card, heading = t("web.approval_expired")) {
  resolveCard(card, heading, t("web.approval_expired_detail"));
}

function createQueryRow(value, onSync, onEnter) {
  const row = el("div", "web-q-row");
  const inp = el("input", "web-q-input");
  inp.type = "text";
  inp.value = value;
  inp.maxLength = 300;
  inp.placeholder = t("web.query_placeholder");
  inp.setAttribute("aria-label", t("web.query_aria"));
  inp.addEventListener("input", onSync);
  inp.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      onEnter();
    }
  });
  const rm = el("button", "web-q-rm");
  rm.type = "button";
  rm.title = t("web.remove_query");
  rm.setAttribute("aria-label", t("web.remove_query"));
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
  addBtn.append(icon(["M12 5v14", "M5 12h14"]), el("span", "", t("web.add_query")));
  addBtn.addEventListener("click", () => addRow("", true));
  const values = () => [...list.querySelectorAll(".web-q-input")].map((i) => i.value.trim()).filter(Boolean);
  return { list, addBtn, values };
}

function createSkipControl(autoApprove) {
  if (autoApprove) {
    return {
      node: el("p", "web-status", t("web.always_skip_paused")),
      checked: () => false,
    };
  }
  const skip = el("label", "web-skip");
  const inp = el("input");
  inp.type = "checkbox";
  const copy = el("span", "web-skip-copy");
  copy.append(
    el("b", "", t("web.always_skip_label")),
    el("span", "", t("web.always_skip_hint")),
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
  meta.append(t("web.meta_before_host"), el("code", "", host), t("web.meta_after_host"));
  const eyebrow = t(data.guard_triggered
    ? (data.auto_approve ? "web.eyebrow_guard_paused" : "web.eyebrow_privacy")
    : "web.eyebrow_search");
  head.append(
    el("p", "web-eyebrow", eyebrow),
    el("h4", "web-title", t("web.review_queries")),
    meta,
  );
  card.append(head);
  if (data.guard_triggered && data.guard_reason) {
    card.append(guardBanner(data.guard_reason));
  }
  const submitBtn = el("button", "send", t("nav.search"));
  submitBtn.type = "button";
  const cancelBtn = el("button", "ghost", t("web.dont_search"));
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
    card.classList.add("resolving");
    try {
      await webSearchApi.resolve(data.id, { allow, queries, always_skip: alwaysSkip });
      if (allow) {
        const sentText = t(queries.length === 1 ? "web.sent_queries_one" : "web.sent_queries_other", { count: queries.length, host });
        resolveCard(card, t("web.search_approved"), sentText, queries);
        if (alwaysSkip) {
          opts.onSettingsChanged?.();
        }
      } else {
        resolveCard(card, t("web.search_declined"), t("web.nothing_sent"));
      }
      opts.onResolved?.();
    } catch (err) {
      if (err?.status === 404) {
        expireCard(card);
        opts.onResolved?.();
        return;
      }
      card.classList.remove("resolving");
      cancelBtn.disabled = qList.addBtn.disabled = false;
      sync();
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
    el("p", "web-eyebrow", t("web.eyebrow_fetch")),
    el("h4", "web-title", t("web.fetch_page_from", { host: data.host || t("web.external_host") })),
  );
  card.append(head);
  if (data.guard_triggered && data.guard_reason) {
    card.append(guardBanner(data.guard_reason));
  }
  card.append(el("p", "web-url-box", data.url || ""));
  if (data.reason) {
    card.append(el("p", "web-reason", data.reason));
  }
  const cancelBtn = el("button", "ghost", t("web.dont_fetch"));
  cancelBtn.type = "button";
  const allowBtn = el("button", "send", t("web.fetch_btn"));
  allowBtn.type = "button";
  const actions = el("div", "web-actions");
  actions.append(cancelBtn, allowBtn);
  card.append(actions);
  const finish = async (allow) => {
    allowBtn.disabled = cancelBtn.disabled = true;
    card.classList.add("resolving");
    try {
      await webSearchApi.resolve(data.id, { allow });
      const title = t(allow ? "web.link_approved" : "web.fetch_declined");
      const detail = allow ? t("web.fetching_host", { target: data.host || data.url }) : t("web.nothing_sent");
      resolveCard(card, title, detail);
      opts.onResolved?.();
    } catch (err) {
      if (err?.status === 404) {
        expireCard(card);
        opts.onResolved?.();
        return;
      }
      card.classList.remove("resolving");
      allowBtn.disabled = cancelBtn.disabled = false;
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
  const btn = el("button", "ran-action", t("web.ask_before_searching"));
  btn.type = "button";
  btn.dataset.desktopOnly = "";
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    try {
      await webSearchApi.setSettings(false);
      btn.textContent = t("web.will_ask_next_time");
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
  wrap.append(el("span", "web-sources-label", t("nav.sources")));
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
