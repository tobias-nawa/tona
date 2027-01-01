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

function createPermissionControl(autoApprove, approvalId, onModeChange) {
  const wrap = el("div", "web-perm");
  if (autoApprove) {
    wrap.append(el("p", "web-status", t("web.always_skip_paused")));
  }
  const row = el("div", "web-perm-row");
  const selectId = `web-perm-${approvalId || "search"}`;
  const label = el("label", "web-perm-label", t("web.perm_label"));
  label.htmlFor = selectId;
  const select = el("select", "web-perm-select");
  select.id = selectId;
  select.setAttribute("aria-label", t("web.perm_label"));
  for (const [value, key] of [
    ["once", "web.perm_once"],
    ["always", "web.perm_always"],
    ["never", "web.perm_never"],
  ]) {
    const opt = el("option", "", t(key));
    opt.value = value;
    select.append(opt);
  }
  select.value = "once";
  const hint = el("p", "web-perm-hint", t("web.always_skip_hint"));
  hint.hidden = true;
  select.addEventListener("change", () => {
    hint.hidden = select.value !== "always";
    onModeChange();
  });
  row.append(label, select);
  wrap.append(row, hint);
  return {
    node: wrap,
    mode: () => select.value,
    setDisabled: (disabled) => {
      select.disabled = disabled;
    },
  };
}

function buildSearchApprovalHead(data, host) {
  const head = el("div", "web-head");
  const meta = el("p", "web-meta");
  meta.append(t("web.meta_before_host"), el("code", "", host), t("web.meta_after_host"));
  const eyebrow = t(data.guard_triggered
    ? (data.auto_approve ? "web.eyebrow_guard_paused" : "web.eyebrow_privacy")
    : "web.eyebrow_search");
  head.append(el("p", "web-eyebrow", eyebrow), el("h4", "web-title", t("web.review_queries")), meta);
  return head;
}

function resolveSearchCardResult(card, outcome, host, queries, opts) {
  if (outcome === "allow") {
    const sentText = t(queries.length === 1 ? "web.sent_queries_one" : "web.sent_queries_other", { count: queries.length, host });
    resolveCard(card, t("web.search_approved"), sentText, queries);
  } else if (outcome === "never") {
    resolveCard(card, t("web.search_disabled"), t("web.search_disabled_detail"));
  } else {
    resolveCard(card, t("web.search_declined"), t("web.nothing_sent"));
  }
  opts.onResolved?.();
}

function buildSearchApprovalCard(data, opts) {
  const card = el("div", data.guard_triggered ? "web-card has-guard" : "web-card");
  card.dataset.approvalKind = "search";
  card.dataset.approvalId = data.id;
  const host = data.host || "html.duckduckgo.com";
  card.append(buildSearchApprovalHead(data, host));
  if (data.guard_triggered && data.guard_reason) {
    card.append(guardBanner(data.guard_reason));
  }
  const submitBtn = el("button", "send", t("nav.search"));
  submitBtn.type = "button";
  const cancelBtn = el("button", "ghost", t("web.dont_search"));
  cancelBtn.type = "button";
  let qList;
  let perm;
  const sync = () => {
    const mode = perm ? perm.mode() : "once";
    submitBtn.textContent = mode === "never" ? t("web.save_and_cancel") : t("nav.search");
    submitBtn.disabled = mode !== "never" && (!qList || qList.values().length === 0);
  };
  qList = createQueryList(data.queries, sync, () => perm?.mode() !== "never" && !submitBtn.disabled && submitBtn.click());
  perm = createPermissionControl(Boolean(data.auto_approve), data.id, sync);
  sync();
  const actions = el("div", "web-actions");
  actions.append(cancelBtn, submitBtn);
  card.append(qList.list, qList.addBtn, perm.node, actions);
  const finish = async (primary) => {
    const mode = primary ? perm.mode() : "decline";
    const allow = mode === "once" || mode === "always";
    const alwaysSkip = mode === "always";
    const neverAllow = mode === "never";
    const queries = allow ? qList.values() : [];
    submitBtn.disabled = cancelBtn.disabled = qList.addBtn.disabled = true;
    perm.setDisabled(true);
    card.classList.add("resolving");
    try {
      const body = neverAllow
        ? { allow: false, queries: [], always_skip: false, never_allow: true }
        : { allow, queries, always_skip: alwaysSkip };
      await webSearchApi.resolve(data.id, body);
      if (alwaysSkip || neverAllow) {
        opts.onSettingsChanged?.();
      }
      resolveSearchCardResult(card, allow ? "allow" : (neverAllow ? "never" : "decline"), host, queries, opts);
    } catch (err) {
      if (err?.status === 404) {
        expireCard(card);
        opts.onResolved?.();
        return;
      }
      card.classList.remove("resolving");
      cancelBtn.disabled = qList.addBtn.disabled = false;
      perm.setDisabled(false);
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
