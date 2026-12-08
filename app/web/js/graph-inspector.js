// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure DOM inspector panel for a selected Knowledge Graph node (product, module, or ledger entry) (#113).
import { KIND_META, buildHistoryChain } from "./graph-layout.js";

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

function statusText(node) {
  if (node.status === "superseded") {
    return node.superseded_by ? `Superseded by ${node.superseded_by}` : "Superseded";
  }
  if (node.status === "resolved") {
    return "Resolved";
  }
  if (node.status === "active") {
    return "Active";
  }
  return "";
}

// renderInspector populates #kg-inspector-body with full entry text, actions, history chain, and provenance links.
export function renderInspector(container, node, graph, onSelect, onAction) {
  container.replaceChildren();
  if (!node) {
    return;
  }
  container.append(buildInspectorHeader(node));
  if (node.text) {
    container.append(el("p", "kg-insp-text", node.text));
  }
  if (node.type === "entry" && node.status === "active" && node.session_id && node.entry_id && onAction) {
    container.append(buildEntryActions(node, onAction));
  }
  if (node.reason) {
    const rBox = el("div", "kg-insp-sec");
    rBox.append(el("span", "kg-insp-label", "Reason"), el("p", "kg-insp-reason", node.reason));
    container.append(rBox);
  }
  if (node.type === "entry") {
    const chain = buildHistoryChain(node.id, graph.nodes || []);
    if (chain.length > 1) {
      container.append(buildHistorySection(chain, node.id, onSelect));
    }
    container.append(buildProvenanceSection(node, graph, onSelect));
  } else {
    container.append(buildChildrenSection(node, graph, onSelect));
  }
}

function buildEntryActions(node, onAction) {
  const row = el("div", "kg-insp-actions");
  const pinBtn = el("button", node.pinned ? "kg-act-btn is-pinned" : "kg-act-btn", node.pinned ? "Unpin" : "Pin");
  pinBtn.type = "button";
  pinBtn.setAttribute("aria-pressed", String(Boolean(node.pinned)));
  pinBtn.addEventListener("click", () => {
    pinBtn.disabled = true;
    forgetBtn.disabled = true;
    onAction(node, node.pinned ? "unpin" : "pin");
  });
  const forgetBtn = el("button", "kg-act-btn kg-act-btn-danger", "Forget");
  forgetBtn.type = "button";
  forgetBtn.addEventListener("click", () => {
    pinBtn.disabled = true;
    forgetBtn.disabled = true;
    onAction(node, "forget");
  });
  row.append(pinBtn, forgetBtn);
  return row;
}

function buildInspectorHeader(node) {
  const wrap = el("div", "kg-insp-top");
  const meta = el("div", "kg-insp-meta");
  const kindLabel = (KIND_META[node.kind] && KIND_META[node.kind].label) || node.kind || node.type;
  meta.append(el("span", `kg-kind kg-kind-${node.kind}`, kindLabel));
  if (node.entry_id) {
    meta.append(el("code", "kg-entry-code", node.entry_id));
  }
  const st = statusText(node);
  if (st) {
    meta.append(el("span", `kg-status kg-status-${node.status}`, st));
  }
  if (node.pinned) {
    meta.append(el("span", "kg-pinned", "Pinned"));
  }
  wrap.append(meta);
  const title = node.type === "module" ? node.label : node.type === "product" ? node.label : node.entry_id || node.label;
  if (node.type !== "entry") {
    wrap.append(el("h3", "kg-insp-title", title));
  }
  return wrap;
}

function buildHistorySection(chain, activeID, onSelect) {
  const sec = el("div", "kg-insp-sec");
  sec.append(el("span", "kg-insp-label", "Decision history"));
  const list = el("ol", "kg-chain");
  for (const step of chain) {
    const li = el("li", "kg-chain-item");
    const btn = el("button", "kg-chain-btn");
    btn.type = "button";
    btn.classList.toggle("is-current", step.id === activeID);
    btn.classList.toggle("is-superseded", step.status === "superseded");
    btn.dataset.nodeId = step.id;
    const head = el("span", "kg-chain-head");
    head.append(el("code", "", step.entry_id || step.id));
    head.append(el("span", "kg-chain-st", step.status === "superseded" ? `superseded · s${step.section}` : `${step.status} · s${step.section}`));
    btn.append(head, el("span", "kg-chain-txt", step.text || step.label));
    btn.addEventListener("click", () => onSelect(step.id));
    li.append(btn);
    list.append(li);
  }
  sec.append(list);
  return sec;
}

function buildProvenanceSection(node, graph, onSelect) {
  const sec = el("div", "kg-insp-sec");
  sec.append(el("span", "kg-insp-label", "Provenance"));
  const dl = el("dl", "kg-facts");
  if (node.session_id) {
    const tag = node.persisted ? "persisted" : "live";
    addFact(dl, "Session", `${node.session_id.slice(0, 8)} (${tag})`);
  }
  if (node.section) {
    const valid = node.valid_until ? `section ${node.valid_from} to ${node.valid_until}` : `from section ${node.valid_from || node.section}`;
    addFact(dl, "Turn / section", `Section ${node.section} (${valid})`);
  }
  if (node.scope && node.product_id) {
    addLinkFact(dl, "Scope", node.scope, node.product_id, onSelect);
  }
  sec.append(dl);

  const files = node.files || [];
  if (files.length > 0) {
    const fWrap = el("div", "kg-insp-sub");
    fWrap.append(el("span", "kg-insp-label", "Linked files"));
    const ul = el("ul", "kg-link-list");
    const nodeIds = new Set((graph.nodes || []).map((n) => n.id));
    for (const f of files) {
      const li = el("li");
      const targetID = `module:${f}`;
      if (nodeIds.has(targetID)) {
        const b = el("button", "kg-link-btn", f);
        b.type = "button";
        b.addEventListener("click", () => onSelect(targetID));
        li.append(b);
      } else {
        li.append(el("code", "", f));
      }
      ul.append(li);
    }
    fWrap.append(ul);
    sec.append(fWrap);
  }
  return sec;
}

function buildChildrenSection(node, graph, onSelect) {
  const sec = el("div", "kg-insp-sec");
  const all = graph.nodes || [];
  const mods = node.type === "product" ? all.filter((n) => n.type === "module" && n.product_id === node.id) : [];
  const entries = all.filter((n) => n.type === "entry" && (n.parent_id === node.id || (node.type === "product" && n.product_id === node.id) || (node.type === "module" && (n.files || []).includes(node.text))));

  if (mods.length > 0) {
    sec.append(el("span", "kg-insp-label", `Files (${mods.length})`));
    const ul = el("ul", "kg-link-list");
    for (const m of mods) {
      const li = el("li");
      const b = el("button", "kg-link-btn", m.text || m.label);
      b.type = "button";
      b.addEventListener("click", () => onSelect(m.id));
      li.append(b);
      ul.append(li);
    }
    sec.append(ul);
  }

  sec.append(el("span", "kg-insp-label", `Attached entries (${entries.length})`));
  const ul = el("ul", "kg-child-list");
  for (const e of entries) {
    const li = el("li");
    const b = el("button", "kg-chain-btn");
    b.type = "button";
    b.classList.toggle("is-superseded", e.status === "superseded");
    const head = el("span", "kg-chain-head");
    head.append(el("code", "", e.entry_id || e.id));
    head.append(el("span", "kg-chain-st", `${(KIND_META[e.kind] && KIND_META[e.kind].label) || e.kind} · ${e.status}`));
    b.append(head, el("span", "kg-chain-txt", e.text || e.label));
    b.addEventListener("click", () => onSelect(e.id));
    li.append(b);
    ul.append(li);
  }
  sec.append(ul);
  return sec;
}

function addFact(dl, label, val) {
  dl.append(el("dt", "", label), el("dd", "", val));
}

function addLinkFact(dl, label, text, targetID, onSelect) {
  const dd = el("dd");
  const btn = el("button", "textlink", text);
  btn.type = "button";
  btn.addEventListener("click", () => onSelect(targetID));
  dd.append(btn);
  dl.append(el("dt", "", label), dd);
}
