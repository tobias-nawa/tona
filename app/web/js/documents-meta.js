// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Rules & retention dialog for the Documents tab (#280, #283).
import { docsApi } from "./api.js";

const $ = (id) => document.getElementById(id);

const RULE_TYPES = ["Invoice", "Tax", "Contract", "Letter", "Insurance", "Health", "Receipt", "Other"];

export class DocRulesDialog {
  constructor(onChanged) {
    this.onChanged = onChanged;
    this.policies = [];
    this.dialog = $("doc-rules-dialog");
    this.wire();
  }

  wire() {
    $("doc-rules-open").addEventListener("click", () => this.open());
    $("doc-rules-close").addEventListener("click", () => this.dialog.close());
    $("doc-rule-form").addEventListener("submit", (ev) => this.addRule(ev));
    $("doc-retention-save").addEventListener("click", () => this.saveRetention());
    const sel = $("doc-rule-type");
    sel.replaceChildren();
    for (const t of RULE_TYPES) {
      const opt = document.createElement("option");
      opt.value = t;
      opt.textContent = t;
      sel.append(opt);
    }
  }

  notice(msg) {
    const n = $("doc-rules-notice");
    n.textContent = msg || "";
    n.hidden = !msg;
  }

  async open() {
    this.notice("");
    if (!this.dialog.open) this.dialog.showModal();
    await this.load();
  }

  async load() {
    try {
      const [rulesRes, retRes] = await Promise.all([docsApi.rules(), docsApi.retention()]);
      this.renderRules(rulesRes.rules || []);
      this.policies = retRes.policies || [];
      this.renderRetention(this.policies);
    } catch (err) {
      this.notice(err.message);
    }
  }

  renderRules(rules) {
    const ul = $("doc-rules-list");
    ul.replaceChildren();
    if (!rules.length) {
      const li = document.createElement("li");
      li.className = "muted small";
      li.textContent = "No rules yet. Edit a document's sender, type, or tags to create one automatically.";
      ul.append(li);
      return;
    }
    for (const r of rules) {
      const li = document.createElement("li");
      li.className = "doc-rule-item";
      const span = document.createElement("span");
      span.textContent = r.summary || r.match_sender;
      const del = document.createElement("button");
      del.type = "button";
      del.className = "doc-btn";
      del.textContent = "Delete";
      del.addEventListener("click", async () => {
        try {
          await docsApi.deleteRule(r.id);
          await this.load();
        } catch (err) {
          this.notice(err.message);
        }
      });
      li.append(span, del);
      ul.append(li);
    }
  }

  renderRetention(policies) {
    const box = $("doc-retention-list");
    box.replaceChildren();
    for (const p of policies) {
      const row = document.createElement("div");
      row.className = "doc-ret-row";
      const lbl = document.createElement("span");
      lbl.textContent = p.doc_type;
      const inp = document.createElement("input");
      inp.type = "number";
      inp.min = "0";
      inp.max = "100";
      inp.value = String(p.years);
      inp.dataset.docType = p.doc_type;
      inp.setAttribute("aria-label", `${p.doc_type} retention years`);
      const note = document.createElement("span");
      note.className = "muted small";
      note.textContent = p.note || "";
      row.append(lbl, inp, note);
      box.append(row);
    }
  }

  async addRule(ev) {
    ev.preventDefault();
    const matchSender = $("doc-rule-match").value.trim();
    const setDocType = $("doc-rule-type").value;
    const addTags = $("doc-rule-tags").value.split(",").map((s) => s.trim()).filter(Boolean);
    if (!matchSender) {
      this.notice("Enter a sender name to match.");
      return;
    }
    try {
      this.notice("");
      await docsApi.createRule({ match_sender: matchSender, set_doc_type: setDocType, set_sender: matchSender, add_tags: addTags });
      $("doc-rule-match").value = "";
      $("doc-rule-tags").value = "";
      await this.load();
    } catch (err) {
      this.notice(err.message);
    }
  }

  async saveRetention() {
    const inputs = [...$("doc-retention-list").querySelectorAll("input[data-doc-type]")];
    const next = inputs.map((inp) => {
      const orig = this.policies.find((p) => p.doc_type === inp.dataset.docType);
      return { doc_type: inp.dataset.docType, years: Math.max(0, Number(inp.value) || 0), note: orig?.note || "" };
    });
    try {
      this.notice("");
      await docsApi.updateRetention(next);
      this.dialog.close();
      if (this.onChanged) await this.onChanged();
    } catch (err) {
      this.notice(err.message);
    }
  }
}

export function renderLineItems(doc) {
  const errEl = $("doc-line-sum-err");
  errEl.textContent = doc.line_sum_error || "";
  errEl.hidden = !doc.line_sum_error;
  const box = $("doc-line-items");
  const items = doc.line_items || [];
  if (!items.length) {
    box.replaceChildren();
    box.hidden = true;
    return;
  }
  box.hidden = false;
  box.replaceChildren();
  const head = document.createElement("div");
  head.className = "doc-lines-head";
  const label = document.createElement("span");
  label.textContent = `Line items (${items.length})`;
  const badge = document.createElement("span");
  badge.className = doc.line_sum_error ? "doc-sum-err" : "doc-sum-ok";
  badge.textContent = doc.line_sum_error ? "Sum mismatch" : "Sum verified";
  head.append(label, badge);
  box.append(head, buildLineItemsTable(items));
}

function buildLineItemsTable(items) {
  const tbl = document.createElement("table");
  tbl.className = "doc-lines-table";
  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  for (const [txt, cls] of [["Service", ""], ["Region", ""], ["Type", ""], ["Amount", "num"], ["Page", "num"]]) {
    const th = document.createElement("th");
    th.textContent = txt;
    if (cls) th.className = cls;
    hr.append(th);
  }
  thead.append(hr);
  const tbody = document.createElement("tbody");
  for (const it of items.slice(0, 100)) {
    tbody.append(buildLineItemRow(it));
  }
  tbl.append(thead, tbody);
  return tbl;
}

// focusCitedPage scrolls the cited document page card into view inside the Documents detail pane (#639).
export function focusCitedPage(box, page) {
  if (!box || !page) {
    return;
  }
  const target = box.querySelector(`.doc-page[data-page="${Number(page)}"]`) || box.querySelector(".doc-page");
  if (!target || typeof target.scrollIntoView !== "function") {
    return;
  }
  const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
  target.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "nearest" });
}

function buildLineItemRow(it) {
  const tr = document.createElement("tr");
  const amt = `${Number(it.amount || 0).toFixed(2)} ${it.currency || ""}`.trim();
  const cells = [[it.service || "", ""], [it.region || "", ""], [it.cost_type || "", ""], [amt, "num"], [`p.${it.page || 1}`, "num"]];
  for (const [val, cls] of cells) {
    const td = document.createElement("td");
    td.textContent = val;
    if (cls) td.className = cls;
    tr.append(td);
  }
  return tr;
}
