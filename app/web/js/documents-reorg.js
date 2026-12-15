// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inline full-pane Reorganize workspace (replaces center + right panes while keeping the live folder tree visible).
import { docsApi } from "./api.js";
import { FOLDER_ICON, el, svgIcon } from "./documents-meta.js";
import { t } from "./i18n.js";

const $ = (id) => document.getElementById(id);

export class DocumentsReorg {
  constructor(cb) {
    this.cb = cb; // { onClose(), onApplied(res), onNotice(msg) }
    this.proposal = null;
    this.history = [];
    this.loading = false;
    this.seq = 0;
    this.wire();
  }

  wire() {
    $("doc-reorg-cancel")?.addEventListener("click", () => {
      this.close();
      this.cb.onClose();
    });
    $("doc-reorg-apply")?.addEventListener("click", () => this.apply());
    $("doc-reorg-form")?.addEventListener("submit", (ev) => {
      ev.preventDefault();
      const input = $("doc-reorg-input");
      const text = input?.value.trim() || "";
      if (!text || this.loading) return;
      input.value = "";
      this.history.push(text);
      this.propose(text);
    });
  }

  close() {
    this.seq += 1;
    this.loading = false;
    this.setBusy(false);
  }

  async open() {
    this.seq += 1;
    this.history = [];
    this.proposal = null;
    const input = $("doc-reorg-input");
    if (input) input.value = "";
    await this.propose("");
  }

  async propose(instruction) {
    const seq = ++this.seq;
    this.loading = true;
    this.setBusy(true);
    $("doc-reorg-note").textContent = t("docs.reorg_analyzing", null, "Analyzing your folder structure…");
    $("doc-reorg-tree").replaceChildren();
    try {
      const prop = await docsApi.reorgPropose(instruction, this.history);
      if (seq !== this.seq || $("doc-reorg-workspace")?.hidden) return;
      this.proposal = prop;
      this.renderProposal();
    } catch (err) {
      if (seq !== this.seq || $("doc-reorg-workspace")?.hidden) return;
      $("doc-reorg-note").textContent = err?.message || t("docs.reorg_error", null, "Could not generate a reorganization proposal.");
    } finally {
      if (seq === this.seq) {
        this.loading = false;
        this.setBusy(false);
      }
    }
  }

  setBusy(on) {
    const apply = $("doc-reorg-apply");
    const sendBtn = $("doc-reorg-send");
    const inp = $("doc-reorg-input");
    if (apply) apply.disabled = on || !this.proposal;
    if (sendBtn) sendBtn.disabled = on;
    if (inp) inp.disabled = on;
  }

  renderProposal() {
    const prop = this.proposal;
    if (!prop) return;
    $("doc-reorg-note").textContent = prop.explanation || t("docs.reorg_tree_cap", null, "Proposed folder tree");
    const movesCount = (prop.moves || []).length;
    $("doc-reorg-cap").textContent = movesCount === 1
      ? t("docs.reorg_moved_one", null, "Proposed folder tree (1 document moved)")
      : movesCount > 1
        ? t("docs.reorg_moved_other", { count: movesCount }, `Proposed folder tree (${movesCount} documents moved)`)
        : t("docs.reorg_no_moves", null, "Proposed folder tree (no files moved; preference saved for future uploads)");

    const hist = $("doc-reorg-history");
    hist.replaceChildren();
    hist.hidden = this.history.length === 0;
    for (const turn of this.history) {
      hist.append(el("div", "doc-chat-q", turn));
    }

    const host = $("doc-reorg-tree");
    host.replaceChildren();
    const tree = buildProposedHierarchy(prop.proposed_tree || []);
    if (tree.children.size === 0) {
      host.append(el("p", "muted", t("docs.reorg_empty", null, "No shared documents to reorganize yet.")));
      return;
    }
    renderProposedNodes(tree, host);
  }

  async apply() {
    if (!this.proposal || this.loading) return;
    const seq = ++this.seq;
    this.loading = true;
    this.setBusy(true);
    this.cb.onNotice("");
    try {
      const res = await docsApi.reorgApply(this.proposal.moves || [], this.proposal.preferences || "");
      if (seq !== this.seq) return;
      this.cb.onApplied(res);
    } catch (err) {
      if (seq !== this.seq) return;
      this.cb.onNotice(err?.message || String(err));
    } finally {
      if (seq === this.seq) {
        this.loading = false;
        this.setBusy(false);
      }
    }
  }
}

function buildProposedHierarchy(folders) {
  const root = { name: "", path: "", isNew: false, count: 0, docs: [], children: new Map() };
  for (const f of folders) {
    const parts = (f.path || "").split("/").filter(Boolean);
    let node = root;
    let acc = "";
    for (let i = 0; i < parts.length; i++) {
      const part = parts[i];
      acc = acc ? `${acc}/${part}` : part;
      if (!node.children.has(part)) {
        node.children.set(part, { name: part, path: acc, isNew: false, count: 0, docs: [], children: new Map() });
      }
      node = node.children.get(part);
      if (i === parts.length - 1) {
        node.isNew = Boolean(f.is_new);
        node.count = Number(f.count || 0);
        node.docs = f.docs || [];
      }
    }
  }
  return root;
}

function renderProposedNodes(node, container) {
  const kids = [...node.children.values()].sort((a, b) => a.name.localeCompare(b.name));
  for (const child of kids) {
    const wrap = document.createElement("div");
    const row = el("div", child.isNew ? "doc-rt-folder is-new" : "doc-rt-folder");
    row.append(svgIcon(FOLDER_ICON), el("span", "", child.name), el("span", "doc-tree-count", String(child.count)));
    if (child.isNew) {
      row.append(el("span", "doc-rt-badge", t("docs.reorg_badge_new", null, "New")));
    }
    wrap.append(row);

    const sub = el("div", "doc-rt-children");
    renderProposedNodes(child, sub);
    for (const d of child.docs) {
      const dr = el("div", d.moved ? "doc-rt-doc is-moved" : "doc-rt-doc");
      dr.append(el("span", "", d.title));
      if (d.moved && d.from) {
        dr.append(el("span", "doc-rt-from", t("docs.reorg_from", { folder: d.from }, `from ${d.from}`)));
      } else if (d.moved) {
        dr.append(el("span", "doc-rt-from", t("docs.reorg_new_location", null, "new location")));
      }
      sub.append(dr);
    }
    if (sub.childNodes.length) {
      wrap.append(sub);
    }
    container.append(wrap);
  }
}
