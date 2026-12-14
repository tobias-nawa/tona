// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Interactive Central Workspace Knowledge Graph backed by /api/knowledge (.tona/knowledge.db, #638).
import { knowledgeApi } from "./api.js";
import { renderChatThread, renderEntityInspector } from "./graph-inspector.js";
import { computeEdgeGeometry, computeEntityLayout, filterEntities, neighborSet } from "./graph-layout.js";
import { drawGraphSVG, renderIndexList, renderSideList } from "./graph-svg.js";
import { onLocaleChange, t } from "./i18n.js";

const $ = (id) => document.getElementById(id);

export class KnowledgeGraph {
  constructor({ onOpenView, onBack, onOpenSourceItem }) {
    this.onOpenView = onOpenView;
    this.onBack = onBack;
    this.onOpenSourceItem = onOpenSourceItem || (() => {});
    this.data = { entities: [], edges: [], stats: { total: 0, edges: 0, by_kind: {} } };
    this.detail = null;
    this.filterKind = "all";
    this.query = "";
    this.mode = null;
    this.selectedID = "";
    this.selectSeq = 0;
    this.hoverID = "";
    this.view = { tx: 0, ty: 0, scale: 1 };
    this.vp = null;
    this.drag = null;
    this.lastBounds = { minX: -320, minY: -220, maxX: 320, maxY: 220 };
    this.chats = new Map();
    this.asking = false;
    this.wire();
    onLocaleChange(() => {
      this.render(false);
      if (this.detail && this.selectedID) {
        renderEntityInspector(this.detail, {
          onSelectEntity: (id) => this.select(id),
          onOpenSource: (src) => this.onOpenSourceItem(src),
          messages: this.chats.get(this.selectedID) || [],
        });
      }
    });
  }

  wire() {
    $("kg-back").addEventListener("click", () => this.onBack());
    $("kg-insp-close").addEventListener("click", () => this.select(""));
    $("kg-insp-pin").addEventListener("click", () => this.togglePin());
    $("kg-rebuild").addEventListener("click", () => this.rebuild());
    $("kg-rebuild-phone").addEventListener("click", () => this.rebuild());
    $("kg-empty-rebuild").addEventListener("click", () => this.rebuild());
    $("kg-export").addEventListener("click", () => this.exportJSON());
    $("kg-reset").addEventListener("click", () => $("kg-reset-dialog").showModal());
    $("kg-reset-cancel").addEventListener("click", () => $("kg-reset-dialog").close());
    $("kg-reset-confirm").addEventListener("click", () => this.reset());
    this.wireFiltersAndSearch();
    this.wireModeAndZoom();
    this.wireComposers();
  }

  wireFiltersAndSearch() {
    for (const btn of document.querySelectorAll("#kg-filters .kg-filter-btn")) {
      btn.addEventListener("click", () => {
        this.filterKind = btn.dataset.kind || "all";
        this.render(true);
      });
    }
    const syncSearch = (val) => {
      this.query = val;
      if ($("kg-search").value !== val) {
        $("kg-search").value = val;
      }
      if ($("kg-search-phone").value !== val) {
        $("kg-search-phone").value = val;
      }
      this.render(true);
    };
    $("kg-search").addEventListener("input", (ev) => syncSearch(ev.target.value));
    $("kg-search-phone").addEventListener("input", (ev) => syncSearch(ev.target.value));
  }

  wireModeAndZoom() {
    $("kg-mode-graph").addEventListener("click", () => {
      this.mode = "graph";
      this.render(true);
    });
    $("kg-mode-index").addEventListener("click", () => {
      this.mode = "index";
      this.render(false);
    });
    $("kg-zoom-in").addEventListener("click", () => this.zoomBy(1.2));
    $("kg-zoom-out").addEventListener("click", () => this.zoomBy(1 / 1.2));
    $("kg-zoom-reset").addEventListener("click", () => this.fitView());

    const svg = $("kg-svg");
    svg.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      this.zoomBy(ev.deltaY < 0 ? 1.12 : 1 / 1.12);
    }, { passive: false });
    svg.addEventListener("pointerdown", (ev) => {
      if (ev.target.closest(".kg-node")) {
        return;
      }
      this.drag = { id: ev.pointerId, x: ev.clientX, y: ev.clientY, tx: this.view.tx, ty: this.view.ty };
      svg.setPointerCapture(ev.pointerId);
      svg.classList.add("is-panning");
    });
    svg.addEventListener("pointermove", (ev) => {
      if (!this.drag || this.drag.id !== ev.pointerId) {
        return;
      }
      this.view.tx = this.drag.tx + (ev.clientX - this.drag.x);
      this.view.ty = this.drag.ty + (ev.clientY - this.drag.y);
      this.applyTransform();
    });
    const endDrag = (ev) => {
      if (this.drag && this.drag.id === ev.pointerId) {
        this.drag = null;
        svg.classList.remove("is-panning");
      }
    };
    svg.addEventListener("pointerup", endDrag);
    svg.addEventListener("pointercancel", endDrag);
    window.addEventListener("resize", () => {
      if ($("app").dataset.section === "knowledge") {
        this.render(true);
      }
    });
  }

  wireComposers() {
    $("kg-graph-chat-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      this.submitQuestion($("kg-graph-chat-input"), "");
    });
    $("kg-chat-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      if (this.selectedID) {
        this.submitQuestion($("kg-chat-input"), this.selectedID);
      }
    });
  }

  async openView() {
    this.onOpenView();
    await this.refresh();
  }

  async refresh() {
    this.notice("");
    try {
      this.data = await knowledgeApi.list();
    } catch (err) {
      this.notice(err.message || t("knowledge.err_load"));
      this.data = { entities: [], edges: [], stats: { total: 0, edges: 0, by_kind: {} } };
    }
    if (this.selectedID && !(this.data.entities || []).some((e) => e.id === this.selectedID)) {
      this.clearSelection();
    }
    this.render(true);
  }

  async rebuild() {
    this.notice("");
    try {
      this.data = await knowledgeApi.rebuild();
      if (this.selectedID && (this.data.entities || []).some((e) => e.id === this.selectedID)) {
        await this.select(this.selectedID);
      } else {
        if (this.selectedID) {
          this.clearSelection();
        }
        this.render(true);
      }
    } catch (err) {
      this.notice(err.message || t("knowledge.err_rebuild"));
    }
  }

  async exportJSON() {
    this.notice("");
    try {
      await knowledgeApi.exportJSON();
    } catch (err) {
      this.notice(err.message || t("knowledge.err_export"));
    }
  }

  async reset() {
    $("kg-reset-dialog").close();
    this.notice("");
    try {
      this.data = await knowledgeApi.reset(false);
      this.chats.clear();
      this.clearSelection();
      this.render(true);
    } catch (err) {
      this.notice(err.message || t("knowledge.err_reset"));
    }
  }

  clearSelection() {
    this.selectSeq += 1;
    this.selectedID = "";
    this.hoverID = "";
    this.detail = null;
    this.hideInspector();
  }

  hideInspector() {
    const inspector = $("kg-inspector");
    if (inspector) {
      inspector.hidden = true;
    }
    $("kg-insp-title").textContent = "";
    $("kg-insp-summary").textContent = "";
    $("kg-insp-rels").replaceChildren();
    $("kg-insp-sources").replaceChildren();
    $("kg-chat-thread").replaceChildren();
  }

  notice(msg) {
    const el = $("kg-notice");
    el.textContent = msg;
    el.hidden = !msg;
  }

  effectiveMode() {
    if (this.mode) {
      return this.mode;
    }
    return window.matchMedia("(max-width: 760px)").matches ? "index" : "graph";
  }

  async select(entityID) {
    const seq = ++this.selectSeq;
    const nextID = entityID || "";
    this.selectedID = nextID;
    this.hoverID = "";
    const inspector = $("kg-inspector");
    const wasHidden = inspector.hidden;
    if (!nextID) {
      this.detail = null;
      inspector.hidden = true;
      this.renderComposerVisibility();
      this.syncSelectionStates();
      if (!wasHidden && this.effectiveMode() === "graph") {
        requestAnimationFrame(() => this.fitView());
      }
      return;
    }
    let detail;
    try {
      detail = await knowledgeApi.entity(nextID);
    } catch (err) {
      if (seq !== this.selectSeq || this.selectedID !== nextID) return;
      this.notice(err.message || t("knowledge.err_topic"));
      return;
    }
    if (seq !== this.selectSeq || this.selectedID !== nextID) return;
    this.detail = detail;
    inspector.hidden = false;
    renderEntityInspector(this.detail, {
      onSelectEntity: (id) => this.select(id),
      onOpenSource: (src) => this.onOpenSourceItem(src),
      messages: this.chats.get(nextID) || [],
    });
    this.renderComposerVisibility();
    this.syncSelectionStates();
    if (wasHidden && this.effectiveMode() === "graph") {
      requestAnimationFrame(() => this.fitView());
    }
  }

  async togglePin() {
    const targetID = this.selectedID;
    if (!targetID) {
      return;
    }
    const seq = this.selectSeq;
    try {
      const res = await knowledgeApi.pin(targetID);
      if (this.selectedID === targetID && seq === this.selectSeq && this.detail && res.entity) {
        this.detail.entity = res.entity;
      }
      this.data = await knowledgeApi.list();
      this.renderSide();
      if (this.selectedID === targetID && seq === this.selectSeq && this.detail) {
        renderEntityInspector(this.detail, {
          onSelectEntity: (id) => this.select(id),
          onOpenSource: (src) => this.onOpenSourceItem(src),
          messages: this.chats.get(targetID) || [],
        });
      }
    } catch (err) {
      this.notice(err.message || t("knowledge.err_pin"));
    }
  }

  async submitQuestion(inputEl, entityID) {
    const q = inputEl.value.trim();
    if (!q || this.asking) {
      return;
    }
    inputEl.value = "";
    this.asking = true;
    const key = entityID || "__graph__";
    const list = this.chats.get(key) || [];
    list.push({ q, a: t("knowledge.searching"), sources: [] });
    this.chats.set(key, list);
    this.renderActiveThread(key);
    try {
      const res = await knowledgeApi.ask(q, entityID);
      list[list.length - 1] = { q, a: res.answer || t("knowledge.no_answer"), sources: res.sources || [] };
    } catch (err) {
      list[list.length - 1] = { q, a: err.message || t("knowledge.err_query"), sources: [] };
    } finally {
      this.asking = false;
      this.renderActiveThread(key);
    }
  }

  renderActiveThread(key) {
    const onOpen = (s) => this.onOpenSourceItem(s);
    if (key === "__graph__") {
      renderChatThread($("kg-graph-chat-thread"), this.chats.get("__graph__") || [], onOpen);
    } else if (key === this.selectedID) {
      renderChatThread($("kg-chat-thread"), this.chats.get(key) || [], onOpen);
    }
  }

  // 1-Composer-at-a-Time rule: hide bottom graph composer whenever the Inspector is open.
  renderComposerVisibility() {
    const inspectorOpen = Boolean(this.selectedID && !$("kg-inspector").hidden);
    $("kg-graph-chat-dock").hidden = inspectorOpen;
    renderChatThread($("kg-graph-chat-thread"), this.chats.get("__graph__") || [], (s) => this.onOpenSourceItem(s));
  }

  render(refit = false) {
    const showIndex = this.effectiveMode() === "index";
    $("kg-graph-stage").hidden = showIndex;
    $("kg-index-view").hidden = !showIndex;
    $("kg-mode-graph").setAttribute("aria-pressed", String(!showIndex));
    $("kg-mode-index").setAttribute("aria-pressed", String(showIndex));

    const total = (this.data.stats && this.data.stats.total) || (this.data.entities || []).length;
    const edgeCount = (this.data.edges || []).length;
    $("kg-sub").textContent = total > 0
      ? t("knowledge.subtitle_stats", { topics: total, connections: edgeCount })
      : t("knowledge.subtitle");

    const filtered = filterEntities(this.data.entities, this.data.edges, this.filterKind, this.query);
    this.renderSide(filtered.entities);
    this.renderComposerVisibility();

    if (showIndex) {
      renderIndexList($("kg-index-inner"), filtered.entities, total, this.selectedID, (id) => this.select(id));
    } else {
      this.renderGraph(filtered.entities, filtered.edges, refit);
    }
  }

  renderSide(visibleList = null) {
    const all = this.data.entities || [];
    const byKind = (this.data.stats && this.data.stats.by_kind) || {};
    $("kg-cnt-all").textContent = String(all.length);
    $("kg-cnt-org").textContent = String(byKind.org || 0);
    $("kg-cnt-person").textContent = String(byKind.person || 0);
    $("kg-cnt-system").textContent = String(byKind.system || 0);
    $("kg-cnt-decision").textContent = String(byKind.decision || 0);

    for (const btn of document.querySelectorAll("#kg-filters .kg-filter-btn")) {
      btn.setAttribute("aria-current", btn.dataset.kind === this.filterKind ? "true" : "false");
    }
    const vis = visibleList || filterEntities(this.data.entities, this.data.edges, this.filterKind, this.query).entities;
    renderSideList($("kg-entity-list"), vis, this.selectedID, {
      onSelect: (id) => this.select(id),
      onHover: (id) => {
        this.hoverID = id;
        this.updateGraphHighlight();
      },
    });
  }

  renderGraph(visible, edges, refit) {
    const hasNodes = visible.length > 0;
    const svg = $("kg-svg");
    svg.hidden = !hasNodes;
    $("kg-zoom-bar").hidden = !hasNodes;
    $("kg-empty").hidden = hasNodes;
    if (!hasNodes) {
      svg.replaceChildren();
      this.vp = null;
      const hasAny = (this.data.entities || []).length > 0;
      $("kg-empty-title").textContent = t(hasAny ? "knowledge.empty_filter_title" : "knowledge.empty_title");
      $("kg-empty-copy").textContent = t(hasAny ? "knowledge.empty_filter_copy" : "knowledge.empty_copy");
      return;
    }
    const { pos, bounds } = computeEntityLayout(visible, edges);
    this.lastBounds = bounds;
    const geom = computeEdgeGeometry(edges, pos);
    this.vp = drawGraphSVG(svg, visible, geom, pos, {
      onToggleSelect: (id) => this.select(this.selectedID === id ? "" : id),
      onHover: (id) => {
        this.hoverID = id;
        this.updateGraphHighlight();
      },
    });
    this.updateGraphHighlight();
    if (refit) {
      if (!this.fitView()) {
        requestAnimationFrame(() => this.fitView());
      }
    } else {
      this.applyTransform();
    }
  }

  // In-place CSS class toggles ONLY: never rebuilds the SVG DOM on hover or selection.
  updateGraphHighlight() {
    const svg = $("kg-svg");
    const focusID = this.hoverID || this.selectedID;
    const neighbors = focusID ? neighborSet(focusID, this.data.edges) : null;
    for (const el of svg.querySelectorAll(".kg-edge-path, .kg-edge-pill, .kg-edge-label")) {
      const hi = Boolean(focusID && (el.dataset.from === focusID || el.dataset.to === focusID));
      el.classList.toggle("is-hi", hi);
      el.classList.toggle("is-dim", Boolean(focusID && !hi));
    }
    for (const g of svg.querySelectorAll(".kg-node")) {
      const id = g.dataset.nodeId;
      g.classList.toggle("is-selected", id === this.selectedID);
      g.classList.toggle("is-dim", Boolean(neighbors && !neighbors.has(id)));
    }
  }

  syncSelectionStates() {
    for (const row of document.querySelectorAll("#kg-entity-list .kg-ent-row, #kg-index-inner .kg-index-row")) {
      row.setAttribute("aria-current", row.dataset.entityId === this.selectedID ? "true" : "false");
    }
    this.updateGraphHighlight();
  }

  zoomBy(factor) {
    const rect = $("kg-svg").getBoundingClientRect();
    const cx = rect.width / 2;
    const cy = rect.height / 2;
    const next = Math.max(0.45, Math.min(2.2, this.view.scale * factor));
    const ratio = next / this.view.scale;
    this.view.tx = cx - (cx - this.view.tx) * ratio;
    this.view.ty = cy - (cy - this.view.ty) * ratio;
    this.view.scale = next;
    this.applyTransform();
  }

  fitView() {
    const rect = $("kg-svg").getBoundingClientRect();
    if (!rect.width || !rect.height) {
      return false;
    }
    const b = this.lastBounds;
    const bw = Math.max(240, b.maxX - b.minX);
    const bh = Math.max(180, b.maxY - b.minY);
    const scale = Math.max(0.28, Math.min(1.05, Math.min((rect.width - 32) / bw, (rect.height - 32) / bh)));
    const midX = (b.minX + b.maxX) / 2;
    const midY = (b.minY + b.maxY) / 2;
    this.view = { scale, tx: rect.width / 2 - midX * scale, ty: rect.height / 2 - midY * scale };
    this.applyTransform();
    return true;
  }

  applyTransform() {
    if (this.vp) {
      this.vp.setAttribute("transform", `translate(${this.view.tx.toFixed(1)}, ${this.view.ty.toFixed(1)}) scale(${this.view.scale.toFixed(3)})`);
    }
  }
}
