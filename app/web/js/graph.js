// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Interactive SVG Knowledge Graph view backed by GET /api/knowledge/graph (Lookback v2 ledger, #113).
import { knowledgeApi } from "./api.js";
import { renderInspector } from "./graph-inspector.js";
import { RING_RADII, computeLayout, filterGraph, searchMatches } from "./graph-layout.js";

const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) {
      node.setAttribute(k, String(v));
    }
  }
  return node;
}

function truncate(s, maxLen) {
  const t = (s || "").trim();
  return t.length > maxLen ? `${t.slice(0, maxLen - 1)}…` : t;
}

export class KnowledgeGraph {
  constructor({ onOpenView, onBack }) {
    this.onOpenView = onOpenView;
    this.onBack = onBack;
    this.graph = { available: false, lookback_enabled: false, sessions: [], nodes: [], edges: [], stats: {} };
    this.filterKind = "all";
    this.showHistory = true;
    this.query = "";
    this.selectedID = "";
    this.view = { tx: 0, ty: 0, scale: 1 };
    this.vp = null;
    this.drag = null;
    this.lastBounds = { minX: -480, minY: -340, maxX: 480, maxY: 340 };
    this.wire();
  }

  wire() {
    $("kg-back").addEventListener("click", () => this.onBack());
    $("kg-refresh").addEventListener("click", () => this.refresh());
    $("kg-empty-refresh").addEventListener("click", () => this.refresh());
    $("kg-insp-close").addEventListener("click", () => this.select(""));
    this.wireFilters();
    this.wireZoomAndPan();
    $("kg-search").addEventListener("input", () => {
      this.query = $("kg-search").value;
      this.render();
    });
  }

  wireFilters() {
    for (const chip of document.querySelectorAll("#kg-filters .chip")) {
      chip.addEventListener("click", () => {
        this.filterKind = chip.dataset.kind || "all";
        for (const c of document.querySelectorAll("#kg-filters .chip")) {
          const on = c === chip;
          c.classList.toggle("on", on);
          c.setAttribute("aria-pressed", String(on));
        }
        this.render(true);
      });
    }
    const hist = $("kg-history-toggle");
    hist.addEventListener("click", () => {
      this.showHistory = !this.showHistory;
      hist.setAttribute("aria-checked", String(this.showHistory));
      this.render(true);
    });
  }

  wireZoomAndPan() {
    $("kg-zoom-in").addEventListener("click", () => this.zoomBy(1.22));
    $("kg-zoom-out").addEventListener("click", () => this.zoomBy(1 / 1.22));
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
        this.fitView();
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
      this.graph = await knowledgeApi.graph(true);
    } catch (err) {
      this.notice(err.message);
      this.graph = { available: false, lookback_enabled: false, sessions: [], nodes: [], edges: [], stats: {} };
    }
    this.render(true);
  }

  notice(msg) {
    const n = $("kg-notice");
    n.textContent = msg;
    n.hidden = !msg;
  }

  select(nodeID) {
    this.selectedID = nodeID || "";
    const inspector = $("kg-inspector");
    const wasHidden = inspector.hidden;
    const node = (this.graph.nodes || []).find((n) => n.id === this.selectedID) || null;
    inspector.hidden = !node;
    if (node) {
      renderInspector(
        $("kg-insp-body"),
        node,
        this.graph,
        (id) => {
          if (!this.showHistory) {
            const target = (this.graph.nodes || []).find((n) => n.id === id);
            if (target && target.status === "superseded") {
              this.showHistory = true;
              $("kg-history-toggle").setAttribute("aria-checked", "true");
            }
          }
          this.select(id);
        },
        (entry, action) => this.mutateEntry(entry, action),
      );
    }
    this.render(wasHidden !== inspector.hidden);
  }

  async mutateEntry(node, action) {
    this.notice("");
    try {
      await knowledgeApi.mutateItem(node.session_id, node.entry_id, action);
      await this.refresh();
      const stillPresent = (this.graph.nodes || []).some((n) => n.id === node.id);
      this.select(stillPresent ? node.id : "");
    } catch (err) {
      this.notice(err.message || "Could not update memory entry.");
      this.select(this.selectedID);
    }
  }

  render(refit = false) {
    this.renderStats();
    const filtered = filterGraph(this.graph, this.filterKind, this.showHistory);
    const hasNodes = filtered.nodes.length > 0;
    this.renderEmptyState(hasNodes);
    const svg = $("kg-svg");
    svg.hidden = !hasNodes;
    $("kg-key").hidden = !hasNodes;
    if (!hasNodes) {
      svg.replaceChildren();
      return;
    }
    const { pos, bounds } = computeLayout(filtered.nodes);
    this.lastBounds = bounds;
    const hits = searchMatches(filtered.nodes, filtered.byId, this.query);
    this.drawSVG(svg, filtered.nodes, filtered.edges, pos, hits);
    if (refit) {
      if (!this.fitView()) {
        requestAnimationFrame(() => this.fitView());
      }
    } else {
      this.applyTransform();
    }
  }

  renderStats() {
    const s = this.graph.stats || {};
    const el = $("kg-stats");
    if (!this.graph.available) {
      el.textContent = "Engine offline";
      return;
    }
    if (!s.entries) {
      el.textContent = "No entries yet";
      return;
    }
    const parts = [`${s.products || 0} scopes`, `${s.modules || 0} files`, `${s.active || 0} active`];
    if (s.superseded > 0) {
      parts.push(`${s.superseded} superseded`);
    }
    el.textContent = parts.join(" · ");
  }

  renderEmptyState(hasNodes) {
    const box = $("kg-empty");
    box.hidden = hasNodes;
    if (hasNodes) {
      return;
    }
    const title = $("kg-empty-title");
    const copy = $("kg-empty-copy");
    if (!this.graph.available) {
      title.textContent = "Engine is not running";
      copy.textContent = "Start the Tona engine to inspect decisions, rules, open tasks, and file memory from your sessions.";
    } else if ((this.graph.nodes || []).length > 0) {
      title.textContent = "No nodes match this filter";
      copy.textContent = "Switch back to All or turn on Show history to view superseded entries.";
    } else {
      title.textContent = "No knowledge entries yet";
      copy.textContent = "Decisions, rules, tasks, and file states appear here automatically as you chat with Lookback enabled.";
    }
  }

  drawSVG(svg, nodes, edges, pos, hits) {
    svg.replaceChildren();
    svg.append(buildDefs());
    const vp = svgEl("g", { class: "kg-vp" });
    this.vp = vp;
    vp.append(buildGuideRings());
    const edgeLayer = svgEl("g", { class: "kg-edges" });
    for (const e of edges) {
      const a = pos.get(e.source);
      const b = pos.get(e.target);
      if (a && b) {
        edgeLayer.append(this.buildEdge(e, a, b, hits));
      }
    }
    vp.append(edgeLayer);
    const nodeLayer = svgEl("g", { class: "kg-nodes" });
    for (const n of nodes) {
      const p = pos.get(n.id);
      if (p) {
        nodeLayer.append(this.buildNode(n, p, hits));
      }
    }
    vp.append(nodeLayer);
    svg.append(vp);
  }

  buildEdge(edge, a, b, hits) {
    const isHist = edge.kind === "superseded_by";
    const mx = (a.x + b.x) / 2;
    const my = (a.y + b.y) / 2;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const curve = isHist ? 0.24 : 0.08;
    const cx = mx - dy * curve;
    const cy = my + dx * curve;
    const active = this.selectedID && (edge.source === this.selectedID || edge.target === this.selectedID);
    const dimmed = hits && (!hits.has(edge.source) || !hits.has(edge.target));
    const cls = ["kg-edge", `kg-edge-${edge.kind}`];
    if (active) {
      cls.push("is-active");
    }
    if (dimmed) {
      cls.push("is-dim");
    }
    const attrs = { class: cls.join(" "), d: `M ${a.x} ${a.y} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${b.x} ${b.y}` };
    if (isHist) {
      attrs["marker-end"] = active ? "url(#kg-arrow-active)" : "url(#kg-arrow)";
    }
    return svgEl("path", attrs);
  }

  buildNode(node, p, hits) {
    const cls = ["kg-node", `kg-type-${node.type}`, `kg-kind-${node.kind}`];
    if (node.status === "superseded") {
      cls.push("is-superseded");
    }
    if (node.id === this.selectedID) {
      cls.push("is-selected");
    }
    if (hits && !hits.has(node.id)) {
      cls.push("is-dim");
    }
    const g = svgEl("g", {
      class: cls.join(" "),
      transform: `translate(${p.x}, ${p.y})`,
      tabindex: "0",
      role: "button",
      "aria-label": `${node.kind}: ${node.label}`,
      "data-node-id": node.id,
    });
    const title = svgEl("title");
    title.textContent = node.text ? `${node.label}\n${node.text}` : node.label;
    g.append(title);
    if (node.type === "product") {
      appendProductVisual(g, node);
    } else if (node.type === "module") {
      appendModuleVisual(g, node);
    } else {
      appendEntryVisual(g, node);
    }
    g.addEventListener("click", (ev) => {
      ev.stopPropagation();
      this.select(node.id);
    });
    g.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        this.select(node.id);
      }
    });
    return g;
  }

  zoomBy(factor) {
    const svg = $("kg-svg");
    const rect = svg.getBoundingClientRect();
    const cx = rect.width / 2;
    const cy = rect.height / 2;
    const next = Math.max(0.35, Math.min(2.6, this.view.scale * factor));
    const ratio = next / this.view.scale;
    this.view.tx = cx - (cx - this.view.tx) * ratio;
    this.view.ty = cy - (cy - this.view.ty) * ratio;
    this.view.scale = next;
    this.applyTransform();
  }

  fitView() {
    const svg = $("kg-svg");
    const rect = svg.getBoundingClientRect();
    if (!rect.width || !rect.height) {
      return false;
    }
    const b = this.lastBounds;
    const bw = Math.max(240, b.maxX - b.minX);
    const bh = Math.max(200, b.maxY - b.minY);
    const scale = Math.max(0.24, Math.min(1.12, Math.min((rect.width - 24) / bw, (rect.height - 56) / bh)));
    const midX = (b.minX + b.maxX) / 2;
    const midY = (b.minY + b.maxY) / 2;
    this.view = { scale, tx: rect.width / 2 - midX * scale, ty: (rect.height - 20) / 2 - midY * scale };
    this.applyTransform();
    return true;
  }

  applyTransform() {
    if (this.vp) {
      this.vp.setAttribute("transform", `translate(${this.view.tx.toFixed(1)}, ${this.view.ty.toFixed(1)}) scale(${this.view.scale.toFixed(3)})`);
    }
  }
}

function buildDefs() {
  const defs = svgEl("defs");
  for (const [id, cls] of [["kg-arrow", "kg-arrow-head"], ["kg-arrow-active", "kg-arrow-head is-active"]]) {
    const m = svgEl("marker", { id, viewBox: "0 0 10 10", refX: "9", refY: "5", markerWidth: "6", markerHeight: "6", orient: "auto-start-reverse" });
    m.append(svgEl("path", { class: cls, d: "M 1 2 L 9 5 L 1 8 z" }));
    defs.append(m);
  }
  return defs;
}

function buildGuideRings() {
  const g = svgEl("g", { class: "kg-guides", "aria-hidden": "true" });
  for (const r of [RING_RADII.module, RING_RADII.entry]) {
    g.append(svgEl("circle", { class: "kg-guide", cx: "0", cy: "0", r }));
  }
  return g;
}

function appendProductVisual(g, node) {
  const label = truncate(node.label, 20);
  const w = Math.max(108, label.length * 8.4 + 32);
  g.append(svgEl("rect", { class: "kg-box-product", x: -w / 2, y: -19, width: w, height: 38, rx: 19 }));
  const txt = svgEl("text", { class: "kg-lbl-product", x: 0, y: 5, "text-anchor": "middle" });
  txt.textContent = label;
  g.append(txt);
}

function appendModuleVisual(g, node) {
  const label = truncate(node.label, 22);
  const w = Math.max(96, label.length * 7.2 + 24);
  g.append(svgEl("rect", { class: "kg-box-module", x: -w / 2, y: -14, width: w, height: 28, rx: 7 }));
  const txt = svgEl("text", { class: "kg-lbl-module", x: 0, y: 4, "text-anchor": "middle" });
  txt.textContent = label;
  g.append(txt);
}

function appendEntryVisual(g, node) {
  const raw = node.text || node.label;
  const caption = truncate(raw, 26);
  const idText = node.entry_id || "";
  const w = Math.max(134, Math.min(220, (idText.length + caption.length) * 6.5 + 34));
  g.append(svgEl("rect", { class: "kg-box-entry", x: -w / 2, y: -15, width: w, height: 30, rx: 8 }));
  g.append(svgEl("circle", { class: `kg-dot kg-dot-${node.kind}`, cx: -w / 2 + 12, cy: 0, r: 3.5 }));
  const idEl = svgEl("text", { class: "kg-lbl-id", x: -w / 2 + 22, y: 4 });
  idEl.textContent = idText;
  const txtEl = svgEl("text", { class: "kg-lbl-entry", x: -w / 2 + 26 + idText.length * 6.8, y: 4 });
  txtEl.textContent = truncate(raw, Math.max(12, Math.floor((w - 36 - idText.length * 6.8) / 6.3)));
  g.append(idEl, txtEl);
}
