// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure DOM and SVG renderers for the Knowledge Graph canvas, sidebar directory, and Index view (#638).
import { CARD_HEIGHT, KIND_LABELS, sourceCountLabel, truncateText } from "./graph-layout.js";

const SVG_NS = "http://www.w3.org/2000/svg";

export function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) {
      node.setAttribute(k, String(v));
    }
  }
  return node;
}

// renderSideList populates the left directory list with source counts and hover/click hooks.
export function renderSideList(host, entities, selectedID, { onSelect, onHover }) {
  host.replaceChildren();
  for (const ent of entities) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "kg-ent-row";
    btn.dataset.entityId = ent.id;
    btn.setAttribute("aria-current", ent.id === selectedID ? "true" : "false");
    const name = document.createElement("span");
    name.className = "kg-ent-name";
    name.textContent = ent.name;
    const cnt = document.createElement("span");
    cnt.className = "kg-ent-meta";
    cnt.textContent = String(ent.source_count || 0);
    btn.append(name, cnt);
    btn.addEventListener("click", () => onSelect(ent.id));
    btn.addEventListener("mouseenter", () => onHover(ent.id));
    btn.addEventListener("mouseleave", () => onHover(""));
    host.append(btn);
  }
}

// renderIndexList populates the clean directory view (and phone default).
export function renderIndexList(host, entities, totalCount, selectedID, onSelect) {
  host.replaceChildren();
  if (entities.length === 0) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = totalCount > 0
      ? "No topics match this filter."
      : "No knowledge topics yet. Add notes, documents, or chats, then rebuild.";
    host.append(empty);
    return;
  }
  for (const ent of entities) {
    const row = document.createElement("button");
    row.type = "button";
    row.className = "kg-index-row";
    row.dataset.entityId = ent.id;
    row.setAttribute("aria-current", ent.id === selectedID ? "true" : "false");
    const top = document.createElement("div");
    top.className = "kg-index-top";
    const nm = document.createElement("span");
    nm.className = "kg-index-name";
    nm.textContent = ent.name;
    const kd = document.createElement("span");
    kd.className = "kg-index-kind";
    kd.textContent = `${KIND_LABELS[ent.kind] || ent.kind} · ${sourceCountLabel(ent.source_count)}`;
    top.append(nm, kd);
    const desc = document.createElement("div");
    desc.className = "kg-index-desc";
    desc.textContent = ent.summary || "";
    row.append(top, desc);
    row.addEventListener("click", () => onSelect(ent.id));
    host.append(row);
  }
}

// drawGraphSVG builds the SVG viewport group with curved edges, pill labels, and elevated entity cards.
export function drawGraphSVG(svg, visible, edgeGeom, pos, { onToggleSelect, onHover }) {
  svg.replaceChildren();
  const vp = svgEl("g", { class: "kg-vp" });
  const edgeLayer = svgEl("g", { class: "kg-edges" });
  const labelLayer = svgEl("g", { class: "kg-edge-labels" });
  for (const g of edgeGeom) {
    edgeLayer.append(svgEl("path", {
      class: "kg-edge-path",
      d: g.d,
      "data-from": g.edge.from_id,
      "data-to": g.edge.to_id,
    }));
    labelLayer.append(svgEl("rect", {
      class: "kg-edge-pill",
      x: (g.lx - g.pillW / 2).toFixed(1),
      y: (g.ly - 10).toFixed(1),
      width: g.pillW,
      height: 19,
      rx: 5,
      "data-from": g.edge.from_id,
      "data-to": g.edge.to_id,
    }));
    const lbl = svgEl("text", {
      class: "kg-edge-label",
      x: g.lx.toFixed(1),
      y: (g.ly + 3.5).toFixed(1),
      "text-anchor": "middle",
      "data-from": g.edge.from_id,
      "data-to": g.edge.to_id,
    });
    lbl.textContent = g.label;
    labelLayer.append(lbl);
  }
  vp.append(edgeLayer, labelLayer);

  const nodeLayer = svgEl("g", { class: "kg-nodes" });
  for (const ent of visible) {
    const p = pos.get(ent.id);
    if (p) {
      nodeLayer.append(buildNodeCard(ent, p, onToggleSelect, onHover));
    }
  }
  vp.append(nodeLayer);
  svg.append(vp);
  return vp;
}

function buildNodeCard(ent, p, onToggleSelect, onHover) {
  const g = svgEl("g", {
    class: "kg-node",
    transform: `translate(${(p.x - p.w / 2).toFixed(1)}, ${(p.y - CARD_HEIGHT / 2).toFixed(1)})`,
    tabindex: "0",
    role: "button",
    "aria-label": `${KIND_LABELS[ent.kind] || ent.kind}: ${ent.name}`,
    "data-node-id": ent.id,
  });
  g.append(svgEl("rect", { class: "kg-node-card", width: p.w, height: CARD_HEIGHT, rx: 10 }));
  g.append(svgEl("circle", { class: `kg-dot-${ent.kind}`, cx: 16, cy: 20, r: 4 }));
  const title = svgEl("text", { class: "kg-node-title", x: 28, y: 24 });
  title.textContent = truncateText(ent.name, 26);
  const kind = svgEl("text", { class: "kg-node-kind", x: 28, y: 40 });
  kind.textContent = `${KIND_LABELS[ent.kind] || ent.kind} · ${sourceCountLabel(ent.source_count)}`;
  g.append(title, kind);

  g.addEventListener("click", (ev) => {
    ev.stopPropagation();
    onToggleSelect(ent.id);
  });
  g.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      onToggleSelect(ent.id);
    }
  });
  g.addEventListener("mouseenter", () => onHover(ent.id));
  g.addEventListener("mouseleave", () => onHover(""));
  return g;
}
