// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deterministic concentric radial layout, filtering, search matching, and bi-temporal history chain traversal (#113).

export const RING_RADII = { product: 115, module: 265, entry: 430, entryOuter: 495 };

export const KIND_META = {
  scope: { label: "Scope", group: "product" },
  file: { label: "File", group: "files" },
  decision: { label: "Decision", group: "decisions" },
  rule: { label: "Rule", group: "rules" },
  goal: { label: "Goal", group: "decisions" },
  open_task: { label: "Open task", group: "tasks" },
  fact: { label: "Fact", group: "decisions" },
  file_state: { label: "File state", group: "files" },
};

// filterGraph applies the active kind chip and Show history switch while preserving ancestor scopes and modules.
export function filterGraph(graph, filterKind, showHistory) {
  const byId = new Map((graph.nodes || []).map((n) => [n.id, n]));
  const keep = new Set();
  for (const n of graph.nodes || []) {
    if (n.type === "entry") {
      if (!showHistory && n.status === "superseded") {
        continue;
      }
      if (!matchesFilterKind(n, filterKind)) {
        continue;
      }
      keep.add(n.id);
      addAncestors(n, byId, keep);
    } else if (filterKind === "all" || (filterKind === "files" && n.type === "module")) {
      keep.add(n.id);
      addAncestors(n, byId, keep);
    }
  }
  const nodes = (graph.nodes || []).filter((n) => keep.has(n.id));
  const edges = (graph.edges || []).filter((e) => {
    if (!keep.has(e.source) || !keep.has(e.target)) {
      return false;
    }
    if (!showHistory && e.kind === "superseded_by") {
      return false;
    }
    return true;
  });
  return { nodes, edges, byId };
}

function matchesFilterKind(node, filterKind) {
  switch (filterKind) {
    case "all":
      return true;
    case "decisions":
      return node.kind === "decision" || node.kind === "goal" || node.kind === "fact";
    case "rules":
      return node.kind === "rule";
    case "tasks":
      return node.kind === "open_task";
    case "files":
      return node.kind === "file_state" || (node.files && node.files.length > 0);
    default:
      return true;
  }
}

function addAncestors(node, byId, keep) {
  let cur = node;
  for (let i = 0; i < 4 && cur; i++) {
    if (cur.parent_id && byId.has(cur.parent_id)) {
      keep.add(cur.parent_id);
      cur = byId.get(cur.parent_id);
    } else if (cur.product_id && byId.has(cur.product_id)) {
      keep.add(cur.product_id);
      break;
    } else {
      break;
    }
  }
}

// searchMatches returns the set of matching node IDs and their ancestor IDs for highlight dimming.
export function searchMatches(nodes, byId, query) {
  const q = (query || "").trim().toLowerCase();
  if (!q) {
    return null;
  }
  const hits = new Set();
  for (const n of nodes) {
    const hay = [n.entry_id, n.label, n.text, n.scope, n.kind, n.reason, ...(n.files || []), ...(n.anchors || [])]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();
    if (hay.includes(q)) {
      hits.add(n.id);
      addAncestors(n, byId, hits);
    }
  }
  return hits;
}

// computeLayout assigns deterministic concentric radial coordinates (Ring 0 products, Ring 1 modules, Ring 2 entries).
export function computeLayout(nodes) {
  const products = nodes.filter((n) => n.ring === 0);
  const modules = nodes.filter((n) => n.ring === 1);
  const entries = nodes.filter((n) => n.ring === 2);
  const pos = new Map();
  if (products.length === 0) {
    return { pos, bounds: { minX: -320, minY: -240, maxX: 320, maxY: 240 } };
  }

  const modByProd = groupBy(modules, (m) => m.product_id || m.parent_id);
  const entByParent = groupBy(entries, (e) => e.parent_id || e.product_id);
  const weights = products.map((p) => countLeaves(p.id, modByProd, entByParent));
  const totalWeight = weights.reduce((a, b) => a + b, 0) || 1;
  const prodR = products.length === 1 ? 0 : products.length <= 3 ? RING_RADII.product : RING_RADII.product + 30;

  let cursor = -Math.PI / 2;
  products.forEach((prod, idx) => {
    const span = (weights[idx] / totalWeight) * Math.PI * 2;
    const mid = cursor + span / 2;
    pos.set(prod.id, polar(prodR, mid));
    layoutProductSector(prod.id, cursor, span, modByProd, entByParent, pos);
    cursor += span;
  });

  return { pos, bounds: computeBounds(pos) };
}

function layoutProductSector(prodID, startAngle, span, modByProd, entByParent, pos) {
  const mods = modByProd.get(prodID) || [];
  const direct = entByParent.get(prodID) || [];
  const groups = mods.map((m) => ({ node: m, entries: entByParent.get(m.id) || [] }));
  const totalSlots = Math.max(1, groups.reduce((s, g) => s + Math.max(1, g.entries.length), 0) + direct.length);
  const pad = Math.min(0.14, span * 0.08);
  let ang = startAngle + pad;
  const usable = Math.max(0.1, span - pad * 2);

  for (const g of groups) {
    const gSpan = (Math.max(1, g.entries.length) / totalSlots) * usable;
    const mMid = ang + gSpan / 2;
    pos.set(g.node.id, polar(RING_RADII.module, mMid));
    placeEntryArc(g.entries, ang, gSpan, pos);
    ang += gSpan;
  }
  if (direct.length > 0) {
    const dSpan = (direct.length / totalSlots) * usable;
    placeEntryArc(direct, ang, dSpan, pos);
  }
}

function placeEntryArc(list, start, span, pos) {
  const n = list.length;
  for (let i = 0; i < n; i++) {
    const a = start + ((i + 0.5) / n) * span;
    const r = n >= 3 && i % 2 === 1 ? RING_RADII.entryOuter : RING_RADII.entry;
    pos.set(list[i].id, polar(r, a));
  }
}

function countLeaves(prodID, modByProd, entByParent) {
  const mods = modByProd.get(prodID) || [];
  let count = (entByParent.get(prodID) || []).length;
  for (const m of mods) {
    count += Math.max(1, (entByParent.get(m.id) || []).length);
  }
  return Math.max(1.2, count);
}

function groupBy(list, keyFn) {
  const map = new Map();
  for (const item of list) {
    const k = keyFn(item);
    if (!map.has(k)) {
      map.set(k, []);
    }
    map.get(k).push(item);
  }
  return map;
}

function polar(r, angle) {
  return { x: Math.round(Math.cos(angle) * r * 10) / 10, y: Math.round(Math.sin(angle) * r * 10) / 10, angle };
}

function computeBounds(pos) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of pos.values()) {
    minX = Math.min(minX, p.x);
    minY = Math.min(minY, p.y);
    maxX = Math.max(maxX, p.x);
    maxY = Math.max(maxY, p.y);
  }
  if (!Number.isFinite(minX)) {
    return { minX: -320, minY: -240, maxX: 320, maxY: 240 };
  }
  return { minX: minX - 150, minY: minY - 90, maxX: maxX + 150, maxY: maxY + 90 };
}

// buildHistoryChain returns the ordered bi-temporal replacement chain (oldest -> newest) containing nodeID.
export function buildHistoryChain(nodeID, allNodes) {
  const byId = new Map((allNodes || []).map((n) => [n.id, n]));
  const prevOf = new Map();
  for (const n of allNodes || []) {
    if (n.superseded_by_node && byId.has(n.superseded_by_node)) {
      prevOf.set(n.superseded_by_node, n.id);
    }
  }
  let head = nodeID;
  const guard = new Set([head]);
  while (prevOf.has(head) && !guard.has(prevOf.get(head))) {
    head = prevOf.get(head);
    guard.add(head);
  }
  const chain = [];
  const seen = new Set();
  let cur = head;
  while (cur && byId.has(cur) && !seen.has(cur)) {
    seen.add(cur);
    const node = byId.get(cur);
    chain.push(node);
    cur = node.superseded_by_node || "";
  }
  return chain;
}
