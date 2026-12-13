// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deterministic non-overlapping card layout, kind metadata, and filtering for the Knowledge Graph (#638).
import { t } from "./i18n.js";

const KIND_KEYS = {
  org: "knowledge.kind_org",
  person: "knowledge.kind_person",
  system: "knowledge.kind_system",
  decision: "knowledge.kind_decision",
  topic: "knowledge.kind_topic",
};

const SOURCE_KIND_KEYS = {
  note: "knowledge.source_note",
  document: "knowledge.source_document",
  chat: "knowledge.source_chat",
  source: "knowledge.source_source",
  audio: "knowledge.source_audio",
};

export function kindLabel(kind) {
  const key = KIND_KEYS[kind];
  if (key) return t(key);
  return kind || t("knowledge.kind_topic");
}

export function sourceKindLabel(kind) {
  const key = SOURCE_KIND_KEYS[kind];
  if (key) return t(key);
  return kind || t("knowledge.source_source");
}

export const CARD_HEIGHT = 52;

export function truncateText(s, maxLen) {
  const text = (s || "").trim();
  return text.length > maxLen ? `${text.slice(0, maxLen - 1)}…` : text;
}

export function cardWidth(name) {
  const shown = truncateText(name, 26);
  return Math.max(168, Math.min(234, Math.round(shown.length * 7.4 + 50)));
}

export function sourceCountLabel(n) {
  const count = Number(n) || 0;
  return count === 1 ? t("knowledge.source_count_one") : t("knowledge.source_count_other", { count });
}

export function filterEntities(entities, edges, filterKind, query) {
  const q = (query || "").trim().toLowerCase();
  const visible = (entities || []).filter((e) => {
    if (filterKind && filterKind !== "all" && e.kind !== filterKind) {
      return false;
    }
    if (!q) {
      return true;
    }
    const kindLbl = kindLabel(e.kind);
    const hay = `${e.name || ""} ${e.summary || ""} ${kindLbl}`.toLowerCase();
    return hay.includes(q);
  });
  const visIds = new Set(visible.map((e) => e.id));
  const visEdges = (edges || []).filter((ed) => visIds.has(ed.from_id) && visIds.has(ed.to_id));
  return { entities: visible, edges: visEdges, visIds };
}

export function neighborSet(id, edges) {
  const set = new Set([id]);
  for (const e of edges || []) {
    if (e.from_id === id) {
      set.add(e.to_id);
    }
    if (e.to_id === id) {
      set.add(e.from_id);
    }
  }
  return set;
}

// computeEntityLayout packs connected clusters cleanly on top and standalone topics in a calm grid below.
export function computeEntityLayout(entities, edges) {
  const pos = new Map();
  const list = entities || [];
  if (list.length === 0) {
    return { pos, bounds: { minX: -320, minY: -220, maxX: 320, maxY: 220 } };
  }
  const adj = buildAdjacency(list, edges || []);
  const { clusters, singles } = splitComponents(list, adj);
  const nextY = placeClusters(clusters, adj, pos);
  placeSinglesGrid(singles, nextY, pos);
  separateOverlaps(list, pos);
  return { pos, bounds: computeBounds(pos) };
}

function buildAdjacency(entities, edges) {
  const adj = new Map();
  for (const e of entities) {
    adj.set(e.id, new Set());
  }
  for (const ed of edges) {
    if (adj.has(ed.from_id) && adj.has(ed.to_id)) {
      adj.get(ed.from_id).add(ed.to_id);
      adj.get(ed.to_id).add(ed.from_id);
    }
  }
  return adj;
}

function compareRank(a, b, adj) {
  if (Boolean(a.pinned) !== Boolean(b.pinned)) {
    return a.pinned ? -1 : 1;
  }
  const da = adj.get(a.id)?.size || 0;
  const db = adj.get(b.id)?.size || 0;
  if (da !== db) {
    return db - da;
  }
  if ((a.source_count || 0) !== (b.source_count || 0)) {
    return (b.source_count || 0) - (a.source_count || 0);
  }
  return (a.name || "").localeCompare(b.name || "");
}

function splitComponents(list, adj) {
  const byId = new Map(list.map((e) => [e.id, e]));
  const seen = new Set();
  const clusters = [];
  const singles = [];
  const sorted = [...list].sort((a, b) => compareRank(a, b, adj));
  for (const start of sorted) {
    if (seen.has(start.id)) {
      continue;
    }
    const comp = [];
    const queue = [start];
    seen.add(start.id);
    while (queue.length > 0) {
      const cur = queue.shift();
      comp.push(cur);
      for (const nbID of adj.get(cur.id) || []) {
        if (!seen.has(nbID) && byId.has(nbID)) {
          seen.add(nbID);
          queue.push(byId.get(nbID));
        }
      }
    }
    comp.sort((a, b) => compareRank(a, b, adj));
    if (comp.length === 1) {
      singles.push(comp[0]);
    } else {
      clusters.push(comp);
    }
  }
  clusters.sort((a, b) => b.length - a.length);
  return { clusters, singles };
}

function layoutOneCluster(comp, adj) {
  const local = new Map();
  const hub = comp[0];
  local.set(hub.id, { x: 0, y: 0, w: cardWidth(hub.name), h: CARD_HEIGHT });
  if (comp.length === 2) {
    const second = comp[1];
    local.set(second.id, { x: 280, y: 0, w: cardWidth(second.name), h: CARD_HEIGHT });
    return local;
  }
  const ring1 = comp.slice(1).filter((e) => adj.get(hub.id)?.has(e.id));
  const rest = comp.slice(1).filter((e) => !adj.get(hub.id)?.has(e.id));
  const rx = ring1.length <= 3 ? 250 : 290;
  const ry = ring1.length <= 3 ? 118 : 155;
  ring1.forEach((node, i) => {
    const ang = -Math.PI / 2 + (i / Math.max(1, ring1.length)) * Math.PI * 2;
    local.set(node.id, {
      x: Math.round(Math.cos(ang) * rx),
      y: Math.round(Math.sin(ang) * ry),
      w: cardWidth(node.name),
      h: CARD_HEIGHT,
    });
  });
  rest.forEach((node, i) => {
    const ang = -Math.PI / 4 + (i / Math.max(1, rest.length)) * Math.PI * 2;
    local.set(node.id, {
      x: Math.round(Math.cos(ang) * (rx + 210)),
      y: Math.round(Math.sin(ang) * (ry + 115)),
      w: cardWidth(node.name),
      h: CARD_HEIGHT,
    });
  });
  return local;
}

function boxOf(map) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of map.values()) {
    minX = Math.min(minX, p.x - p.w / 2);
    maxX = Math.max(maxX, p.x + p.w / 2);
    minY = Math.min(minY, p.y - p.h / 2);
    maxY = Math.max(maxY, p.y + p.h / 2);
  }
  return { minX, minY, maxX, maxY, w: maxX - minX, h: maxY - minY };
}

function placeClusters(clusters, adj, pos) {
  let curX = 0;
  let curY = 0;
  let rowH = 0;
  const maxRowW = 960;
  const gapX = 72;
  const gapY = 64;
  for (const comp of clusters) {
    const local = layoutOneCluster(comp, adj);
    const b = boxOf(local);
    if (curX > 0 && curX + b.w > maxRowW) {
      curX = 0;
      curY += rowH + gapY;
      rowH = 0;
    }
    const ox = curX - b.minX;
    const oy = curY - b.minY;
    for (const [id, p] of local.entries()) {
      pos.set(id, { x: Math.round(p.x + ox), y: Math.round(p.y + oy), w: p.w, h: p.h });
    }
    curX += b.w + gapX;
    rowH = Math.max(rowH, b.h);
  }
  return clusters.length > 0 ? curY + rowH + 64 : 0;
}

function placeSinglesGrid(singles, startY, pos) {
  if (singles.length === 0) {
    return;
  }
  const cols = singles.length <= 4 ? singles.length : Math.min(4, Math.ceil(Math.sqrt(singles.length)));
  const cellW = 248;
  const cellH = 84;
  singles.forEach((node, i) => {
    const col = i % cols;
    const row = Math.floor(i / cols);
    pos.set(node.id, {
      x: Math.round(col * cellW + cellW / 2),
      y: Math.round(startY + row * cellH + CARD_HEIGHT / 2),
      w: cardWidth(node.name),
      h: CARD_HEIGHT,
    });
  });
}

function resolveCardOverlap(a, b, padX, padY) {
  const ovX = (a.w + b.w) / 2 + padX - Math.abs(b.x - a.x);
  const ovY = (a.h + b.h) / 2 + padY - Math.abs(b.y - a.y);
  if (ovX <= 0 || ovY <= 0) {
    return false;
  }
  if (ovX < ovY) {
    const shift = (ovX / 2 + 1) * (b.x >= a.x ? 1 : -1);
    b.x += shift;
    a.x -= shift;
  } else {
    const shift = (ovY / 2 + 1) * (b.y >= a.y ? 1 : -1);
    b.y += shift;
    a.y -= shift;
  }
  return true;
}

function buildSpatialGrid(cards, cellW, cellH) {
  const grid = new Map();
  for (let i = 0; i < cards.length; i++) {
    const p = cards[i];
    const key = `${Math.floor(p.x / cellW)},${Math.floor(p.y / cellH)}`;
    let bucket = grid.get(key);
    if (!bucket) {
      bucket = [];
      grid.set(key, bucket);
    }
    bucket.push(i);
  }
  return grid;
}

function separateCardNeighbors(i, cards, grid, cfg) {
  const a = cards[i];
  const cx = Math.floor(a.x / cfg.cellW);
  const cy = Math.floor(a.y / cfg.cellH);
  let moved = false;
  for (let dx = -1; dx <= 1; dx++) {
    for (let dy = -1; dy <= 1; dy++) {
      const bucket = grid.get(`${cx + dx},${cy + dy}`);
      if (!bucket) {
        continue;
      }
      for (const j of bucket) {
        if (j > i && resolveCardOverlap(a, cards[j], cfg.padX, cfg.padY)) {
          moved = true;
        }
      }
    }
  }
  return moved;
}

// separateOverlaps resolves any remaining card collisions with a spatial grid hash (O(N) average per pass).
function separateOverlaps(list, pos) {
  // cellW >= max cardWidth (234) + padX (34); cellH >= CARD_HEIGHT (52) + padY (32)
  const cfg = { padX: 34, padY: 32, cellW: 280, cellH: 96 };
  const cards = list.map((item) => pos.get(item.id));
  for (let iter = 0; iter < 24; iter++) {
    const grid = buildSpatialGrid(cards, cfg.cellW, cfg.cellH);
    let moved = false;
    for (let i = 0; i < cards.length; i++) {
      if (separateCardNeighbors(i, cards, grid, cfg)) {
        moved = true;
      }
    }
    if (!moved) {
      break;
    }
  }
}

function computeBounds(pos) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of pos.values()) {
    minX = Math.min(minX, p.x - p.w / 2);
    maxX = Math.max(maxX, p.x + p.w / 2);
    minY = Math.min(minY, p.y - p.h / 2);
    maxY = Math.max(maxY, p.y + p.h / 2);
  }
  if (!Number.isFinite(minX)) {
    return { minX: -320, minY: -220, maxX: 320, maxY: 220 };
  }
  return { minX: minX - 40, minY: minY - 36, maxX: maxX + 40, maxY: maxY + 48 };
}

// computeEdgeGeometry calculates a calm quadratic curve and non-overlapping label midpoint for each edge.
export function computeEdgeGeometry(edges, pos) {
  const placedLabels = [];
  return (edges || []).map((e) => {
    const a = pos.get(e.from_id);
    const b = pos.get(e.to_id);
    if (!a || !b) {
      return null;
    }
    const baseBend = Math.abs(a.y - b.y) < 36 ? 24 : 14;
    const mx = (a.x + b.x) / 2;
    const my = (a.y + b.y) / 2 - baseBend;
    let lx = (a.x + 2 * mx + b.x) / 4;
    let ly = (a.y + 2 * my + b.y) / 4;
    const label = truncateText(e.label || t("knowledge.edge_related"), 22);
    const pillW = Math.max(48, Math.round(label.length * 6.4 + 14));
    for (let step = 0; step < 6; step++) {
      if (!labelCollides(lx, ly, pillW, placedLabels)) {
        break;
      }
      ly += step % 2 === 0 ? 22 : -22 * (Math.floor(step / 2) + 1);
    }
    placedLabels.push({ x: lx, y: ly, w: pillW });
    return { edge: e, d: `M ${a.x} ${a.y} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${b.x} ${b.y}`, lx, ly, pillW, label };
  }).filter(Boolean);
}

function labelCollides(x, y, w, list) {
  for (const other of list) {
    if (Math.abs(x - other.x) < (w + other.w) / 2 + 8 && Math.abs(y - other.y) < 22) {
      return true;
    }
  }
  return false;
}
