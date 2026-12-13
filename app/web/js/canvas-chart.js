// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Interactive SVG renderer for Canvas chart widgets (strict CSP: createElementNS only, zero innerHTML or inline styles).
import { createCrosshair, createTooltip, wireDatum } from "./canvas-chart-tip.js";
import { t } from "./i18n.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null && v !== "") {
      node.setAttribute(k, String(v));
    }
  }
  if (text !== undefined) {
    node.textContent = text;
  }
  return node;
}

function div(cls, text) {
  const node = document.createElement("div");
  if (cls) {
    node.className = cls;
  }
  if (text !== undefined) {
    node.textContent = text;
  }
  return node;
}

function clip(s, n) {
  const chars = [...String(s || "").trim()];
  return chars.length <= n ? chars.join("") : `${chars.slice(0, Math.max(1, n - 1)).join("")}…`;
}

function formatNumber(v) {
  if (Math.abs(v) < 1e-9) {
    return "0";
  }
  const neg = v < 0;
  const abs = Math.abs(v);
  const raw = Math.abs(abs - Math.round(abs)) < 1e-6
    ? String(Math.round(abs))
    : abs.toFixed(2).replace(/\.?0+$/, "");
  const [intPart, fracPart] = raw.split(".");
  const grouped = intPart.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  const out = fracPart ? `${grouped}.${fracPart}` : grouped;
  return neg ? `-${out}` : out;
}

function formatValue(v, unit) {
  const num = formatNumber(v);
  if (!unit) {
    return num;
  }
  return unit === "%" ? `${num}%` : `${num} ${unit}`;
}

function formatTick(v) {
  if (Math.abs(v) < 1e-9) {
    return "0";
  }
  const abs = Math.abs(v);
  const trim = (n) => n.toFixed(1).replace(/\.0$/, "");
  if (abs >= 1e9) {
    return `${trim(v / 1e9)}B`;
  }
  if (abs >= 1e6) {
    return `${trim(v / 1e6)}M`;
  }
  if (abs >= 1e4) {
    return `${trim(v / 1e3)}k`;
  }
  return formatNumber(v);
}

function niceNum(x, round) {
  if (x <= 0) {
    return 1;
  }
  const exp = Math.floor(Math.log10(x));
  const frac = x / 10 ** exp;
  let nice = 10;
  if (round) {
    nice = frac < 1.5 ? 1 : frac < 3 ? 2 : frac < 7 ? 5 : 10;
  } else {
    nice = frac <= 1 ? 1 : frac <= 2 ? 2 : frac <= 5 ? 5 : 10;
  }
  return nice * 10 ** exp;
}

function computeScale(series, includeZero) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const s of series) {
    for (const v of s.values || []) {
      if (v < lo) {
        lo = v;
      }
      if (v > hi) {
        hi = v;
      }
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
    lo = 0;
    hi = 1;
  }
  if (includeZero) {
    if (lo > 0) {
      lo = 0;
    }
    if (hi < 0) {
      hi = 0;
    }
  }
  if (hi === lo) {
    hi = hi === 0 ? 1 : hi + Math.abs(hi) * 0.2;
  }
  const span = niceNum(hi - lo, false);
  const step = niceNum(span / 4, true);
  const minVal = Math.floor(lo / step) * step;
  const maxVal = Math.ceil(hi / step) * step;
  const ticks = [];
  for (let t = minVal; t <= maxVal + step * 0.001; t += step) {
    ticks.push(Math.abs(t) < step * 1e-6 ? 0 : t);
  }
  return { min: minVal, max: maxVal, ticks };
}

function seriesClass(idx, custom) {
  return custom ? "" : `chart-s${idx % 6}`;
}

function drawYGrid(svg, sc, lay) {
  const mapY = (v) => lay.y + lay.h - ((v - sc.min) / (sc.max - sc.min || 1)) * lay.h;
  for (const t of sc.ticks) {
    const ty = mapY(t);
    svg.append(svgEl("line", { class: "chart-grid", x1: lay.x, y1: ty.toFixed(1), x2: lay.x + lay.w, y2: ty.toFixed(1) }));
    svg.append(svgEl("text", { class: "chart-tick", x: lay.x - 8, y: (ty + 3.5).toFixed(1), "text-anchor": "end" }, formatTick(t)));
  }
  return mapY;
}

function drawXLabel(svg, cat, x, y, nCats) {
  const lbl = clip(cat, nCats > 6 ? 10 : 14);
  if (nCats > 7) {
    svg.append(svgEl("text", {
      class: "chart-label",
      x: x.toFixed(1),
      y: y.toFixed(1),
      "text-anchor": "end",
      transform: `rotate(-30 ${x.toFixed(1)} ${y.toFixed(1)})`,
    }, lbl));
    return;
  }
  svg.append(svgEl("text", { class: "chart-label", x: x.toFixed(1), y: y.toFixed(1), "text-anchor": "middle" }, lbl));
}

function drawBar(svg, ch, readout) {
  const cats = ch.categories || [];
  const series = ch.series || [];
  const unit = ch.spec?.unit || "";
  const w = 440;
  const h = cats.length > 7 ? 248 : 230;
  const lay = { x: 52, y: 14, w: w - 66, h: h - (cats.length > 7 ? 62 : 42) };
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);

  const sc = computeScale(series, true);
  const mapY = drawYGrid(svg, sc, lay);
  const zeroY = mapY(0);
  svg.append(svgEl("line", { class: "chart-axis", x1: lay.x, y1: zeroY.toFixed(1), x2: lay.x + lay.w, y2: zeroY.toFixed(1) }));

  const groupW = lay.w / Math.max(1, cats.length);
  const pad = groupW * 0.16;
  const barW = Math.max(5, (groupW - 2 * pad) / Math.max(1, series.length) - 2);
  const hits = [];
  cats.forEach((cat, ci) => {
    const gx = lay.x + ci * groupW + pad;
    series.forEach((s, si) => {
      const val = s.values[ci] ?? 0;
      const vy = mapY(val);
      const yTop = Math.min(vy, zeroY);
      const bh = Math.max(1.5, Math.abs(vy - zeroY));
      const bx = gx + si * (barW + 2);
      const attrs = {
        class: `chart-bar ${seriesClass(si, s.custom)}`.trim(),
        x: bx.toFixed(1),
        y: yTop.toFixed(1),
        width: barW.toFixed(1),
        height: bh.toFixed(1),
        rx: "3",
      };
      if (s.custom && s.color) {
        attrs.fill = s.color;
      }
      const rect = svgEl("rect", attrs);
      const valText = formatValue(val, unit);
      const label = `${cat} · ${s.name}: ${valText}`;
      rect.append(svgEl("title", {}, label));
      svg.append(rect);
      hits.push({
        node: rect,
        label,
        tip: {
          x: bx + barW / 2,
          y: yTop + Math.min(bh / 2, 18),
          title: cat,
          rows: [{ label: `${s.name}: ${valText}`, cls: seriesClass(si, s.custom), color: s.custom ? s.color : "", active: true }],
        },
      });
    });
    drawXLabel(svg, cat, lay.x + (ci + 0.5) * groupW, lay.y + lay.h + 17, cats.length);
  });
  const tip = createTooltip(svg, { w, h });
  for (const item of hits) {
    wireDatum(item.node, readout, item.label, () => tip.show(item.tip), () => tip.hide());
  }
}

function drawLine(svg, ch, readout) {
  const cats = ch.categories || [];
  const series = ch.series || [];
  const unit = ch.spec?.unit || "";
  const w = 440;
  const h = cats.length > 7 ? 248 : 230;
  const lay = { x: 52, y: 14, w: w - 68, h: h - (cats.length > 7 ? 62 : 42) };
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);

  const sc = computeScale(series, false);
  const mapY = drawYGrid(svg, sc, lay);
  svg.append(svgEl("line", { class: "chart-axis", x1: lay.x, y1: lay.y + lay.h, x2: lay.x + lay.w, y2: lay.y + lay.h }));
  const crosshair = createCrosshair(svg, lay);

  const xAt = (i) => (cats.length <= 1 ? lay.x + lay.w / 2 : lay.x + (i * lay.w) / (cats.length - 1));
  const hits = [];
  series.forEach((s, si) => {
    const pts = (s.values || []).map((v, ci) => `${xAt(ci).toFixed(1)},${mapY(v).toFixed(1)}`).join(" ");
    const lineAttrs = { class: `chart-line ${seriesClass(si, s.custom)}`.trim(), points: pts };
    if (s.custom && s.color) {
      lineAttrs.stroke = s.color;
    }
    svg.append(svgEl("polyline", lineAttrs));
    (s.values || []).forEach((val, ci) => {
      const cx = xAt(ci);
      const cy = mapY(val);
      const attrs = {
        class: `chart-point ${seriesClass(si, s.custom)}`.trim(),
        cx: cx.toFixed(1),
        cy: cy.toFixed(1),
        r: "3.8",
      };
      if (s.custom && s.color) {
        attrs.fill = s.color;
      }
      const pt = svgEl("circle", attrs);
      const label = `${cats[ci]} · ${s.name}: ${formatValue(val, unit)}`;
      pt.append(svgEl("title", {}, label));
      svg.append(pt);
      const rows = series.map((ser, idx) => ({
        label: `${ser.name}: ${formatValue(ser.values?.[ci] ?? 0, unit)}`,
        cls: seriesClass(idx, ser.custom),
        color: ser.custom ? ser.color : "",
        active: idx === si,
      }));
      hits.push({ node: pt, label, tip: { x: cx, y: cy, title: cats[ci], rows, crosshairX: cx } });
    });
  });
  cats.forEach((cat, ci) => drawXLabel(svg, cat, xAt(ci), lay.y + lay.h + 17, cats.length));
  const tip = createTooltip(svg, { w, h }, crosshair);
  for (const item of hits) {
    wireDatum(item.node, readout, item.label, () => tip.show(item.tip), () => tip.hide());
  }
}

function drawHorizontalBar(svg, ch, readout) {
  const cats = ch.categories || [];
  const series = ch.series || [];
  const unit = ch.spec?.unit || "";
  const w = 440;
  const rowH = Math.max(26, series.length * 13 + 12);
  const h = Math.max(170, Math.min(540, 44 + cats.length * rowH));
  const maxLen = Math.max(5, ...cats.map((c) => [...c].length));
  const left = Math.min(132, Math.max(66, maxLen * 6.4 + 14));
  const lay = { x: left, y: 10, w: w - left - 48, h: h - 38 };
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);

  const sc = computeScale(series, true);
  const mapX = (v) => lay.x + ((v - sc.min) / (sc.max - sc.min || 1)) * lay.w;
  for (const t of sc.ticks) {
    const tx = mapX(t);
    svg.append(svgEl("line", { class: "chart-grid", x1: tx.toFixed(1), y1: lay.y, x2: tx.toFixed(1), y2: lay.y + lay.h }));
    svg.append(svgEl("text", { class: "chart-tick", x: tx.toFixed(1), y: (lay.y + lay.h + 16).toFixed(1), "text-anchor": "middle" }, formatTick(t)));
  }
  const zeroX = mapX(0);
  svg.append(svgEl("line", { class: "chart-axis", x1: zeroX.toFixed(1), y1: lay.y, x2: zeroX.toFixed(1), y2: lay.y + lay.h }));

  const groupH = lay.h / Math.max(1, cats.length);
  const pad = groupH * 0.16;
  const barH = Math.max(6, (groupH - 2 * pad) / Math.max(1, series.length) - 2);
  const hits = [];
  cats.forEach((cat, ci) => {
    const gy = lay.y + ci * groupH + pad;
    const midY = lay.y + (ci + 0.5) * groupH + 3.5;
    svg.append(svgEl("text", { class: "chart-label", x: lay.x - 8, y: midY.toFixed(1), "text-anchor": "end" }, clip(cat, 18)));
    series.forEach((s, si) => {
      const val = s.values[ci] ?? 0;
      const vx = mapX(val);
      const xLeft = Math.min(vx, zeroX);
      const bw = Math.max(1.5, Math.abs(vx - zeroX));
      const by = gy + si * (barH + 2);
      const attrs = {
        class: `chart-bar ${seriesClass(si, s.custom)}`.trim(),
        x: xLeft.toFixed(1),
        y: by.toFixed(1),
        width: bw.toFixed(1),
        height: barH.toFixed(1),
        rx: "3",
      };
      if (s.custom && s.color) {
        attrs.fill = s.color;
      }
      const rect = svgEl("rect", attrs);
      const valText = formatValue(val, unit);
      const label = `${cat} · ${s.name}: ${valText}`;
      rect.append(svgEl("title", {}, label));
      svg.append(rect);
      hits.push({
        node: rect,
        label,
        tip: {
          x: xLeft + bw,
          y: by + barH / 2,
          title: cat,
          rows: [{ label: `${s.name}: ${valText}`, cls: seriesClass(si, s.custom), color: s.custom ? s.color : "", active: true }],
        },
      });
      if (series.length <= 2) {
        svg.append(svgEl("text", {
          class: "chart-val",
          x: (xLeft + bw + 5).toFixed(1),
          y: (by + barH * 0.78).toFixed(1),
        }, formatTick(val)));
      }
    });
  });
  const tip = createTooltip(svg, { w, h });
  for (const item of hits) {
    wireDatum(item.node, readout, item.label, () => tip.show(item.tip), () => tip.hide());
  }
}

function buildLegend(series) {
  const legend = div("chart-legend");
  series.forEach((s, idx) => {
    const item = document.createElement("span");
    item.className = "chart-legend-item";
    const sw = svgEl("svg", { class: "chart-swatch", viewBox: "0 0 10 10", "aria-hidden": "true" });
    const rectAttrs = { x: "0", y: "0", width: "10", height: "10", rx: "2" };
    if (s.custom && s.color) {
      rectAttrs.fill = s.color;
    } else {
      rectAttrs.class = seriesClass(idx, false);
    }
    sw.append(svgEl("rect", rectAttrs));
    const name = document.createElement("span");
    name.textContent = s.name;
    item.append(sw, name);
    legend.append(item);
  });
  return legend;
}

function attribution(ch) {
  const parts = [];
  if (ch.spec?.file) {
    parts.push(ch.spec.sheet ? `${ch.spec.file} · ${ch.spec.sheet}` : ch.spec.file);
  }
  if (ch.filter_text) {
    parts.push(ch.filter_text);
  }
  if (ch.spec?.unit) {
    parts.push(ch.spec.unit);
  }
  return parts.join(" · ");
}

export function renderChartWidget(w, handlers = {}) {
  const ch = w.content?.chart;
  const box = div("chart-box");
  if (!ch) {
    box.append(div("muted small", t("canvas.chart_unavailable")));
    return box;
  }

  const top = div("chart-top");
  if ((ch.series || []).length > 1) {
    top.append(buildLegend(ch.series));
  }
  const readout = document.createElement("span");
  readout.className = "chart-readout";
  readout.setAttribute("aria-live", "polite");
  top.append(readout);
  box.append(top);

  const plot = div("chart-plot");
  const svg = svgEl("svg", { class: "chart-svg", role: "img", "aria-label": w.title || t("canvas.chart_default_title") });
  const kind = ch.spec?.kind || "bar";
  if (kind === "line") {
    drawLine(svg, ch, readout);
  } else if (kind === "horizontal_bar") {
    drawHorizontalBar(svg, ch, readout);
  } else {
    drawBar(svg, ch, readout);
  }
  plot.append(svg);
  box.append(plot);

  const foot = div("chart-foot");
  const attr = attribution(ch);
  if (attr) {
    foot.append(div("chart-attr", attr));
  }
  const acts = div("chart-acts");
  const buttons = [
    ["SVG", () => handlers.onExportSVG?.(w)],
    ["PNG", () => handlers.onExportPNG?.(w)],
    [t("canvas.chart_insert_note"), () => handlers.onInsertNote?.(w)],
  ];
  for (const [label, run] of buttons) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "textlink";
    btn.textContent = label;
    btn.addEventListener("click", run);
    acts.append(btn);
  }
  foot.append(acts);
  box.append(foot);
  return box;
}
