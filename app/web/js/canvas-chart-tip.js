// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure-SVG floating hover tooltip and vertical crosshair for Canvas charts (strict CSP: createElementNS + textContent only).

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

export function createCrosshair(svg, lay) {
  const line = svgEl("line", {
    class: "chart-crosshair",
    x1: lay.x.toFixed(1),
    y1: lay.y.toFixed(1),
    x2: lay.x.toFixed(1),
    y2: (lay.y + lay.h).toFixed(1),
    hidden: "true",
  });
  svg.append(line);
  return line;
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function tooltipCoords(x, y, boxW, boxH, bounds) {
  let tx = x + 12;
  if (tx + boxW > bounds.w - 4) {
    tx = x - 12 - boxW;
  }
  tx = clamp(tx, 4, Math.max(4, bounds.w - boxW - 4));
  let ty = y - boxH - 10;
  if (ty < 4) {
    ty = y + 12;
  }
  ty = clamp(ty, 4, Math.max(4, bounds.h - boxH - 4));
  return { tx, ty };
}

// createTooltip appends a reusable pure-SVG tooltip group (rendered last so it stays on top of bars/points).
export function createTooltip(svg, bounds, crosshair = null) {
  const g = svgEl("g", { class: "chart-tip", "aria-hidden": "true", hidden: "true" });
  const bg = svgEl("rect", { class: "chart-tip-bg", x: "0", y: "0", width: "100", height: "40", rx: "6" });
  const body = svgEl("g", { class: "chart-tip-body" });
  g.append(bg, body);
  svg.append(g);

  const show = ({ x, y, title, rows, crosshairX }) => {
    const items = rows || [];
    const longest = Math.max(
      [...String(title || "")].length,
      ...items.map((r) => [...String(r.label || "")].length + 2),
    );
    const boxW = clamp(Math.round(longest * 6.4 + 22), 92, 224);
    const boxH = 22 + items.length * 16 + 4;
    bg.setAttribute("width", String(boxW));
    bg.setAttribute("height", String(boxH));

    const nodes = [svgEl("text", { class: "chart-tip-title", x: "9", y: "16" }, title || "")];
    items.forEach((r, idx) => {
      const ry = 32 + idx * 16;
      const dotAttrs = { x: "9", y: String(ry - 7), width: "7", height: "7", rx: "2" };
      if (r.color) {
        dotAttrs.fill = r.color;
        dotAttrs.class = "chart-tip-dot";
      } else {
        dotAttrs.class = `chart-tip-dot ${r.cls || ""}`.trim();
      }
      nodes.push(svgEl("rect", dotAttrs));
      const rowCls = r.active ? "chart-tip-row is-active" : "chart-tip-row";
      nodes.push(svgEl("text", { class: rowCls, x: "20", y: String(ry) }, r.label || ""));
    });
    body.replaceChildren(...nodes);

    const { tx, ty } = tooltipCoords(x, y, boxW, boxH, bounds);
    g.setAttribute("transform", `translate(${tx.toFixed(1)},${ty.toFixed(1)})`);
    g.removeAttribute("hidden");
    if (crosshair && crosshairX !== undefined) {
      crosshair.setAttribute("x1", crosshairX.toFixed(1));
      crosshair.setAttribute("x2", crosshairX.toFixed(1));
      crosshair.removeAttribute("hidden");
    }
  };

  const hide = () => {
    g.setAttribute("hidden", "true");
    if (crosshair) {
      crosshair.setAttribute("hidden", "true");
    }
  };

  return { show, hide };
}

export function wireDatum(node, readout, text, onEnter, onLeave) {
  const show = () => {
    readout.textContent = text;
    node.classList.add("is-active");
    onEnter?.();
  };
  const hide = () => {
    node.classList.remove("is-active");
    onLeave?.();
  };
  node.setAttribute("tabindex", "0");
  node.setAttribute("role", "img");
  node.setAttribute("aria-label", text);
  node.addEventListener("mouseenter", show);
  node.addEventListener("focus", show);
  node.addEventListener("mouseleave", hide);
  node.addEventListener("blur", hide);
}
