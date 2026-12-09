# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Automated WCAG 2.2 AA contrast audit for Playwright UI tests (#655).

Walks all visible text nodes, SVG <text> nodes, and input/textarea ::placeholder
pseudo-elements, computes full alpha-composited effective background colors, and
enforces WCAG 2.2 AA contrast (>= 4.5:1 normal text and placeholders, >= 3.0:1
large text >= 24px or >= 18.66px bold).
"""

from __future__ import annotations

from harness import Fail

AUDIT_JS = """
() => {
  const parseRgba = (str) => {
    if (!str || str === "none" || str === "transparent") return null;
    const m = str.match(/rgba?\\(\\s*([\\d.]+)[,\\s]+([\\d.]+)[,\\s]+([\\d.]+)(?:[,/\\s]+([\\d.]+))?\\s*\\)/i);
    if (!m) return null;
    return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])];
  };

  const blend = (fg, bg) => {
    const a = Math.max(0, Math.min(1, fg[3]));
    return [
      fg[0] * a + bg[0] * (1 - a),
      fg[1] * a + bg[1] * (1 - a),
      fg[2] * a + bg[2] * (1 - a),
      1,
    ];
  };

  const lum = (rgb) => {
    const lin = rgb.slice(0, 3).map((v) => {
      const c = v / 255;
      return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
    });
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
  };

  const ratio = (c1, c2) => {
    const l1 = lum(c1);
    const l2 = lum(c2);
    return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
  };

  const hex = (rgb) =>
    "#" + rgb.slice(0, 3).map((v) => Math.round(v).toString(16).padStart(2, "0")).join("");

  const selectorOf = (el) => {
    if (el.id) return "#" + el.id;
    const cls = typeof el.className === "string"
      ? el.className.trim().split(/\\s+/).filter(Boolean).slice(0, 2).join(".")
      : "";
    return el.tagName.toLowerCase() + (cls ? "." + cls : "");
  };

  const effOpacity = (el) => {
    let op = 1;
    for (let cur = el; cur && cur.nodeType === 1; cur = cur.parentElement) {
      op *= Number(getComputedStyle(cur).opacity || 1);
      if (op < 0.05) return 0;
    }
    return op;
  };

  const isVisible = (el) => {
    if (!el || el.nodeType !== 1) return false;
    if (el.closest('[aria-hidden="true"], [hidden], :disabled, [aria-disabled="true"]')) return false;
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden" || cs.visibility === "collapse") return false;
    if (cs.clipPath && cs.clipPath.includes("50%")) return false;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 1 || rect.height <= 1) return false;
    if (rect.bottom < 0 || rect.right < 0 || rect.top > window.innerHeight || rect.left > window.innerWidth) {
      return false;
    }
    return effOpacity(el) >= 0.05;
  };

  const effBg = (el) => {
    const layers = [];
    for (let cur = el; cur && cur.nodeType === 1; cur = cur.parentElement) {
      const c = parseRgba(getComputedStyle(cur).backgroundColor);
      if (c && c[3] > 0) layers.push(c);
    }
    const rootBg = parseRgba(getComputedStyle(document.documentElement).backgroundColor);
    let bg = rootBg && rootBg[3] > 0.99 ? rootBg : [255, 255, 255, 1];
    for (let i = layers.length - 1; i >= 0; i--) {
      bg = blend(layers[i], bg);
    }
    return bg;
  };

  const hasDirectText = (el) => {
    for (const node of el.childNodes) {
      if (node.nodeType === 3 && node.textContent.trim().length > 0) return true;
    }
    return false;
  };

  const reqFor = (cs) => {
    const size = parseFloat(cs.fontSize) || 14;
    const weight = parseInt(cs.fontWeight, 10) || 400;
    const large = size >= 24 || (size >= 18.66 && weight >= 700);
    return { size, weight, required: large ? 3.0 : 4.5 };
  };

  const violations = [];
  let checked = 0;
  let minRatio = 99;
  let minItem = null;

  const record = (kind, el, text, fgRaw, bg, cs, extraAlpha = 1) => {
    if (!fgRaw) return;
    const fg = blend([fgRaw[0], fgRaw[1], fgRaw[2], fgRaw[3] * extraAlpha], bg);
    const r = ratio(fg, bg);
    const { size, weight, required } = reqFor(cs);
    checked += 1;
    const item = {
      kind,
      selector: selectorOf(el),
      text: text.slice(0, 60),
      fg: hex(fg),
      bg: hex(bg),
      ratio: Number(r.toFixed(2)),
      required,
      fontSize: Number(size.toFixed(1)),
      fontWeight: weight,
    };
    if (r < minRatio) {
      minRatio = r;
      minItem = item;
    }
    if (r + 0.005 < required) violations.push(item);
  };

  for (const el of document.querySelectorAll("*")) {
    const tag = el.tagName.toLowerCase();
    if (tag === "script" || tag === "style" || tag === "option" || tag === "title") continue;
    if (!isVisible(el)) continue;
    const op = effOpacity(el);
    const bg = effBg(el);

    if (tag === "input" || tag === "textarea") {
      const ph = (el.getAttribute("placeholder") || "").trim();
      if (ph) {
        const pcs = getComputedStyle(el, "::placeholder");
        const pcol = parseRgba(pcs.color);
        const pop = Number(pcs.opacity || 1);
        record("placeholder", el, ph, pcol, bg, pcs, op * pop);
      }
      if (el.value && el.value.trim()) {
        const cs = getComputedStyle(el);
        record("input-value", el, el.value.trim(), parseRgba(cs.color), bg, cs, op);
      }
      continue;
    }

    if (tag === "text") {
      const txt = (el.textContent || "").trim();
      if (txt) {
        const cs = getComputedStyle(el);
        record("svg-text", el, txt, parseRgba(cs.fill), bg, cs, op);
      }
      continue;
    }

    if (hasDirectText(el)) {
      const txt = (el.textContent || "").trim().replace(/\\s+/g, " ");
      const cs = getComputedStyle(el);
      record("text", el, txt, parseRgba(cs.color), bg, cs, op);
    }
  }

  return {
    checked,
    minRatio: checked ? Number(minRatio.toFixed(2)) : 0,
    minItem,
    violations,
  };
}
"""


def audit_wcag_contrast(page) -> dict:
    """Run the WCAG 2.2 AA contrast audit in the current rendered DOM and return the report."""
    return page.evaluate(AUDIT_JS)


def _format_violation(v: dict) -> str:
    return (
        f"  [{v['kind']}] {v['selector']} ({v['text']!r}): "
        f"{v['fg']} on {v['bg']} = {v['ratio']}:1 < {v['required']}:1 "
        f"({v['fontSize']}px/{v['fontWeight']})"
    )


def assert_wcag_contrast(page, label: str) -> dict:
    """Assert every visible text element and placeholder passes WCAG 2.2 AA contrast."""
    report = audit_wcag_contrast(page)
    if report["checked"] == 0:
        raise Fail(f"{label}: contrast audit checked 0 elements")
    if report["violations"]:
        lines = [_format_violation(v) for v in report["violations"][:20]]
        extra = len(report["violations"]) - len(lines)
        if extra > 0:
            lines.append(f"  ... and {extra} more violation(s)")
        raise Fail(f"{label}: {len(report['violations'])} WCAG 2.2 AA contrast violation(s):\n" + "\n".join(lines))
    return report
