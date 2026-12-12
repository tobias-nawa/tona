// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package charts

import (
	"fmt"
	"html"
	"math"
	"strings"
)

// RenderOptions controls visual output of SVG and PNG exports.
type RenderOptions struct {
	Theme string // "light" (default) or "dark"
	Title string // optional title override
}

type themeColors struct {
	bg      string
	ink     string
	soft    string
	muted   string
	grid    string
	axis    string
	palette []string
}

func themeOf(name string) themeColors {
	if strings.EqualFold(strings.TrimSpace(name), "dark") {
		return themeColors{
			bg:      "#1c1d21",
			ink:     "#e5e8ee",
			soft:    "#c4cbd6",
			muted:   "#a1abb9",
			grid:    "#282a30",
			axis:    "#393d48",
			palette: DarkPalette,
		}
	}
	return themeColors{
		bg:      "#ffffff",
		ink:     "#0f1722",
		soft:    "#394656",
		muted:   "#505d6d",
		grid:    "#e3e7ee",
		axis:    "#cbd3de",
		palette: DefaultPalette,
	}
}

func seriesColor(s Series, idx int, th themeColors) string {
	if s.Custom && ValidColor(s.Color) {
		return s.Color
	}
	return th.palette[idx%len(th.palette)]
}

type chartLayout struct {
	w, h                       int
	plotX, plotY, plotW, plotH float64
	title                      string
	sub                        string
	showLegend                 bool
}

func computeLayout(c Computed, opts RenderOptions) chartLayout {
	w := 760
	h := 460
	if c.Spec.Kind == KindHorizontalBar {
		rowH := max(30, 14*len(c.Series)+16)
		h = max(380, min(960, 140+len(c.Categories)*rowH))
	}
	title := strings.TrimSpace(opts.Title)
	if title == "" {
		title = strings.TrimSpace(c.Spec.Title)
	}
	if title == "" {
		title = "Chart"
	}
	sub := attributionText(c)
	showLegend := len(c.Series) > 1
	top := 74.0
	if showLegend {
		top = 98.0
	}
	left := 72.0
	if c.Spec.Kind == KindHorizontalBar {
		maxLen := 6
		for _, cat := range c.Categories {
			if r := len([]rune(cat)); r > maxLen {
				maxLen = r
			}
		}
		left = float64(min(180, max(84, maxLen*7+20)))
	}
	bottom := 62.0
	if c.Spec.Kind != KindHorizontalBar && hasLongLabels(c.Categories) {
		bottom = 78.0
	}
	right := 28.0
	if c.Spec.Kind == KindHorizontalBar {
		right = 68.0
	}
	return chartLayout{
		w: w, h: h,
		plotX: left, plotY: top,
		plotW: float64(w) - left - right,
		plotH: float64(h) - top - bottom,
		title: title, sub: sub, showLegend: showLegend,
	}
}

func hasLongLabels(cats []string) bool {
	if len(cats) > 8 {
		return true
	}
	for _, cat := range cats {
		if len([]rune(cat)) > 12 {
			return true
		}
	}
	return false
}

// attributionText builds the source filename, sheet, and optional filter caption.
func attributionText(c Computed) string {
	parts := []string{}
	if c.Spec.File != "" {
		loc := c.Spec.File
		if c.Spec.Sheet != "" {
			loc += " · " + c.Spec.Sheet
		}
		parts = append(parts, loc)
	}
	if c.FilterText != "" {
		parts = append(parts, c.FilterText)
	}
	if c.Spec.Unit != "" {
		parts = append(parts, "Unit: "+c.Spec.Unit)
	}
	return strings.Join(parts, " · ")
}

// RenderSVG renders a Computed chart as a self-contained, CSP-safe SVG document.
func RenderSVG(c Computed, opts RenderOptions) string {
	th := themeOf(opts.Theme)
	lay := computeLayout(c, opts)
	var sb strings.Builder
	fmt.Fprintf(&sb,
		`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" role="img" aria-label="%s">`,
		lay.w, lay.h, lay.w, lay.h, html.EscapeString(lay.title))
	sb.WriteByte('\n')
	fmt.Fprintf(&sb, `  <rect width="%d" height="%d" rx="10" fill="%s"/>`+"\n", lay.w, lay.h, th.bg)
	writeSVGHeader(&sb, c, lay, th)
	switch c.Spec.Kind {
	case KindLine:
		writeSVGLine(&sb, c, lay, th)
	case KindHorizontalBar:
		writeSVGHorizontalBar(&sb, c, lay, th)
	default:
		writeSVGBar(&sb, c, lay, th)
	}
	sb.WriteString("</svg>\n")
	return sb.String()
}

func writeSVGHeader(sb *strings.Builder, c Computed, lay chartLayout, th themeColors) {
	const font = `IBM Plex Sans, system-ui, -apple-system, sans-serif`
	fmt.Fprintf(sb,
		`  <text x="24" y="34" font-family="%s" font-size="16" font-weight="600" fill="%s">%s</text>`+"\n",
		font, th.ink, html.EscapeString(clipLabel(lay.title, 76)))
	if lay.sub != "" {
		fmt.Fprintf(sb,
			`  <text x="24" y="54" font-family="%s" font-size="12" fill="%s">%s</text>`+"\n",
			font, th.muted, html.EscapeString(clipLabel(lay.sub, 96)))
	}
	if !lay.showLegend {
		return
	}
	x := 24.0
	for i, s := range c.Series {
		col := seriesColor(s, i, th)
		fmt.Fprintf(sb, `  <rect x="%.1f" y="70" width="10" height="10" rx="2" fill="%s"/>`+"\n", x, col)
		lbl := clipLabel(s.Name, 22)
		fmt.Fprintf(sb,
			`  <text x="%.1f" y="79" font-family="%s" font-size="12" fill="%s">%s</text>`+"\n",
			x+15, font, th.soft, html.EscapeString(lbl))
		x += float64(len([]rune(lbl)))*7.2 + 34
	}
}

func writeSVGBar(sb *strings.Builder, c Computed, lay chartLayout, th themeColors) {
	sc := computeScale(c.Series, true)
	writeSVGYGrid(sb, sc, lay, th)
	zeroY := mapY(0, sc, lay)
	fmt.Fprintf(sb, `  <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1"/>`+"\n",
		lay.plotX, zeroY, lay.plotX+lay.plotW, zeroY, th.axis)

	nCats := len(c.Categories)
	nSer := len(c.Series)
	groupW := lay.plotW / float64(max(1, nCats))
	pad := groupW * 0.16
	barW := max(4.0, (groupW-2*pad)/float64(max(1, nSer))-2)
	for ci, cat := range c.Categories {
		gx := lay.plotX + float64(ci)*groupW + pad
		for si, s := range c.Series {
			val := s.Values[ci]
			vy := mapY(val, sc, lay)
			yTop := math.Min(vy, zeroY)
			h := math.Max(1.0, math.Abs(vy-zeroY))
			bx := gx + float64(si)*(barW+2)
			col := seriesColor(s, si, th)
			fmt.Fprintf(sb,
				`  <rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="3" fill="%s"><title>%s: %s</title></rect>`+"\n",
				bx, yTop, barW, h, col, html.EscapeString(cat+" · "+s.Name), html.EscapeString(FormatValue(val, c.Spec.Unit)))
		}
		writeSVGXLabel(sb, cat, lay.plotX+(float64(ci)+0.5)*groupW, lay.plotY+lay.plotH+18, nCats, th)
	}
}

func writeSVGLine(sb *strings.Builder, c Computed, lay chartLayout, th themeColors) {
	sc := computeScale(c.Series, false)
	writeSVGYGrid(sb, sc, lay, th)
	fmt.Fprintf(sb, `  <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1"/>`+"\n",
		lay.plotX, lay.plotY+lay.plotH, lay.plotX+lay.plotW, lay.plotY+lay.plotH, th.axis)

	nCats := len(c.Categories)
	step := lay.plotW / float64(max(1, nCats-1))
	xAt := func(i int) float64 {
		if nCats == 1 {
			return lay.plotX + lay.plotW/2
		}
		return lay.plotX + float64(i)*step
	}
	for si, s := range c.Series {
		col := seriesColor(s, si, th)
		var pts strings.Builder
		for ci, val := range s.Values {
			if ci > 0 {
				pts.WriteByte(' ')
			}
			fmt.Fprintf(&pts, "%.1f,%.1f", xAt(ci), mapY(val, sc, lay))
		}
		fmt.Fprintf(sb,
			`  <polyline fill="none" stroke="%s" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round" points="%s"/>`+"\n",
			col, pts.String())
		for ci, val := range s.Values {
			cx, cy := xAt(ci), mapY(val, sc, lay)
			fmt.Fprintf(sb,
				`  <circle cx="%.1f" cy="%.1f" r="3.5" fill="%s" stroke="%s" stroke-width="1.5"><title>%s: %s</title></circle>`+"\n",
				cx, cy, col, th.bg, html.EscapeString(c.Categories[ci]+" · "+s.Name), html.EscapeString(FormatValue(val, c.Spec.Unit)))
		}
	}
	for ci, cat := range c.Categories {
		writeSVGXLabel(sb, cat, xAt(ci), lay.plotY+lay.plotH+18, nCats, th)
	}
}

func writeSVGHorizontalBar(sb *strings.Builder, c Computed, lay chartLayout, th themeColors) {
	sc := computeScale(c.Series, true)
	const mono = `JetBrains Mono, ui-monospace, monospace`
	const font = `IBM Plex Sans, system-ui, -apple-system, sans-serif`
	for _, t := range sc.ticks {
		tx := mapX(t, sc, lay)
		fmt.Fprintf(sb,
			`  <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1" stroke-dasharray="3 3"/>`+"\n",
			tx, lay.plotY, tx, lay.plotY+lay.plotH, th.grid)
		fmt.Fprintf(sb,
			`  <text x="%.1f" y="%.1f" text-anchor="middle" font-family="%s" font-size="11" fill="%s">%s</text>`+"\n",
			tx, lay.plotY+lay.plotH+18, mono, th.muted, html.EscapeString(FormatTick(t)))
	}
	zeroX := mapX(0, sc, lay)
	fmt.Fprintf(sb, `  <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1"/>`+"\n",
		zeroX, lay.plotY, zeroX, lay.plotY+lay.plotH, th.axis)

	nCats := len(c.Categories)
	nSer := len(c.Series)
	groupH := lay.plotH / float64(max(1, nCats))
	pad := groupH * 0.16
	barH := max(6.0, (groupH-2*pad)/float64(max(1, nSer))-2)
	for ci, cat := range c.Categories {
		gy := lay.plotY + float64(ci)*groupH + pad
		midY := lay.plotY + (float64(ci)+0.5)*groupH + 4
		fmt.Fprintf(sb,
			`  <text x="%.1f" y="%.1f" text-anchor="end" font-family="%s" font-size="12" fill="%s">%s</text>`+"\n",
			lay.plotX-10, midY, font, th.soft, html.EscapeString(clipLabel(cat, 22)))
		for si, s := range c.Series {
			val := s.Values[ci]
			vx := mapX(val, sc, lay)
			xLeft := math.Min(vx, zeroX)
			w := math.Max(1.0, math.Abs(vx-zeroX))
			by := gy + float64(si)*(barH+2)
			col := seriesColor(s, si, th)
			fmt.Fprintf(sb,
				`  <rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="3" fill="%s"><title>%s: %s</title></rect>`+"\n",
				xLeft, by, w, barH, col, html.EscapeString(cat+" · "+s.Name), html.EscapeString(FormatValue(val, c.Spec.Unit)))
			if nSer <= 2 {
				lx := xLeft + w + 6
				fmt.Fprintf(sb,
					`  <text x="%.1f" y="%.1f" font-family="%s" font-size="11" fill="%s">%s</text>`+"\n",
					lx, by+barH*0.78, mono, th.muted, html.EscapeString(FormatTick(val)))
			}
		}
	}
}

func writeSVGYGrid(sb *strings.Builder, sc scale, lay chartLayout, th themeColors) {
	const mono = `JetBrains Mono, ui-monospace, monospace`
	for _, t := range sc.ticks {
		ty := mapY(t, sc, lay)
		fmt.Fprintf(sb,
			`  <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1" stroke-dasharray="3 3"/>`+"\n",
			lay.plotX, ty, lay.plotX+lay.plotW, ty, th.grid)
		fmt.Fprintf(sb,
			`  <text x="%.1f" y="%.1f" text-anchor="end" font-family="%s" font-size="11" fill="%s">%s</text>`+"\n",
			lay.plotX-10, ty+4, mono, th.muted, html.EscapeString(FormatTick(t)))
	}
}

func writeSVGXLabel(sb *strings.Builder, cat string, x, y float64, nCats int, th themeColors) {
	const font = `IBM Plex Sans, system-ui, -apple-system, sans-serif`
	lbl := clipLabel(cat, 14)
	if nCats > 8 {
		fmt.Fprintf(sb,
			`  <text x="%.1f" y="%.1f" text-anchor="end" transform="rotate(-30 %.1f %.1f)" font-family="%s" font-size="11" fill="%s">%s</text>`+"\n",
			x, y, x, y, font, th.soft, html.EscapeString(lbl))
		return
	}
	fmt.Fprintf(sb,
		`  <text x="%.1f" y="%.1f" text-anchor="middle" font-family="%s" font-size="11.5" fill="%s">%s</text>`+"\n",
		x, y, font, th.soft, html.EscapeString(lbl))
}

func scaleFraction(v float64, sc scale) float64 {
	if math.IsNaN(v) || !isFinite(sc.min) || !isFinite(sc.max) || sc.max <= sc.min {
		return 0
	}
	if v <= sc.min {
		return 0
	}
	if v >= sc.max {
		return 1
	}
	span := sc.max - sc.min
	var frac float64
	if math.IsInf(span, 0) {
		frac = (v/2 - sc.min/2) / (sc.max/2 - sc.min/2)
	} else {
		frac = (v - sc.min) / span
	}
	if math.IsNaN(frac) || frac < 0 {
		return 0
	}
	if frac > 1 {
		return 1
	}
	return frac
}

func mapY(v float64, sc scale, lay chartLayout) float64 {
	return lay.plotY + lay.plotH - scaleFraction(v, sc)*lay.plotH
}

func mapX(v float64, sc scale, lay chartLayout) float64 {
	return lay.plotX + scaleFraction(v, sc)*lay.plotW
}

func clipLabel(s string, maxRunes int) string {
	r := []rune(strings.TrimSpace(s))
	if len(r) <= maxRunes {
		return string(r)
	}
	if maxRunes <= 1 {
		return string(r[:maxRunes])
	}
	return string(r[:maxRunes-1]) + "…"
}
