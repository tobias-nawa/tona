// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package charts

import (
	"bytes"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"math"
	"strconv"
	"strings"
)

// RenderPNG renders a Computed chart as a crisp 2x-resolution PNG image using only the Go standard library.
func RenderPNG(c Computed, opts RenderOptions) ([]byte, error) {
	th := themeOf(opts.Theme)
	lay := computeLayout(c, opts)
	const s = 2 // 2x retina rasterization for crisp edges and labels
	img := image.NewRGBA(image.Rect(0, 0, lay.w*s, lay.h*s))
	draw.Draw(img, img.Bounds(), &image.Uniform{C: parseHexColor(th.bg)}, image.Point{}, draw.Src)

	drawPNGHeader(img, c, lay, th, s)
	switch c.Spec.Kind {
	case KindLine:
		drawPNGLine(img, c, lay, th, s)
	case KindHorizontalBar:
		drawPNGHorizontalBar(img, c, lay, th, s)
	default:
		drawPNGBar(img, c, lay, th, s)
	}

	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func drawPNGHeader(img *image.RGBA, c Computed, lay chartLayout, th themeColors, s int) {
	drawText(img, 24*s, 18*s, clipLabel(lay.title, 58), 3, parseHexColor(th.ink))
	if lay.sub != "" {
		drawText(img, 24*s, 44*s, clipLabel(lay.sub, 90), 2, parseHexColor(th.muted))
	}
	if !lay.showLegend {
		return
	}
	x := 24 * s
	for i, ser := range c.Series {
		col := parseHexColor(seriesColor(ser, i, th))
		fillRect(img, x, 68*s, 10*s, 10*s, col)
		lbl := clipLabel(ser.Name, 20)
		drawText(img, x+14*s, 69*s, lbl, 2, parseHexColor(th.soft))
		x += 14*s + measureText(lbl, 2) + 20*s
	}
}

func drawPNGBar(img *image.RGBA, c Computed, lay chartLayout, th themeColors, s int) {
	sc := computeScale(c.Series, true)
	drawPNGYGrid(img, sc, lay, th, s)
	zeroY := int(math.Round(mapY(0, sc, lay) * float64(s)))
	fillRect(img, int(lay.plotX)*s, zeroY, int(lay.plotW)*s, 2, parseHexColor(th.axis))

	nCats := len(c.Categories)
	nSer := len(c.Series)
	groupW := lay.plotW / float64(max(1, nCats))
	pad := groupW * 0.16
	barW := max(4.0, (groupW-2*pad)/float64(max(1, nSer))-2)
	soft := parseHexColor(th.soft)
	for ci, cat := range c.Categories {
		gx := lay.plotX + float64(ci)*groupW + pad
		for si, ser := range c.Series {
			vy := mapY(ser.Values[ci], sc, lay)
			yTop := int(math.Round(math.Min(vy, mapY(0, sc, lay)) * float64(s)))
			h := max(2, int(math.Round(math.Abs(vy-mapY(0, sc, lay))*float64(s))))
			bx := int(math.Round((gx + float64(si)*(barW+2)) * float64(s)))
			fillRect(img, bx, yTop, max(4, int(math.Round(barW*float64(s)))), h, parseHexColor(seriesColor(ser, si, th)))
		}
		lbl := clipLabel(cat, 10)
		cx := int(math.Round((lay.plotX+(float64(ci)+0.5)*groupW)*float64(s))) - measureText(lbl, 2)/2
		drawText(img, cx, int((lay.plotY+lay.plotH+12)*float64(s)), lbl, 2, soft)
	}
}

func drawPNGLine(img *image.RGBA, c Computed, lay chartLayout, th themeColors, s int) {
	sc := computeScale(c.Series, false)
	drawPNGYGrid(img, sc, lay, th, s)
	fillRect(img, int(lay.plotX)*s, int(lay.plotY+lay.plotH)*s, int(lay.plotW)*s, 2, parseHexColor(th.axis))

	nCats := len(c.Categories)
	step := lay.plotW / float64(max(1, nCats-1))
	xAt := func(i int) float64 {
		if nCats == 1 {
			return lay.plotX + lay.plotW/2
		}
		return lay.plotX + float64(i)*step
	}
	for si, ser := range c.Series {
		col := parseHexColor(seriesColor(ser, si, th))
		for ci := 1; ci < len(ser.Values); ci++ {
			drawThickLine(img, lineSeg{
				x0: xAt(ci-1) * float64(s), y0: mapY(ser.Values[ci-1], sc, lay) * float64(s),
				x1: xAt(ci) * float64(s), y1: mapY(ser.Values[ci], sc, lay) * float64(s),
			}, 4.0, col)
		}
		for ci, val := range ser.Values {
			fillCircle(img, int(math.Round(xAt(ci)*float64(s))), int(math.Round(mapY(val, sc, lay)*float64(s))), 7, col)
		}
	}
	soft := parseHexColor(th.soft)
	for ci, cat := range c.Categories {
		lbl := clipLabel(cat, 10)
		cx := int(math.Round(xAt(ci)*float64(s))) - measureText(lbl, 2)/2
		drawText(img, cx, int((lay.plotY+lay.plotH+12)*float64(s)), lbl, 2, soft)
	}
}

func drawPNGHorizontalBar(img *image.RGBA, c Computed, lay chartLayout, th themeColors, s int) {
	sc := computeScale(c.Series, true)
	gridCol := parseHexColor(th.grid)
	muted := parseHexColor(th.muted)
	soft := parseHexColor(th.soft)
	for _, t := range sc.ticks {
		tx := int(math.Round(mapX(t, sc, lay) * float64(s)))
		drawDashedVLine(img, tx, int(lay.plotY)*s, int(lay.plotY+lay.plotH)*s, gridCol)
		lbl := FormatTick(t)
		drawText(img, tx-measureText(lbl, 2)/2, int((lay.plotY+lay.plotH+12)*float64(s)), lbl, 2, muted)
	}
	zeroX := int(math.Round(mapX(0, sc, lay) * float64(s)))
	fillRect(img, zeroX, int(lay.plotY)*s, 2, int(lay.plotH)*s, parseHexColor(th.axis))

	nCats := len(c.Categories)
	nSer := len(c.Series)
	groupH := lay.plotH / float64(max(1, nCats))
	pad := groupH * 0.16
	barH := max(6.0, (groupH-2*pad)/float64(max(1, nSer))-2)
	for ci, cat := range c.Categories {
		gy := lay.plotY + float64(ci)*groupH + pad
		lbl := clipLabel(cat, 18)
		lx := int(lay.plotX)*s - 10*s - measureText(lbl, 2)
		midY := int(math.Round((lay.plotY+(float64(ci)+0.5)*groupH)*float64(s))) - 7
		drawText(img, max(8, lx), midY, lbl, 2, soft)
		for si, ser := range c.Series {
			val := ser.Values[ci]
			vx := mapX(val, sc, lay)
			xLeft := int(math.Round(math.Min(vx, mapX(0, sc, lay)) * float64(s)))
			w := max(2, int(math.Round(math.Abs(vx-mapX(0, sc, lay))*float64(s))))
			by := int(math.Round((gy + float64(si)*(barH+2)) * float64(s)))
			bh := max(6, int(math.Round(barH*float64(s))))
			fillRect(img, xLeft, by, w, bh, parseHexColor(seriesColor(ser, si, th)))
			if nSer <= 2 {
				drawText(img, xLeft+w+10, by+bh/2-7, FormatTick(val), 2, muted)
			}
		}
	}
}

func drawPNGYGrid(img *image.RGBA, sc scale, lay chartLayout, th themeColors, s int) {
	gridCol := parseHexColor(th.grid)
	muted := parseHexColor(th.muted)
	for _, t := range sc.ticks {
		ty := int(math.Round(mapY(t, sc, lay) * float64(s)))
		drawDashedHLine(img, int(lay.plotX)*s, int(lay.plotX+lay.plotW)*s, ty, gridCol)
		lbl := FormatTick(t)
		drawText(img, max(6, int(lay.plotX)*s-10*s-measureText(lbl, 2)), ty-7, lbl, 2, muted)
	}
}

func fillRect(img *image.RGBA, x, y, w, h int, c color.RGBA) {
	b := img.Bounds()
	x0, y0 := max(b.Min.X, x), max(b.Min.Y, y)
	x1, y1 := min(b.Max.X, x+w), min(b.Max.Y, y+h)
	for py := y0; py < y1; py++ {
		for px := x0; px < x1; px++ {
			img.SetRGBA(px, py, c)
		}
	}
}

func fillCircle(img *image.RGBA, cx, cy, r int, c color.RGBA) {
	b := img.Bounds()
	r2 := r * r
	for py := max(b.Min.Y, cy-r); py <= min(b.Max.Y-1, cy+r); py++ {
		dy := py - cy
		for px := max(b.Min.X, cx-r); px <= min(b.Max.X-1, cx+r); px++ {
			dx := px - cx
			if dx*dx+dy*dy <= r2 {
				img.SetRGBA(px, py, c)
			}
		}
	}
}

type lineSeg struct {
	x0, y0, x1, y1 float64
}

func drawThickLine(img *image.RGBA, seg lineSeg, thickness float64, c color.RGBA) {
	dx, dy := seg.x1-seg.x0, seg.y1-seg.y0
	steps := int(math.Ceil(math.Hypot(dx, dy)))
	if steps == 0 {
		fillCircle(img, int(seg.x0), int(seg.y0), int(thickness/2), c)
		return
	}
	r := max(1, int(math.Round(thickness/2)))
	for i := 0; i <= steps; i++ {
		t := float64(i) / float64(steps)
		fillCircle(img, int(math.Round(seg.x0+dx*t)), int(math.Round(seg.y0+dy*t)), r, c)
	}
}

func drawDashedHLine(img *image.RGBA, x0, x1, y int, c color.RGBA) {
	for x := x0; x < x1; x++ {
		if (x-x0)%12 < 6 {
			fillRect(img, x, y, 1, 2, c)
		}
	}
}

func drawDashedVLine(img *image.RGBA, x, y0, y1 int, c color.RGBA) {
	for y := y0; y < y1; y++ {
		if (y-y0)%12 < 6 {
			fillRect(img, x, y, 2, 1, c)
		}
	}
}

func parseHexColor(s string) color.RGBA {
	s = strings.TrimPrefix(strings.TrimSpace(s), "#")
	if len(s) != 6 {
		return color.RGBA{R: 15, G: 59, B: 62, A: 255}
	}
	r, _ := strconv.ParseUint(s[0:2], 16, 8)
	g, _ := strconv.ParseUint(s[2:4], 16, 8)
	b, _ := strconv.ParseUint(s[4:6], 16, 8)
	return color.RGBA{R: uint8(r), G: uint8(g), B: uint8(b), A: 255}
}
