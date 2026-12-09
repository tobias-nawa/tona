// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/gif"
	"image/png"
	"math"
)

const (
	maxImageDim            = 16384
	maxImagePixels         = 64_000_000
	maxGIFTotalPixels      = 64_000_000
	maxGIFAnimCanvasPixels = 16_777_216 // 4096x4096 max animated RGBA canvas (64 MiB)
	maxGIFAnimCanvasWork   = 256_000_000
	maxGIFFrames           = 2000
	gifMaxTileDim          = 384
	gifTileGap             = 2
)

// SampleGIFFrameCount computes the contact-sheet tile count K for an animated GIF with n frames
// using a continuous sublinear cap so every tile stays sharp for vision/OCR (max 16 tiles = 4x4 grid).
func SampleGIFFrameCount(n int) int {
	if n <= 0 {
		return 0
	}
	if n <= 4 {
		return n
	}
	if n <= 50 {
		return clampInt(int(math.Ceil(0.25*float64(n))), 4, 12)
	}
	k := int(math.Round(12.0 + 3.0*math.Log2(float64(n)/50.0)))
	return clampInt(k, 12, 16)
}

// sampleGIFIndices picks k evenly spaced frame indices in [0, n-1], always including 0 and n-1.
func sampleGIFIndices(n, k int) []int {
	if k <= 0 || n <= 0 {
		return nil
	}
	if k == 1 || n == 1 {
		return []int{0}
	}
	if k >= n {
		out := make([]int, n)
		for i := range out {
			out[i] = i
		}
		return out
	}
	out := make([]int, k)
	for i := 0; i < k; i++ {
		out[i] = int(math.Round(float64(i) * float64(n-1) / float64(k-1)))
	}
	return out
}

// prescanGIF walks GIF headers, extensions, and image descriptors without allocating pixel buffers so
// animated GIF bombs exceeding frame, dimension, or cumulative pixel caps are rejected before gif.DecodeAll.
func prescanGIF(data []byte) error {
	if len(data) < 13 || (string(data[:6]) != "GIF87a" && string(data[:6]) != "GIF89a") {
		return errors.New("not a valid gif header")
	}
	canvasW := int(binary.LittleEndian.Uint16(data[6:8]))
	canvasH := int(binary.LittleEndian.Uint16(data[8:10]))
	if err := checkImageBounds(canvasW, canvasH); err != nil {
		return err
	}
	pos := 13
	if data[10]&0x80 != 0 {
		pos += 3 * (1 << ((data[10] & 0x07) + 1))
		if pos > len(data) {
			return errors.New("gif global color table truncated")
		}
	}
	return scanGIFBlocks(data, pos, canvasW, canvasH)
}

func scanGIFBlocks(data []byte, pos, canvasW, canvasH int) error {
	frames := 0
	var totalPixels int64
	for pos < len(data) {
		switch data[pos] {
		case 0x3B: // Trailer
			return nil
		case 0x21: // Extension block (GCE, Comment, Plain Text, Application)
			next, err := skipGIFSubBlocks(data, pos+2)
			if err != nil {
				return err
			}
			pos = next
		case 0x2C: // Image Descriptor
			frames++
			if frames > maxGIFFrames {
				return fmt.Errorf("gif has more than %d frames", maxGIFFrames)
			}
			next, px, err := scanGIFImageBlock(data, pos+1, &canvasW, &canvasH)
			if err != nil {
				return err
			}
			totalPixels += px
			if totalPixels > maxGIFTotalPixels {
				return fmt.Errorf("gif cumulative pixels %d exceed safe limit %d", totalPixels, maxGIFTotalPixels)
			}
			if frames > 1 {
				canvasPx := int64(canvasW) * int64(canvasH)
				if canvasPx > maxGIFAnimCanvasPixels {
					return fmt.Errorf("gif animated canvas %dx%d exceeds safe limit", canvasW, canvasH)
				}
				if int64(frames)*canvasPx > maxGIFAnimCanvasWork {
					return fmt.Errorf("gif animated canvas work %d exceeds safe limit %d", int64(frames)*canvasPx, maxGIFAnimCanvasWork)
				}
			}
			pos = next
		default:
			return fmt.Errorf("gif unknown block 0x%02x", data[pos])
		}
	}
	return nil
}

func scanGIFImageBlock(data []byte, pos int, canvasW, canvasH *int) (int, int64, error) {
	if pos+9 > len(data) {
		return 0, 0, errors.New("gif image descriptor truncated")
	}
	left := int(binary.LittleEndian.Uint16(data[pos : pos+2]))
	top := int(binary.LittleEndian.Uint16(data[pos+2 : pos+4]))
	w := int(binary.LittleEndian.Uint16(data[pos+4 : pos+6]))
	h := int(binary.LittleEndian.Uint16(data[pos+6 : pos+8]))
	packed := data[pos+8]
	pos += 9
	if err := checkImageBounds(w, h); err != nil {
		return 0, 0, err
	}
	if left+w > *canvasW {
		*canvasW = left + w
	}
	if top+h > *canvasH {
		*canvasH = top + h
	}
	if err := checkImageBounds(*canvasW, *canvasH); err != nil {
		return 0, 0, err
	}
	if packed&0x80 != 0 {
		pos += 3 * (1 << ((packed & 0x07) + 1))
		if pos > len(data) {
			return 0, 0, errors.New("gif local color table truncated")
		}
	}
	if pos >= len(data) {
		return 0, 0, errors.New("gif image data truncated")
	}
	next, err := skipGIFSubBlocks(data, pos+1)
	if err != nil {
		return 0, 0, err
	}
	return next, int64(w) * int64(h), nil
}

func skipGIFSubBlocks(data []byte, pos int) (int, error) {
	for {
		if pos >= len(data) {
			return 0, errors.New("gif sub-block truncated")
		}
		sz := int(data[pos])
		pos++
		if sz == 0 {
			return pos, nil
		}
		if pos+sz > len(data) {
			return 0, errors.New("gif sub-block exceeds input")
		}
		pos += sz
	}
}

func extractGIF(data []byte) (*Result, error) {
	if err := prescanGIF(data); err != nil {
		return nil, err
	}
	cfg, err := gif.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("decode gif header: %w", err)
	}
	if err := checkImageBounds(cfg.Width, cfg.Height); err != nil {
		return nil, err
	}
	g, err := gif.DecodeAll(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("decode gif: %w", err)
	}
	if len(g.Image) == 0 {
		return nil, errors.New("gif contains no frames")
	}
	if len(g.Image) > maxGIFFrames {
		return nil, fmt.Errorf("gif has %d frames, limit is %d", len(g.Image), maxGIFFrames)
	}
	w, h := gifCanvasSize(g)
	if err := checkImageBounds(w, h); err != nil {
		return nil, err
	}
	if len(g.Image) == 1 {
		pngBytes, err := encodeImagePNG(g.Image[0])
		if err != nil {
			return nil, err
		}
		return singlePNGOCRResult(pngBytes, ""), nil
	}
	return buildGIFContactSheet(g, w, h)
}

func buildGIFContactSheet(g *gif.GIF, w, h int) (*Result, error) {
	n := len(g.Image)
	k := SampleGIFFrameCount(n)
	indices := sampleGIFIndices(n, k)
	want := make(map[int][]int, k)
	for pos, idx := range indices {
		want[idx] = append(want[idx], pos)
	}
	tileW, tileH := fitTileSize(w, h, gifMaxTileDim)
	tiles := compositeSampledGIFFrames(g, image.Pt(w, h), image.Pt(tileW, tileH), k, want)
	sheet := renderContactSheet(tiles, tileW, tileH)
	pngBytes, err := encodeImagePNG(sheet)
	if err != nil {
		return nil, err
	}
	dur := gifDurationSeconds(g.Delay)
	cols := int(math.Ceil(math.Sqrt(float64(k))))
	rows := (k + cols - 1) / cols
	note := fmt.Sprintf(
		"Animated GIF (%d frames, %.1fs): contact sheet of %d evenly spaced frames (left-to-right, top-to-bottom).",
		n, dur, k,
	)
	res := singlePNGOCRResult(pngBytes, note)
	res.Meta = &StructuredMeta{
		Structured: map[string]any{
			"format":           "gif",
			"animated":         true,
			"frame_count":      n,
			"duration_seconds": math.Round(dur*10) / 10,
			"sampled_frames":   k,
			"grid_cols":        cols,
			"grid_rows":        rows,
		},
	}
	return res, nil
}

func compositeSampledGIFFrames(g *gif.GIF, canvasSz, tileSz image.Point, k int, want map[int][]int) []*image.RGBA {
	canvas := image.NewRGBA(image.Rect(0, 0, canvasSz.X, canvasSz.Y))
	bg := gifBackgroundColor(g)
	draw.Draw(canvas, canvas.Bounds(), &image.Uniform{C: bg}, image.Point{}, draw.Src)
	tiles := make([]*image.RGBA, k)
	var prevBuf []byte
	for i, frame := range g.Image {
		disp := byte(gif.DisposalNone)
		if i < len(g.Disposal) {
			disp = g.Disposal[i]
		}
		dirty := frame.Bounds().Intersect(canvas.Bounds())
		var prev *image.RGBA
		if disp == gif.DisposalPrevious && !dirty.Empty() {
			prev, prevBuf = saveDirtyRGBA(canvas, dirty, prevBuf)
		}
		draw.Draw(canvas, frame.Bounds(), frame, frame.Bounds().Min, draw.Over)
		if slots, ok := want[i]; ok {
			snap := snapshotGIFTile(canvas, tileSz.X, tileSz.Y)
			for _, slot := range slots {
				tiles[slot] = snap
			}
		}
		applyGIFDisposal(canvas, prev, dirty, disp, bg)
	}
	return tiles
}

func saveDirtyRGBA(canvas *image.RGBA, dirty image.Rectangle, buf []byte) (*image.RGBA, []byte) {
	need := dirty.Dx() * dirty.Dy() * 4
	if cap(buf) < need {
		buf = make([]byte, need)
	}
	prev := &image.RGBA{Pix: buf[:need], Stride: dirty.Dx() * 4, Rect: dirty}
	draw.Draw(prev, dirty, canvas, dirty.Min, draw.Src)
	return prev, buf
}

func snapshotGIFTile(canvas *image.RGBA, tileW, tileH int) *image.RGBA {
	if canvas.Bounds().Dx() == tileW && canvas.Bounds().Dy() == tileH {
		return cloneRGBA(canvas)
	}
	return resizeRGBA(canvas, tileW, tileH)
}

func applyGIFDisposal(canvas, prev *image.RGBA, rect image.Rectangle, disp byte, bg color.RGBA) {
	switch disp {
	case gif.DisposalBackground:
		draw.Draw(canvas, rect, &image.Uniform{C: bg}, image.Point{}, draw.Src)
	case gif.DisposalPrevious:
		if prev != nil {
			draw.Draw(canvas, prev.Bounds(), prev, prev.Bounds().Min, draw.Src)
		}
	}
}

func renderContactSheet(tiles []*image.RGBA, tileW, tileH int) *image.RGBA {
	k := len(tiles)
	cols := int(math.Ceil(math.Sqrt(float64(k))))
	rows := (k + cols - 1) / cols
	sheetW := cols*tileW + (cols-1)*gifTileGap
	sheetH := rows*tileH + (rows-1)*gifTileGap
	sheet := image.NewRGBA(image.Rect(0, 0, sheetW, sheetH))
	sep := color.RGBA{R: 0xD0, G: 0xD7, B: 0xDE, A: 0xFF}
	draw.Draw(sheet, sheet.Bounds(), &image.Uniform{C: sep}, image.Point{}, draw.Src)
	for i, tile := range tiles {
		if tile == nil {
			continue
		}
		r, c := i/cols, i%cols
		ox := c * (tileW + gifTileGap)
		oy := r * (tileH + gifTileGap)
		scaled := resizeRGBA(tile, tileW, tileH)
		draw.Draw(sheet, image.Rect(ox, oy, ox+tileW, oy+tileH), scaled, image.Point{}, draw.Src)
	}
	return sheet
}

func fitTileSize(w, h, maxDim int) (int, int) {
	if w <= 0 || h <= 0 {
		return 1, 1
	}
	if w <= maxDim && h <= maxDim {
		return w, h
	}
	if w >= h {
		return maxDim, max(1, int(math.Round(float64(h)*float64(maxDim)/float64(w))))
	}
	return max(1, int(math.Round(float64(w)*float64(maxDim)/float64(h)))), maxDim
}

func resizeRGBA(src *image.RGBA, dstW, dstH int) *image.RGBA {
	sb := src.Bounds()
	srcW, srcH := sb.Dx(), sb.Dy()
	if srcW == dstW && srcH == dstH {
		return src
	}
	dst := image.NewRGBA(image.Rect(0, 0, dstW, dstH))
	xRatio := float64(srcW) / float64(dstW)
	yRatio := float64(srcH) / float64(dstH)
	for y := 0; y < dstH; y++ {
		sy := sb.Min.Y + min(srcH-1, int(float64(y)*yRatio))
		for x := 0; x < dstW; x++ {
			sx := sb.Min.X + min(srcW-1, int(float64(x)*xRatio))
			si := src.PixOffset(sx, sy)
			di := dst.PixOffset(x, y)
			copy(dst.Pix[di:di+4], src.Pix[si:si+4])
		}
	}
	return dst
}

func gifCanvasSize(g *gif.GIF) (int, int) {
	w, h := g.Config.Width, g.Config.Height
	for _, fr := range g.Image {
		if fr.Bounds().Max.X > w {
			w = fr.Bounds().Max.X
		}
		if fr.Bounds().Max.Y > h {
			h = fr.Bounds().Max.Y
		}
	}
	return w, h
}

func gifBackgroundColor(g *gif.GIF) color.RGBA {
	if pal, ok := g.Config.ColorModel.(color.Palette); ok && int(g.BackgroundIndex) < len(pal) {
		r, gr, b, a := pal[g.BackgroundIndex].RGBA()
		return color.RGBA{R: uint8(r >> 8), G: uint8(gr >> 8), B: uint8(b >> 8), A: uint8(a >> 8)}
	}
	return color.RGBA{R: 255, G: 255, B: 255, A: 255}
}

func gifDurationSeconds(delays []int) float64 {
	total := 0
	for _, d := range delays {
		if d > 0 {
			total += d
		}
	}
	return float64(total) / 100.0
}

func cloneRGBA(src *image.RGBA) *image.RGBA {
	dst := image.NewRGBA(src.Bounds())
	copy(dst.Pix, src.Pix)
	return dst
}

func checkImageBounds(w, h int) error {
	if w <= 0 || h <= 0 {
		return errors.New("image has invalid dimensions")
	}
	if w > maxImageDim || h > maxImageDim || int64(w)*int64(h) > maxImagePixels {
		return fmt.Errorf("image dimensions %dx%d exceed safe limit", w, h)
	}
	return nil
}

func encodeImagePNG(img image.Image) ([]byte, error) {
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, fmt.Errorf("encode png: %w", err)
	}
	return buf.Bytes(), nil
}

func singlePNGOCRResult(pngBytes []byte, ocrCtx string) *Result {
	return &Result{
		Category: CategoryImage,
		Mime:     "image/png",
		Pages: []Page{{
			N:           1,
			Text:        ocrCtx,
			NeedsOCR:    true,
			ImageMime:   "image/png",
			ImageBase64: base64.StdEncoding.EncodeToString(pngBytes),
			OCRContext:  ocrCtx,
		}},
	}
}
