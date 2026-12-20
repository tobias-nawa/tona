// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package pdf

import (
	"bytes"
	"compress/zlib"
	"errors"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"io"
	"math"
	"regexp"
	"strconv"
	"unicode"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

var (
	// ErrRenderUnsupported reports that native PDF rendering is unavailable in this build.
	ErrRenderUnsupported = errors.New("PDF rendering is not supported on this system yet")
	// ErrPageOutOfRange reports that the requested 1-based page number is outside [1, page_count].
	ErrPageOutOfRange = errors.New("PDF page out of range")
)

const (
	// minTextWithImage is the non-whitespace rune threshold below which an image-bearing page is treated as scanned.
	minTextWithImage = 20
	// renderDPI renders scanned pages for the document reader at 200 DPI, the highest resolution of the pages it was
	// measured on (research/measurements/2026-12-20-ocr-model-comparison.md: A4 at 144 DPI, degraded scans at 150 to
	// 200 DPI). The reader crops every block from the full page image, so a coarser page loses small text. An A4 page
	// is 1654 x 2339 px.
	renderDPI = 200.0
	// maxRenderDim caps the longest rendered edge of such a page in pixels. It sits above A4 at 200 DPI (2339 px) and
	// Letter (2200 px); larger sheets are scaled down to it. The page image stays far below the 20 MB image limit of
	// POST /v1/ocr (data/contracts/schemas/ocr.schema.json, answer 413). Display renders keep doc.MaxRenderDim.
	maxRenderDim = 2400
	// minRenderDim avoids degenerate 1px bitmaps from hostile media boxes.
	minRenderDim = 64
	// maxXObjectDim caps embedded PDF image XObject dimensions decoded in pure Go.
	maxXObjectDim = 4096
	// maxXObjectDictWindow caps backward/forward scanning around /Subtype for << and >> delimiters.
	maxXObjectDictWindow = 4096
	// maxFlateRaw caps inflated FlateDecode image streams to prevent zip-bomb expansion.
	maxFlateRaw = 32 << 20
	// jpegFallbackQuality is used when a rendered page PNG exceeds the page byte cap.
	jpegFallbackQuality = 85
	// jpegLowQuality is used when jpegFallbackQuality still exceeds the page byte cap.
	jpegLowQuality = 70
)

// ExtractedImage is one scanned page image encoded as PNG or JPEG bytes.
type ExtractedImage struct {
	Mime   string
	Data   []byte
	Width  int
	Height int
}

// HasImageXObject performs a cheap header check for embedded PDF image XObjects without decompressing streams.
func HasImageXObject(pdfData []byte) bool {
	return bytes.Contains(pdfData, []byte("/Image"))
}

// NeedsOCRPage reports whether a PDF page has too little extractable text and should be sent to OCR.
// Pages with zero printable non-space text always trigger OCR; pages with an embedded image XObject
// also trigger OCR when they have fewer than minTextWithImage printable non-space characters.
func NeedsOCRPage(text string, hasImage bool) bool {
	n := countPrintableRunes(text)
	if n == 0 {
		return true
	}
	return hasImage && n < minTextWithImage
}

func countPrintableRunes(s string) int {
	n := 0
	for _, r := range s {
		if unicode.IsPrint(r) && !unicode.IsSpace(r) {
			n++
			if n >= minTextWithImage {
				return n
			}
		}
	}
	return n
}

// PageRenderDims converts PDF page dimensions in points into the bounded pixel dimensions of a scanned page sent to
// the document reader (renderDPI).
func PageRenderDims(widthPt, heightPt float64) (int, int) {
	if !finitePositive(widthPt) || !finitePositive(heightPt) {
		widthPt, heightPt = 595.0, 842.0 // A4 points fallback
	}
	scale := renderDPI / 72.0
	w := widthPt * scale
	h := heightPt * scale
	longest := math.Max(w, h)
	if longest > maxRenderDim {
		factor := maxRenderDim / longest
		w *= factor
		h *= factor
	}
	iw := max(int(math.Round(w)), minRenderDim)
	ih := max(int(math.Round(h)), minRenderDim)
	return min(iw, maxRenderDim), min(ih, maxRenderDim)
}

// PageRenderDimsWithMax converts PDF page dimensions in points into bounded pixel dimensions
// whose longest edge fits within maxDim (defaulting to doc.DefaultRenderDim and clamped to
// [doc.MinRenderDim, doc.MaxRenderDim]).
func PageRenderDimsWithMax(widthPt, heightPt float64, maxDim int) (int, int) {
	if maxDim <= 0 {
		maxDim = doc.DefaultRenderDim
	}
	maxDim = min(max(maxDim, doc.MinRenderDim), doc.MaxRenderDim)
	if !finitePositive(widthPt) || !finitePositive(heightPt) {
		widthPt, heightPt = 595.0, 842.0 // A4 points fallback
	}
	longest := math.Max(widthPt, heightPt)
	scale := float64(maxDim) / longest
	w := int(math.Round(widthPt * scale))
	h := int(math.Round(heightPt * scale))
	return min(max(w, 1), maxDim), min(max(h, 1), maxDim)
}

func finitePositive(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0
}

// EncodeBGRAImage converts tightly packed BGRA pixels (4 bytes/pixel) into a capped PNG (or JPEG if PNG is too large).
func EncodeBGRAImage(bgra []byte, w, h int) (ExtractedImage, bool) {
	return EncodeBGRAImageLimit(bgra, w, h, doc.MaxPageImageBytes)
}

// EncodeBGRAImageLimit converts tightly packed BGRA pixels (4 bytes/pixel) into a PNG or JPEG within maxBytes.
func EncodeBGRAImageLimit(bgra []byte, w, h, maxBytes int) (ExtractedImage, bool) {
	if w <= 0 || h <= 0 || maxBytes <= 0 || len(bgra) < w*h*4 {
		return ExtractedImage{}, false
	}
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	dst := img.Pix
	for i := 0; i < w*h*4; i += 4 {
		dst[i] = bgra[i+2]   // R
		dst[i+1] = bgra[i+1] // G
		dst[i+2] = bgra[i]   // B
		dst[i+3] = 255       // opaque white-composited page
	}
	return encodeCappedImageLimit(img, w, h, maxBytes)
}

func encodeCappedImage(img image.Image, w, h int) (ExtractedImage, bool) {
	return encodeCappedImageLimit(img, w, h, doc.MaxPageImageBytes)
}

func encodeCappedImageLimit(img image.Image, w, h, maxBytes int) (ExtractedImage, bool) {
	var pngBuf bytes.Buffer
	enc := png.Encoder{CompressionLevel: png.BestSpeed}
	if err := enc.Encode(&pngBuf, img); err == nil && pngBuf.Len() <= maxBytes {
		return ExtractedImage{Mime: "image/png", Data: pngBuf.Bytes(), Width: w, Height: h}, true
	}
	for _, q := range []int{jpegFallbackQuality, jpegLowQuality} {
		var jpgBuf bytes.Buffer
		if err := jpeg.Encode(&jpgBuf, img, &jpeg.Options{Quality: q}); err == nil && jpgBuf.Len() <= maxBytes {
			return ExtractedImage{Mime: "image/jpeg", Data: jpgBuf.Bytes(), Width: w, Height: h}, true
		}
	}
	return ExtractedImage{}, false
}

var (
	reDictWidth  = regexp.MustCompile(`/Width\s+(\d+)`)
	reDictHeight = regexp.MustCompile(`/Height\s+(\d+)`)
	reDictBPC    = regexp.MustCompile(`/BitsPerComponent\s+(\d+)`)
)

// ExtractXObjectImages scans raw PDF bytes in pure Go for embedded /Subtype /Image XObjects
// (/DCTDecode JPEG and /FlateDecode RGB or grayscale streams) and returns decodable PNG/JPEG images.
func ExtractXObjectImages(pdfData []byte) []ExtractedImage {
	var out []ExtractedImage
	pos, noOpenUntil, noCloseUntil, noEndstreamUntil := 0, 0, 0, 0
	for len(out) < 64 && pos < len(pdfData) {
		idx := bytes.Index(pdfData[pos:], []byte("/Subtype"))
		if idx < 0 {
			break
		}
		abs := pos + idx
		pos = abs + len("/Subtype")
		dictStart, ok := findDictStart(pdfData, abs, &noOpenUntil)
		if !ok {
			continue
		}
		dictEnd, ok := findDictEnd(pdfData, abs, &noCloseUntil)
		if !ok {
			continue
		}
		pos = max(pos, dictEnd)
		dict := pdfData[dictStart:dictEnd]
		if !isImageXObjectDict(dict) {
			continue
		}
		stream, nextPos, ok := readFollowingStream(pdfData, dictEnd, &noEndstreamUntil)
		if !ok {
			pos = max(pos, nextPos)
			continue
		}
		pos = max(pos, nextPos)
		if img, ok := decodeImageXObject(dict, stream); ok {
			out = append(out, img)
		}
	}
	return out
}

func findDictStart(data []byte, abs int, noOpenUntil *int) (int, bool) {
	winStart := max(0, abs-maxXObjectDictWindow)
	searchStart := max(winStart, *noOpenUntil)
	if searchStart >= abs {
		return 0, false
	}
	rel := bytes.LastIndex(data[searchStart:abs], []byte("<<"))
	if rel < 0 {
		*noOpenUntil = max(*noOpenUntil, abs)
		return 0, false
	}
	return searchStart + rel, true
}

func findDictEnd(data []byte, abs int, noCloseUntil *int) (int, bool) {
	fwdEnd := min(len(data), abs+maxXObjectDictWindow)
	searchFrom := max(abs, *noCloseUntil-1)
	if searchFrom >= fwdEnd {
		return 0, false
	}
	rel := bytes.Index(data[searchFrom:fwdEnd], []byte(">>"))
	if rel < 0 {
		*noCloseUntil = max(*noCloseUntil, fwdEnd)
		return 0, false
	}
	return searchFrom + rel + 2, true
}

func isImageXObjectDict(dict []byte) bool {
	return bytes.Contains(dict, []byte("/Subtype /Image")) || bytes.Contains(dict, []byte("/Subtype/Image"))
}

func readFollowingStream(data []byte, afterDict int, noEndstreamUntil *int) ([]byte, int, bool) {
	windowEnd := min(len(data), afterDict+32)
	rel := bytes.Index(data[afterDict:windowEnd], []byte("stream"))
	if rel < 0 {
		return nil, afterDict, false
	}
	start := afterDict + rel + len("stream")
	if start < len(data) && data[start] == '\r' {
		start++
	}
	if start < len(data) && data[start] == '\n' {
		start++
	}
	searchEnd := min(len(data), start+doc.MaxPageImageBytes+64)
	searchFrom := max(start, *noEndstreamUntil-(len("endstream")-1))
	if searchFrom >= searchEnd {
		return nil, afterDict, false
	}
	endRel := bytes.Index(data[searchFrom:searchEnd], []byte("endstream"))
	if endRel < 0 {
		*noEndstreamUntil = max(*noEndstreamUntil, searchEnd)
		if searchEnd == len(data) {
			return nil, len(data), false
		}
		return nil, afterDict, false
	}
	endAbs := searchFrom + endRel
	raw := data[start:endAbs]
	raw = bytes.TrimRight(raw, "\r\n")
	return raw, endAbs + len("endstream"), len(raw) > 0
}

func decodeImageXObject(dict, stream []byte) (ExtractedImage, bool) {
	if bytes.Contains(dict, []byte("/DCTDecode")) {
		return decodeDCTStream(stream)
	}
	if bytes.Contains(dict, []byte("/FlateDecode")) {
		return decodeFlateImage(dict, stream)
	}
	return ExtractedImage{}, false
}

func decodeDCTStream(stream []byte) (ExtractedImage, bool) {
	if len(stream) < 4 || len(stream) > doc.MaxPageImageBytes {
		return ExtractedImage{}, false
	}
	if stream[0] != 0xFF || stream[1] != 0xD8 {
		return ExtractedImage{}, false
	}
	cfg, err := jpeg.DecodeConfig(bytes.NewReader(stream))
	if err != nil || cfg.Width <= 0 || cfg.Height <= 0 || cfg.Width > maxXObjectDim || cfg.Height > maxXObjectDim {
		return ExtractedImage{}, false
	}
	cp := make([]byte, len(stream))
	copy(cp, stream)
	return ExtractedImage{Mime: "image/jpeg", Data: cp, Width: cfg.Width, Height: cfg.Height}, true
}

func decodeFlateImage(dict, stream []byte) (ExtractedImage, bool) {
	w, h, ok := parseDictDims(dict)
	if !ok {
		return ExtractedImage{}, false
	}
	bpc := parseDictInt(reDictBPC, dict, 8)
	if bpc != 8 {
		return ExtractedImage{}, false
	}
	comps := colorComponents(dict)
	if comps == 0 {
		return ExtractedImage{}, false
	}
	need := w * h * comps
	if need <= 0 || need > maxFlateRaw {
		return ExtractedImage{}, false
	}
	zr, err := zlib.NewReader(bytes.NewReader(stream))
	if err != nil {
		return ExtractedImage{}, false
	}
	defer zr.Close()
	raw, err := io.ReadAll(io.LimitReader(zr, int64(need)+1))
	if err != nil || len(raw) < need {
		return ExtractedImage{}, false
	}
	return encodeRawPixels(raw[:need], w, h, comps)
}

func parseDictDims(dict []byte) (int, int, bool) {
	w := parseDictInt(reDictWidth, dict, 0)
	h := parseDictInt(reDictHeight, dict, 0)
	if w <= 0 || h <= 0 || w > maxXObjectDim || h > maxXObjectDim {
		return 0, 0, false
	}
	return w, h, true
}

func parseDictInt(re *regexp.Regexp, dict []byte, def int) int {
	m := re.FindSubmatch(dict)
	if len(m) < 2 {
		return def
	}
	n, err := strconv.Atoi(string(m[1]))
	if err != nil {
		return def
	}
	return n
}

func colorComponents(dict []byte) int {
	if bytes.Contains(dict, []byte("/DeviceGray")) {
		return 1
	}
	if bytes.Contains(dict, []byte("/DeviceRGB")) {
		return 3
	}
	return 0
}

func encodeRawPixels(raw []byte, w, h, comps int) (ExtractedImage, bool) {
	if comps == 1 {
		img := image.NewGray(image.Rect(0, 0, w, h))
		copy(img.Pix, raw)
		return encodeCappedImage(img, w, h)
	}
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y*w + x) * 3
			img.SetNRGBA(x, y, color.NRGBA{R: raw[off], G: raw[off+1], B: raw[off+2], A: 255})
		}
	}
	return encodeCappedImage(img, w, h)
}
