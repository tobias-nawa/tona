// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (linux || darwin || windows) && cgo

// Package pdf extracts the text of a PDF page by page with PDFium (native, through cgo). PDFium is memory-unsafe C++;
// tona-parse runs it only inside the sandbox of package sandbox, and treats every crash as a failed file.
package pdf

/*
#cgo LDFLAGS: -lpdfium
struct tona_pdf;
struct tona_char_box {
    unsigned int ch;
    double left, right, bottom, top;
};
void tona_pdf_init(void);
void tona_pdf_destroy(void);
void tona_free(void *p);
struct tona_pdf *tona_pdf_open(const void *data, unsigned long long size, unsigned long *err);
void tona_pdf_close(struct tona_pdf *h);
int tona_pdf_pages(struct tona_pdf *h);
int tona_pdf_page_size(struct tona_pdf *h, int i, double *width, double *height);
struct tona_char_box *tona_pdf_page_char_boxes(struct tona_pdf *h, int i, int *count);
unsigned short *tona_pdf_page_text(struct tona_pdf *h, int i, int *units);
unsigned char *tona_pdf_render_page(struct tona_pdf *h, int i, int width, int height);
*/
import "C"

import (
	"encoding/base64"
	"errors"
	"fmt"
	"math"
	"runtime"
	"strings"
	"time"
	"unicode"
	"unicode/utf16"
	"unsafe"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

// Parse returns the text of every page. It stops at the deadline or when the budget is spent and then marks the
// result truncated; the pages read so far stay.
func Parse(data []byte, deadline time.Time) (*doc.Result, error) {
	// PDFium is not thread-safe and keeps thread-local state: every call stays on one OS thread
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	C.tona_pdf_init()
	defer C.tona_pdf_destroy()

	var code C.ulong
	var in unsafe.Pointer
	if len(data) > 0 {
		in = unsafe.Pointer(&data[0])
	}
	h := C.tona_pdf_open(in, C.ulonglong(len(data)), &code)
	if h == nil {
		return nil, loadError(uint(code))
	}
	defer C.tona_pdf_close(h)

	count := int(C.tona_pdf_pages(h))
	res := &doc.Result{Kind: "pdf", PageCount: count}
	budget := &doc.Budget{}
	scans := &scanState{
		xobjs:  &lazyXObjects{data: data, hasImage: HasImageXObject(data)},
		budget: budget,
		res:    res,
	}
	for i := 0; i < count; i++ {
		if time.Now().After(deadline) {
			res.Truncated = true
			res.Warnings = append(res.Warnings, fmt.Sprintf("time limit reached after %d of %d pages", i, count))
			break
		}
		text, clipped := pageText(h, i)
		res.Truncated = res.Truncated || clipped
		if err := budget.Text(len(text)); err != nil {
			res.Truncated = true
			res.Warnings = append(res.Warnings, fmt.Sprintf("size limit reached after %d of %d pages", i, count))
			break
		}
		w, ht := pageSize(h, i)
		words := pageWords(h, i, ht)
		if err := budget.Words(len(words)); err != nil {
			words = nil
			res.Truncated = true
		}
		page := doc.Page{N: i + 1, Text: text, Width: w, Height: ht, Words: words}
		scans.attach(h, i, &page)
		res.Pages = append(res.Pages, page)
	}
	if count == 0 {
		res.Warnings = append(res.Warnings, "the file has no pages")
	}
	return res, nil
}

// pageText returns the text of page i with line ends as \n; a page that cannot be loaded gives "".
func pageText(h *C.struct_tona_pdf, i int) (string, bool) {
	var units C.int
	p := C.tona_pdf_page_text(h, C.int(i), &units)
	if p == nil {
		return "", false
	}
	defer C.tona_free(unsafe.Pointer(p))
	text := string(utf16.Decode(unsafe.Slice((*uint16)(unsafe.Pointer(p)), int(units))))
	text = strings.ReplaceAll(strings.ReplaceAll(text, "\r\n", "\n"), "\r", "\n")
	return doc.Clip(text)
}

func pageSize(h *C.struct_tona_pdf, i int) (float64, float64) {
	var w, ht C.double
	if C.tona_pdf_page_size(h, C.int(i), &w, &ht) == 0 {
		return 0, 0
	}
	return round2(float64(w)), round2(float64(ht))
}

type lazyXObjects struct {
	data     []byte
	hasImage bool
	loaded   bool
	images   []ExtractedImage
}

func (l *lazyXObjects) at(i int) (ExtractedImage, bool) {
	if !l.loaded {
		l.loaded = true
		if l.hasImage {
			l.images = ExtractXObjectImages(l.data)
		}
	}
	if i < 0 || i >= len(l.images) {
		return ExtractedImage{}, false
	}
	return l.images[i], true
}

// minScannedImageBytes is the smallest remaining image budget worth attempting a raster render for.
const minScannedImageBytes = 32 << 10

type scanState struct {
	xobjs          *lazyXObjects
	budget         *doc.Budget
	res            *doc.Result
	imageExhausted bool
}

func (s *scanState) attach(h *C.struct_tona_pdf, i int, page *doc.Page) {
	s.attachWith(i, page, func() (ExtractedImage, bool) {
		return renderPageImage(h, i, page.Width, page.Height)
	})
}

func (s *scanState) attachWith(i int, page *doc.Page, render func() (ExtractedImage, bool)) {
	if !NeedsOCRPage(page.Text, s.xobjs.hasImage) {
		return
	}
	page.NeedsOCR = true
	if s.imageExhausted || s.budget.ImagesRemaining() < minScannedImageBytes {
		s.imageExhausted = true
		s.res.Truncated = true
		return
	}
	img, ok := render()
	if !ok {
		img, ok = s.xobjs.at(i)
	}
	if !ok || len(img.Data) == 0 {
		return
	}
	if err := s.budget.Image(len(img.Data)); err != nil {
		s.imageExhausted = true
		s.res.Truncated = true
		return
	}
	page.ImageMime = img.Mime
	page.ImageBase64 = base64.StdEncoding.EncodeToString(img.Data)
}

// RenderPage renders one 1-based PDF page into a capped PNG or JPEG image.
// maxDim bounds the longest rendered edge in pixels (defaulting to doc.DefaultRenderDim and
// clamped to [doc.MinRenderDim, doc.MaxRenderDim]).
func RenderPage(data []byte, page int, maxDim int, deadline time.Time) (*doc.RenderedPage, error) {
	if page < 1 {
		return nil, fmt.Errorf("%w: %d", ErrPageOutOfRange, page)
	}
	if time.Now().After(deadline) {
		return nil, errors.New("time limit reached before rendering")
	}
	// PDFium is not thread-safe and keeps thread-local state: every call stays on one OS thread.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	C.tona_pdf_init()
	defer C.tona_pdf_destroy()

	var code C.ulong
	var in unsafe.Pointer
	if len(data) > 0 {
		in = unsafe.Pointer(&data[0])
	}
	h := C.tona_pdf_open(in, C.ulonglong(len(data)), &code)
	if h == nil {
		return nil, loadError(uint(code))
	}
	defer C.tona_pdf_close(h)

	count := int(C.tona_pdf_pages(h))
	if count <= 0 || page > count {
		return nil, fmt.Errorf("%w: requested page %d of %d", ErrPageOutOfRange, page, count)
	}
	idx := page - 1
	wPt, hPt := pageSize(h, idx)
	w, ht := PageRenderDimsWithMax(wPt, hPt, maxDim)
	img, ok := renderPageImageAt(h, idx, w, ht)
	if !ok || len(img.Data) == 0 {
		return nil, fmt.Errorf("page %d could not be rendered within %d bytes", page, doc.MaxPageImageBytes)
	}
	return &doc.RenderedPage{
		Kind:        "pdf-render",
		Page:        page,
		PageCount:   count,
		Width:       img.Width,
		Height:      img.Height,
		ImageMime:   img.Mime,
		ImageBase64: base64.StdEncoding.EncodeToString(img.Data),
	}, nil
}

func renderPageImage(h *C.struct_tona_pdf, i int, widthPt, heightPt float64) (ExtractedImage, bool) {
	w, ht := PageRenderDims(widthPt, heightPt)
	return renderPageImageAt(h, i, w, ht)
}

func renderPageImageAt(h *C.struct_tona_pdf, i, w, ht int) (ExtractedImage, bool) {
	p := C.tona_pdf_render_page(h, C.int(i), C.int(w), C.int(ht))
	if p == nil {
		return ExtractedImage{}, false
	}
	defer C.tona_free(unsafe.Pointer(p))
	raw := unsafe.Slice((*byte)(unsafe.Pointer(p)), w*ht*4)
	return EncodeBGRAImage(raw, w, ht)
}

// pageWords groups contiguous non-whitespace characters into word bounding boxes in top-left page points.
func pageWords(h *C.struct_tona_pdf, i int, pageH float64) []doc.Word {
	var count C.int
	raw := C.tona_pdf_page_char_boxes(h, C.int(i), &count)
	if raw == nil || count <= 0 {
		return nil
	}
	defer C.tona_free(unsafe.Pointer(raw))
	boxes := unsafe.Slice(raw, int(count))
	var words []doc.Word
	var sb strings.Builder
	var minX, minY, maxX, maxY float64
	inWord := false
	flush := func() {
		if !inWord || sb.Len() == 0 {
			return
		}
		words = append(words, doc.Word{
			Text: sb.String(),
			X:    round2(minX),
			Y:    round2(minY),
			W:    round2(max(0, maxX-minX)),
			H:    round2(max(0, maxY-minY)),
		})
		sb.Reset()
		inWord = false
	}
	for _, b := range boxes {
		r := rune(b.ch)
		if r == 0 || unicode.IsSpace(r) || unicode.IsControl(r) {
			flush()
			continue
		}
		x0, x1 := float64(b.left), float64(b.right)
		y0, y1 := pageH-float64(b.top), pageH-float64(b.bottom)
		if !inWord {
			minX, minY, maxX, maxY = x0, y0, x1, y1
			inWord = true
		} else {
			minX, minY = min(minX, x0), min(minY, y0)
			maxX, maxY = max(maxX, x1), max(maxY, y1)
		}
		sb.WriteRune(r)
	}
	flush()
	return words
}

func round2(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0
	}
	return math.Round(v*100) / 100
}

// Error codes of FPDF_GetLastError (fpdfview.h).
const (
	errFormat   = 3
	errPassword = 4
	errSecurity = 5
)

func loadError(code uint) error {
	switch code {
	case errPassword:
		return errors.New("the PDF is password-protected")
	case errFormat:
		return errors.New("not a valid PDF")
	case errSecurity:
		return errors.New("unsupported PDF security")
	}
	return fmt.Errorf("the PDF cannot be opened (PDFium error %d)", code)
}
