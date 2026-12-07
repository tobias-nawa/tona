// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build linux && cgo

// Package pdf extracts the text of a PDF page by page with PDFium (native, through cgo). PDFium is memory-unsafe C++;
// tona-parse runs it only inside the sandbox of package sandbox, and treats every crash as a failed file.
package pdf

/*
#cgo LDFLAGS: -lpdfium
struct tona_pdf;
void tona_pdf_init(void);
void tona_pdf_destroy(void);
void tona_free(void *p);
struct tona_pdf *tona_pdf_open(const void *data, unsigned long size, unsigned long *err);
void tona_pdf_close(struct tona_pdf *h);
int tona_pdf_pages(struct tona_pdf *h);
unsigned short *tona_pdf_page_text(struct tona_pdf *h, int i, int *units);
*/
import "C"

import (
	"errors"
	"fmt"
	"runtime"
	"strings"
	"time"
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
	h := C.tona_pdf_open(in, C.ulong(len(data)), &code)
	if h == nil {
		return nil, loadError(uint(code))
	}
	defer C.tona_pdf_close(h)

	res := &doc.Result{Kind: "pdf"}
	count := int(C.tona_pdf_pages(h))
	budget := &doc.Budget{}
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
		res.Pages = append(res.Pages, doc.Page{N: i + 1, Text: text})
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
