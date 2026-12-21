// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// go:build (linux || darwin || windows) && cgo
// The only file that sees PDFium's headers; pdf_cgo.go calls these wrappers with plain C types. The input is copied
// into C memory because FPDF_LoadMemDocument64 keeps the pointer until the document is closed.
#include <stdlib.h>
#include <string.h>

#include "fpdf_text.h"
#include "fpdfview.h"

struct tona_pdf {
    FPDF_DOCUMENT doc;
    void* copy;
};

void tona_pdf_init(void) { FPDF_InitLibrary(); }

void tona_pdf_destroy(void) { FPDF_DestroyLibrary(); }

void tona_free(void* p) { free(p); }

// tona_pdf_open returns NULL on failure and PDFium's error code in *err.
struct tona_pdf* tona_pdf_open(const void* data, unsigned long long size, unsigned long* err) {
    size_t n = (size_t)size;
    struct tona_pdf* h = calloc(1, sizeof *h);
    void* copy = malloc(n > 0 ? n : 1);
    if (h == NULL || copy == NULL) {
        free(h);
        free(copy);
        *err = 0;
        return NULL;
    }
    if (n > 0) memcpy(copy, data, n);
    h->copy = copy;
    h->doc = FPDF_LoadMemDocument64(copy, n, NULL);
    if (h->doc == NULL) {
        *err = FPDF_GetLastError();
        free(copy);
        free(h);
        return NULL;
    }
    return h;
}

void tona_pdf_close(struct tona_pdf* h) {
    FPDF_CloseDocument(h->doc);
    free(h->copy);
    free(h);
}

int tona_pdf_pages(struct tona_pdf* h) { return FPDF_GetPageCount(h->doc); }

struct tona_char_box {
    unsigned int ch;
    double left, right, bottom, top;
};

int tona_pdf_page_size(struct tona_pdf* h, int i, double* width, double* height) {
    *width = 0;
    *height = 0;
    FPDF_PAGE page = FPDF_LoadPage(h->doc, i);
    if (page == NULL) return 0;
    *width = FPDF_GetPageWidth(page);
    *height = FPDF_GetPageHeight(page);
    FPDF_ClosePage(page);
    return 1;
}

// TONA_MAX_PAGE_CHARS caps per-page character allocations from untrusted PDFs.
#define TONA_MAX_PAGE_CHARS 2000000

// tona_pdf_page_char_boxes returns at most max_chars character codes and PDF-space bounding boxes from page i.
// When the page has more characters than the cap, *truncated is set to 1.
struct tona_char_box* tona_pdf_page_char_boxes(struct tona_pdf* h, int i, int max_chars, int* count, int* truncated) {
    *count = 0;
    if (truncated != NULL) *truncated = 0;
    int limit = max_chars;
    if (limit <= 0 || limit > TONA_MAX_PAGE_CHARS) limit = TONA_MAX_PAGE_CHARS;
    FPDF_PAGE page = FPDF_LoadPage(h->doc, i);
    if (page == NULL) return NULL;
    struct tona_char_box* out = NULL;
    FPDF_TEXTPAGE tp = FPDFText_LoadPage(page);
    if (tp != NULL) {
        int n = FPDFText_CountChars(tp);
        if (n > limit) {
            n = limit;
            if (truncated != NULL) *truncated = 1;
        }
        if (n > 0 && (out = calloc((size_t)n, sizeof *out)) != NULL) {
            for (int k = 0; k < n; k++) {
                out[k].ch = FPDFText_GetUnicode(tp, k);
                FPDFText_GetCharBox(tp, k, &out[k].left, &out[k].right, &out[k].bottom, &out[k].top);
            }
            *count = n;
        }
        FPDFText_ClosePage(tp);
    }
    FPDF_ClosePage(page);
    return out;
}

// tona_pdf_page_text returns the text of page i as UTF-16 (malloc'd, free with tona_free) and its length in units; NULL
// with *units 0 when the page cannot be loaded or has no text.
unsigned short* tona_pdf_page_text(struct tona_pdf* h, int i, int* units) {
    *units = 0;
    FPDF_PAGE page = FPDF_LoadPage(h->doc, i);
    if (page == NULL) return NULL;
    unsigned short* out = NULL;
    FPDF_TEXTPAGE tp = FPDFText_LoadPage(page);
    if (tp != NULL) {
        int n = FPDFText_CountChars(tp);
        if (n > TONA_MAX_PAGE_CHARS) n = TONA_MAX_PAGE_CHARS;
        if (n > 0 && (out = malloc(((size_t)n + 1) * sizeof *out)) != NULL) {
            int got = FPDFText_GetText(tp, 0, n, out);  // counts the closing NUL
            if (got > 1) {
                *units = got - 1;
            } else {
                free(out);
                out = NULL;
            }
        }
        FPDFText_ClosePage(tp);
    }
    FPDF_ClosePage(page);
    return out;
}

// tona_pdf_render_page renders page i onto an opaque white BGRA bitmap (4 bytes/pixel, tightly packed, free with
// tona_free). Returns NULL when the page cannot be loaded or dimensions are outside [1, 2400] (doc.MaxRenderDim).
unsigned char* tona_pdf_render_page(struct tona_pdf* h, int i, int width, int height) {
    if (width <= 0 || height <= 0 || width > 2400 || height > 2400) return NULL;
    FPDF_PAGE page = FPDF_LoadPage(h->doc, i);
    if (page == NULL) return NULL;
    FPDF_BITMAP bmp = FPDFBitmap_Create(width, height, 0);
    if (bmp == NULL) {
        FPDF_ClosePage(page);
        return NULL;
    }
    FPDFBitmap_FillRect(bmp, 0, 0, width, height, 0xFFFFFFFF);
    FPDF_RenderPageBitmap(bmp, page, 0, 0, width, height, 0, FPDF_ANNOT | FPDF_PRINTING);
    const unsigned char* src = (const unsigned char*)FPDFBitmap_GetBuffer(bmp);
    int stride = FPDFBitmap_GetStride(bmp);
    size_t row_bytes = (size_t)width * 4U;
    unsigned char* out = NULL;
    if (src != NULL && stride >= (int)row_bytes && (out = malloc(row_bytes * (size_t)height)) != NULL) {
        for (int y = 0; y < height; y++) {
            memcpy(out + (size_t)y * row_bytes, src + (size_t)y * (size_t)stride, row_bytes);
        }
    }
    FPDFBitmap_Destroy(bmp);
    FPDF_ClosePage(page);
    return out;
}
