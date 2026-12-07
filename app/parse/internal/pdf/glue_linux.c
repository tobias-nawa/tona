// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The only file that sees PDFium's headers; pdf_cgo.go calls these wrappers with plain C types. The input is copied
// into C memory because FPDF_LoadMemDocument64 keeps the pointer until the document is closed.
#include <stdlib.h>
#include <string.h>

#include "fpdf_text.h"
#include "fpdfview.h"

struct tona_pdf {
    FPDF_DOCUMENT doc;
    void *copy;
};

void tona_pdf_init(void) { FPDF_InitLibrary(); }

void tona_pdf_destroy(void) { FPDF_DestroyLibrary(); }

void tona_free(void *p) { free(p); }

// tona_pdf_open returns NULL on failure and PDFium's error code in *err.
struct tona_pdf *tona_pdf_open(const void *data, size_t size, unsigned long *err) {
    struct tona_pdf *h = calloc(1, sizeof *h);
    void *copy = malloc(size > 0 ? size : 1);
    if (h == NULL || copy == NULL) {
        free(h);
        free(copy);
        *err = 0;
        return NULL;
    }
    memcpy(copy, data, size);
    h->copy = copy;
    h->doc = FPDF_LoadMemDocument64(copy, size, NULL);
    if (h->doc == NULL) {
        *err = FPDF_GetLastError();
        free(copy);
        free(h);
        return NULL;
    }
    return h;
}

void tona_pdf_close(struct tona_pdf *h) {
    FPDF_CloseDocument(h->doc);
    free(h->copy);
    free(h);
}

int tona_pdf_pages(struct tona_pdf *h) { return FPDF_GetPageCount(h->doc); }

// tona_pdf_page_text returns the text of page i as UTF-16 (malloc'd, free with tona_free) and its length in units; NULL
// with *units 0 when the page cannot be loaded or has no text.
unsigned short *tona_pdf_page_text(struct tona_pdf *h, int i, int *units) {
    *units = 0;
    FPDF_PAGE page = FPDF_LoadPage(h->doc, i);
    if (page == NULL) return NULL;
    unsigned short *out = NULL;
    FPDF_TEXTPAGE tp = FPDFText_LoadPage(page);
    if (tp != NULL) {
        int n = FPDFText_CountChars(tp);
        if (n > 0 && (out = malloc(((size_t)n + 1) * sizeof *out)) != NULL) {
            int got = FPDFText_GetText(tp, 0, n, out); // counts the closing NUL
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
