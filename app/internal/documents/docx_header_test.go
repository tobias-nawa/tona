// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"testing"
)

// The sender of a Word invoice often stands in the footer; it decides the folder.
func TestIngestDOCXUsesHeaderAndFooter(t *testing.T) {
	st := mustOpen(t)
	ns := `xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"`
	para := func(s string) string { return `<w:p><w:r><w:t>` + s + `</w:t></w:r></w:p>` }
	docx := buildDocZip(t, map[string]string{
		"word/document.xml": `<w:document ` + ns + `><w:body>` + para("Date: 2026-03-05") + para("Total: 320.00 EUR") + `</w:body></w:document>`,
		"word/header1.xml":  `<w:hdr ` + ns + `>` + para("Invoice March 2026") + `</w:hdr>`,
		"word/footer1.xml":  `<w:ftr ` + ns + `>` + para("From: Studio North") + `</w:ftr>`,
	})
	doc, err := st.Ingest(context.Background(), "march.docx", docx, nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc.DocType != "Invoice" || doc.Sender != "Studio North" || doc.Folder != "Invoices/Studio North" {
		t.Fatalf("type=%q sender=%q folder=%q, want Invoice / Studio North / Invoices/Studio North", doc.DocType, doc.Sender, doc.Folder)
	}
}
