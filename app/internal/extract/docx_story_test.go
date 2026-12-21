// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"context"
	"strings"
	"testing"
)

const docxNS = `xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"`

func docxPart(root, body string) string {
	return `<w:` + root + ` ` + docxNS + `>` + body + `</w:` + root + `>`
}

func docxPara(text string) string { return `<w:p><w:r><w:t>` + text + `</w:t></w:r></w:p>` }

func TestExtractDOCXReadsHeaderAndFooterOnce(t *testing.T) {
	data := buildStoredZipParts(t, map[string]string{
		"word/document.xml": docxPart("document", `<w:body>`+docxPara("Total: 320.00 EUR")+`</w:body>`),
		"word/header1.xml":  docxPart("hdr", docxPara("Invoice")),
		"word/header2.xml":  docxPart("hdr", docxPara("Invoice")+docxPara("Studio North")),
		"word/footer1.xml":  docxPart("ftr", docxPara("From: Studio North")+docxPara("1")),
	})
	res, err := Extract(context.Background(), "x.docx", data)
	if err != nil || len(res.Pages) != 1 {
		t.Fatalf("Extract: %v %+v", err, res)
	}
	want := "Invoice\nStudio North\n\nTotal: 320.00 EUR\n\nFrom: Studio North"
	if res.Pages[0].Text != want {
		t.Fatalf("text = %q, want %q", res.Pages[0].Text, want)
	}
}

func TestExtractDOCXReadsTextBoxOnce(t *testing.T) {
	box := `<w:p><w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:txbxContent>` + docxPara("Total: 320.00 EUR") +
		`</w:txbxContent></mc:Choice><mc:Fallback><w:pict><w:txbxContent>` + docxPara("Total: 320.00 EUR") +
		`</w:txbxContent></w:pict></mc:Fallback></mc:AlternateContent></w:r></w:p>`
	data := buildStoredZipParts(t, map[string]string{
		"word/document.xml": docxPart("document", `<w:body>`+docxPara("Invoice")+box+docxPara("Thank you")+`</w:body>`),
	})
	res, err := Extract(context.Background(), "x.docx", data)
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Count(res.Pages[0].Text, "Total: 320.00 EUR"); got != 1 || !strings.Contains(res.Pages[0].Text, "Thank you") {
		t.Fatalf("text box read %d times: %q", got, res.Pages[0].Text)
	}
}
