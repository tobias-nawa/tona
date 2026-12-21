// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package office

import (
	"strings"
	"testing"
)

const wNS = `xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"`

func wPart(root, body string) string {
	return `<w:` + root + ` ` + wNS + `>` + body + `</w:` + root + `>`
}

func wPara(text string) string { return `<w:p><w:r><w:t>` + text + `</w:t></w:r></w:p>` }

func TestParseDOCXReadsHeaderAndFooterOnce(t *testing.T) {
	docx := makeZip(t, map[string]string{
		"word/document.xml": wPart("document", `<w:body>`+wPara("Total: 320.00 EUR")+`</w:body>`),
		"word/header1.xml":  wPart("hdr", wPara("Invoice")),
		"word/header2.xml":  wPart("hdr", wPara("Invoice")+wPara("Studio North")),
		"word/footer1.xml":  wPart("ftr", wPara("From: Studio North")+wPara("1")),
	})
	res, err := ParseDOCX(docx)
	if err != nil || len(res.Pages) != 1 {
		t.Fatalf("ParseDOCX: %v %+v", err, res)
	}
	want := "Invoice\nStudio North\nTotal: 320.00 EUR\nFrom: Studio North"
	if res.Pages[0].Text != want {
		t.Fatalf("text = %q, want %q", res.Pages[0].Text, want)
	}
}

func TestParseDOCXReadsTextBoxOnce(t *testing.T) {
	box := `<w:p><w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:txbxContent>` + wPara("Total: 320.00 EUR") +
		`</w:txbxContent></mc:Choice><mc:Fallback><w:pict><w:txbxContent>` + wPara("Total: 320.00 EUR") +
		`</w:txbxContent></w:pict></mc:Fallback></mc:AlternateContent></w:r></w:p>`
	docx := makeZip(t, map[string]string{
		"word/document.xml": wPart("document", `<w:body>`+wPara("Invoice")+box+wPara("Thank you")+`</w:body>`),
	})
	res, err := ParseDOCX(docx)
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Count(res.Pages[0].Text, "Total: 320.00 EUR"); got != 1 {
		t.Fatalf("text box read %d times: %q", got, res.Pages[0].Text)
	}
	if !strings.Contains(res.Pages[0].Text, "Thank you") {
		t.Fatalf("text after the text box lost: %q", res.Pages[0].Text)
	}
}
