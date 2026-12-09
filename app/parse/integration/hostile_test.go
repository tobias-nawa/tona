// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (linux || darwin || windows) && cgo

package integration

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"testing"
	"time"
)

type result struct {
	Kind  string
	Pages []struct {
		N    int
		Text string
	}
	Sheets []struct {
		Name string
		Rows [][]string
	}
	Warnings  []string
	Truncated bool
}

func zipBytes(t *testing.T, parts map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for name, body := range parts {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(w, body); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

const xlsxHead = `<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>`

func workbook(t *testing.T, sheetBody string) []byte {
	return zipBytes(t, map[string]string{
		"xl/workbook.xml":            `<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>`,
		"xl/_rels/workbook.xml.rels": `<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>`,
		"xl/worksheets/sheet1.xml":   xlsxHead + sheetBody + `</sheetData></worksheet>`,
	})
}

// finish runs one file through the built binary and decodes the answer; it reports the time. Memory is held by the DATA limit of the sandbox: a parse that needed more would not answer.
func finish(t *testing.T, kind string, data []byte) (result, outcome, time.Duration) {
	t.Helper()
	bin := parserBinary(t, false)
	began := time.Now()
	o := start(t, bin, data, "--kind", kind)
	took := time.Since(began)
	var res result
	if o.code == 0 {
		if err := json.Unmarshal([]byte(o.stdout), &res); err != nil {
			t.Fatalf("output is not JSON: %v (%d bytes)", err, len(o.stdout))
		}
	}
	return res, o, took
}

func TestZipBombIsRefused(t *testing.T) {
	big := strings.Repeat(" ", 96<<20) // 96 MiB of spaces inflate from about 100 KiB
	res, o, took := finish(t, "xlsx", workbook(t, `<row><c t="inlineStr"><is><t>`+big+`</t></is></c></row>`))
	if o.code != 0 || len(res.Warnings) == 0 || !strings.Contains(res.Warnings[0], "inflates too much") {
		t.Fatalf("want the refusal as a warning: %v %v", res.Warnings, o)
	}
	if took > 10*time.Second {
		t.Fatalf("took %v", took)
	}
}

func TestHugeSheetIsCutAtTheBudget(t *testing.T) {
	var sb strings.Builder
	for i := 0; i < 700000; i++ {
		fmt.Fprintf(&sb, `<row><c><v>%d</v></c><c><v>%d</v></c></row>`, i*7919%100003, i)
	}
	res, o, took := finish(t, "xlsx", workbook(t, sb.String()))
	if o.code != 0 || !res.Truncated || len(res.Sheets) != 1 {
		t.Fatalf("truncated=%v sheets=%d: %v", res.Truncated, len(res.Sheets), o)
	}
	if n := len(res.Sheets[0].Rows); n*2 > 1_000_000 || n < 400000 {
		t.Fatalf("%d rows", n)
	}
	if len(o.stdout) > 16<<20 {
		t.Fatalf("output is %d bytes, the client reads at most 16 MiB", len(o.stdout))
	}
	if took > 20*time.Second {
		t.Fatalf("took %v", took)
	}
}

func TestDuplicateRidXLSXAmplificationIsBlocked(t *testing.T) {
	var sheetsXML strings.Builder
	for i := 1; i <= 50; i++ {
		fmt.Fprintf(&sheetsXML, `<sheet name="S%d" sheetId="%d" r:id="rId1"/>`, i, i)
	}
	data := zipBytes(t, map[string]string{
		"xl/workbook.xml":            `<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>` + sheetsXML.String() + `</sheets></workbook>`,
		"xl/_rels/workbook.xml.rels": `<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>`,
		"xl/worksheets/sheet1.xml":   xlsxHead + `<row><c><v>99</v></c></row></sheetData></worksheet>`,
	})
	res, o, took := finish(t, "xlsx", data)
	if o.code != 0 || len(res.Sheets) != 1 || len(res.Warnings) == 0 {
		t.Fatalf("expected 1 unique sheet with duplicate warnings: sheets=%d warnings=%v outcome=%v", len(res.Sheets), res.Warnings, o)
	}
	if took > 10*time.Second {
		t.Fatalf("took %v", took)
	}
}

func TestRepeatedODSRowsAreCut(t *testing.T) {
	data := zipBytes(t, map[string]string{"content.xml": `<?xml version="1.0"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:spreadsheet><table:table table:name="T"><table:table-row table:number-rows-repeated="1000000000"><table:table-cell table:number-columns-repeated="16384" office:value-type="string"><text:p>x</text:p></table:table-cell></table:table-row></table:table></office:spreadsheet></office:body></office:document-content>`})
	res, o, took := finish(t, "ods", data)
	if o.code != 0 || !res.Truncated {
		t.Fatalf("truncated=%v: %v", res.Truncated, o)
	}
	if took > 20*time.Second {
		t.Fatalf("took %v", took)
	}
}

// A one-page PDF without a cross-reference table: PDFium rebuilds it.
const onePage = "%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n" +
	"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Resources<</Font<</F1 5 0 R>>>>/Contents 4 0 R>>endobj\n" +
	"4 0 obj<</Length 43>>stream\nBT /F1 12 Tf 20 100 Td (Hello sandbox) Tj ET\nendstream endobj\n" +
	"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\ntrailer<</Root 1 0 R/Size 6>>\n%%EOF\n"

func TestPDFThroughTheSandbox(t *testing.T) {
	res, o, _ := finish(t, "pdf", []byte(onePage))
	if o.code != 0 || len(res.Pages) != 1 || res.Pages[0].N != 1 || !strings.Contains(res.Pages[0].Text, "Hello sandbox") {
		t.Fatalf("%+v: %v", res.Pages, o)
	}
}

func TestHostilePDFEndsWell(t *testing.T) {
	loop := "%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[2 0 R 3 0 R]/Count 999999999>>endobj\n" +
		"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 99999999 99999999]>>endobj\ntrailer<</Root 1 0 R/Size 4>>\n%%EOF\n"
	_, o, took := finish(t, "pdf", []byte(loop))
	if o.signaled || took > 10*time.Second {
		t.Fatalf("signal %d after %v: %v", o.sig, took, o)
	}
}

// Whatever bytes come in, the process ends with 0 or 1, never by a signal.
func TestGarbageNeverCrashes(t *testing.T) {
	junk := [][]byte{nil, []byte("PK\x03\x04garbage"), []byte("%PDF-1.7\n\x00\x00\x00"), bytes.Repeat([]byte{0xff}, 4096), []byte("a,b\x00\xff")}
	for _, kind := range []string{"pdf", "xlsx", "ods", "csv"} {
		for i, data := range junk {
			_, o, _ := finish(t, kind, data)
			if o.signaled || o.code > exitFailed {
				t.Errorf("%s #%d: %v", kind, i, o)
			}
		}
	}
}
