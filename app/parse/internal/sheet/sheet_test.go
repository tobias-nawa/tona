// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sheet

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

func rowsOf(t *testing.T, res *doc.Result, sheet int) [][]string {
	t.Helper()
	if len(res.Sheets) <= sheet {
		t.Fatalf("want sheet %d, have %d sheets", sheet, len(res.Sheets))
	}
	return res.Sheets[sheet].Rows
}

func TestXLSXTypesAndShared(t *testing.T) {
	styles := xmlHead + `<styleSheet ` + xlsxNS + `><numFmts count="1"><numFmt numFmtId="164" formatCode="yyyy\-mm\-dd"/></numFmts>` +
		`<cellXfs count="3"><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/></cellXfs></styleSheet>`
	shared := xmlHead + `<sst ` + xlsxNS + `><si><t>Region</t></si><si><r><t>No</t></r><r><t xml:space="preserve">rth</t></r><rPh><t>ignored</t></rPh></si></sst>`
	data := xlsxOf(t, [][2]string{
		{"Sales", `<row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="inlineStr"><is><t>inline</t></is></c></row>` +
			`<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2" s="1"><v>46355</v></c><c r="C2" s="2"><v>46355.5</v></c><c r="D2" t="b"><v>1</v></c><c r="E2"><f>1+1</f><v>2</v></c></row>` +
			`<row r="3"/><row r="4"><c r="A4" t="e"><v>#DIV/0!</v></c></row>`},
		{"Second", `<row><c><v>1</v></c><c><v>2</v></c></row>`},
	}, map[string]string{"xl/sharedStrings.xml": shared, "xl/styles.xml": styles})
	res, err := ParseXLSX(data)
	if err != nil {
		t.Fatal(err)
	}
	want := [][]string{
		{"Region", "", "inline"},
		{"North", "2026-11-29", "2026-11-29 12:00:00", "TRUE", "2"},
		{"#DIV/0!"},
	}
	if got := rowsOf(t, res, 0); !reflect.DeepEqual(got, want) {
		t.Fatalf("rows\n got %q\nwant %q", got, want)
	}
	if got := rowsOf(t, res, 1); !reflect.DeepEqual(got, [][]string{{"1", "2"}}) {
		t.Fatalf("second sheet %q", got)
	}
	if res.Truncated || len(res.Warnings) != 0 {
		t.Fatalf("unexpected truncated=%v warnings=%v", res.Truncated, res.Warnings)
	}
}

func TestXLSXRejectsOtherFiles(t *testing.T) {
	for name, data := range map[string][]byte{
		"not a zip":  []byte("hello"),
		"empty zip":  zipOf(t, map[string]string{"a.txt": "x"}),
		"empty file": nil,
	} {
		if _, err := ParseXLSX(data); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
}

func TestXLSXWideSparseSheet(t *testing.T) {
	// One cell in the last row and one in the last column: the result must not grow with the position
	data := xlsxOf(t, [][2]string{{"S", `<row r="1"><c r="A1"><v>x</v></c></row><row r="1048576"><c r="XFD1048576"><v>y</v></c></row>`}}, nil)
	res, err := ParseXLSX(data)
	if err != nil {
		t.Fatal(err)
	}
	rows := rowsOf(t, res, 0)
	if len(rows) != 2 || rows[0][0] != "x" || rows[1][len(rows[1])-1] != "y" {
		t.Fatalf("rows %q", rows)
	}
}

func TestXLSXColumnBeyondLimitIsDropped(t *testing.T) {
	data := xlsxOf(t, [][2]string{{"S", `<row><c r="AAAA1"><v>x</v></c><c r="B1"><v>ok</v></c></row>`}}, nil)
	res, err := ParseXLSX(data)
	if err != nil {
		t.Fatal(err)
	}
	if got := rowsOf(t, res, 0); len(got) != 1 {
		t.Fatalf("rows %q", got)
	}
}

func TestXLSXManyRowsEndsAtTheBudget(t *testing.T) {
	var sb strings.Builder
	for i := 0; i < doc.MaxCells/2+10; i++ {
		// Varied numbers: a repetitive sheet would hit the inflation check first
		fmt.Fprintf(&sb, `<row><c><v>%d</v></c><c><v>%d</v></c></row>`, i*7919%100003, i)
	}
	res, err := ParseXLSX(xlsxOf(t, [][2]string{{"S", sb.String()}, {"T", `<row><c><v>1</v></c></row>`}}, nil))
	if err != nil {
		t.Fatal(err)
	}
	if !res.Truncated {
		t.Fatal("want truncated")
	}
	if n := len(rowsOf(t, res, 0)) * 2; n > doc.MaxCells {
		t.Fatalf("%d cells, limit %d", n, doc.MaxCells)
	}
}

func TestXLSXEntityBombIsRefused(t *testing.T) {
	var dtd strings.Builder
	dtd.WriteString(`<!DOCTYPE x [<!ENTITY a0 "lol">`)
	for i := 1; i < 10; i++ {
		dtd.WriteString(`<!ENTITY a` + string(rune('0'+i)) + ` "` + strings.Repeat("&a"+string(rune('0'+i-1))+";", 10) + `">`)
	}
	dtd.WriteString(`]>`)
	data := xlsxOf(t, [][2]string{{"S", `<row><c t="inlineStr"><is><t>&a9;</t></is></c></row>`}}, map[string]string{
		"xl/worksheets/sheet1.xml": xmlHead + dtd.String() + `<worksheet ` + xlsxNS + `><sheetData><row><c t="inlineStr"><is><t>&a9;</t></is></c></row></sheetData></worksheet>`,
	})
	res, err := ParseXLSX(data)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range res.Sheets {
		for _, r := range s.Rows {
			for _, c := range r {
				if len(c) > 1000 {
					t.Fatalf("an entity was expanded to %d bytes", len(c))
				}
			}
		}
	}
	if len(res.Warnings) == 0 {
		t.Fatal("want a warning for the refused sheet")
	}
}

func TestXLSXDeepNestingIsRefused(t *testing.T) {
	deep := strings.Repeat("<a>", doc.MaxXMLDepth+10)
	res, err := ParseXLSX(xlsxOf(t, [][2]string{{"S", deep}}, nil))
	if err != nil {
		t.Fatal(err)
	}
	if !res.Truncated {
		t.Fatal("want truncated for nesting past the limit")
	}
}

func TestXLSXInflationBombIsRefused(t *testing.T) {
	// 64 MiB of spaces deflate to about 64 KiB: above the floor and above the ratio
	big := strings.Repeat(" ", 64<<20)
	data := xlsxOf(t, [][2]string{{"S", `<row><c t="inlineStr"><is><t>` + big + `</t></is></c></row>`}}, nil)
	res, err := ParseXLSX(data)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Warnings) == 0 || !strings.Contains(res.Warnings[0], errBomb.Error()) {
		t.Fatalf("want the bomb warning, got %v", res.Warnings)
	}
}

func TestXLSXTooManyEntries(t *testing.T) {
	parts := map[string]string{}
	for i := 0; i <= maxEntries; i++ {
		parts[strings.Repeat("a", 1)+string(rune('A'+i%26))+"/"+strings.Repeat("b", i%50)+string(rune(0x4e00+i))] = ""
	}
	if _, err := ParseXLSX(zipOf(t, parts)); err == nil || !strings.Contains(err.Error(), "entries") {
		t.Fatalf("want the entry limit, got %v", err)
	}
}

func TestCapReaderStopsAtTheLimit(t *testing.T) {
	r := &capReader{rc: nopCloser{strings.NewReader(strings.Repeat("x", 100))}, left: 10, name: "p"}
	buf := make([]byte, 1000)
	n, err := r.Read(buf)
	if n != 10 || err != nil {
		t.Fatalf("first read %d %v", n, err)
	}
	if _, err := r.Read(buf); err == nil || !strings.Contains(err.Error(), errTooBig.Error()) {
		t.Fatalf("second read: %v", err)
	}
}

type nopCloser struct{ *strings.Reader }

func (nopCloser) Close() error { return nil }
