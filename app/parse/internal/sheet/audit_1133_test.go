// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sheet

import (
	"fmt"
	"strings"
	"testing"
	"time"
)

func TestParseXLSXHostileMissingRelsBounded(t *testing.T) {
	const hostileCount = 50_000
	var sheetsXML strings.Builder
	sheetsXML.WriteString(`<sheet name="Valid" sheetId="1" r:id="rId1"/>`)
	for i := 2; i <= hostileCount+1; i++ {
		fmt.Fprintf(&sheetsXML, `<sheet name="Missing%d" sheetId="%d" r:id="rIdMissing"/>`, i, i)
	}
	data := zipOf(t, map[string]string{
		"xl/workbook.xml":            xmlHead + `<workbook ` + xlsxNS + `><sheets>` + sheetsXML.String() + `</sheets></workbook>`,
		"xl/_rels/workbook.xml.rels": xmlHead + `<Relationships ` + relsNS + `><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>`,
		"xl/worksheets/sheet1.xml":   xmlHead + `<worksheet ` + xlsxNS + `><sheetData><row><c><v>ok</v></c></row></sheetData></worksheet>`,
	})

	start := time.Now()
	res, err := ParseXLSX(data)
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("ParseXLSX failed: %v", err)
	}
	if elapsed > 10*time.Second {
		t.Fatalf("ParseXLSX took %v, want < 10s", elapsed)
	}
	if len(res.Sheets) != 1 {
		t.Fatalf("sheets = %d, want 1", len(res.Sheets))
	}
	if len(res.Warnings) > maxSheetWarnings+1 {
		t.Fatalf("warnings = %d, want <= %d", len(res.Warnings), maxSheetWarnings+1)
	}
	if !res.Truncated {
		t.Fatal("expected res.Truncated=true")
	}
}

func TestParseXLSXHostileDuplicateTargetsBounded(t *testing.T) {
	const hostileCount = 50_000
	var sheetsXML strings.Builder
	for i := 1; i <= hostileCount; i++ {
		fmt.Fprintf(&sheetsXML, `<sheet name="Dup%d" sheetId="%d" r:id="rId1"/>`, i, i)
	}
	data := zipOf(t, map[string]string{
		"xl/workbook.xml":            xmlHead + `<workbook ` + xlsxNS + `><sheets>` + sheetsXML.String() + `</sheets></workbook>`,
		"xl/_rels/workbook.xml.rels": xmlHead + `<Relationships ` + relsNS + `><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>`,
		"xl/worksheets/sheet1.xml":   xmlHead + `<worksheet ` + xlsxNS + `><sheetData><row><c><v>42</v></c></row></sheetData></worksheet>`,
	})

	start := time.Now()
	res, err := ParseXLSX(data)
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("ParseXLSX failed: %v", err)
	}
	if elapsed > 10*time.Second {
		t.Fatalf("ParseXLSX took %v, want < 10s", elapsed)
	}
	if len(res.Sheets) != 1 {
		t.Fatalf("sheets = %d, want 1", len(res.Sheets))
	}
	if len(res.Warnings) > maxSheetWarnings+1 {
		t.Fatalf("warnings = %d, want <= %d", len(res.Warnings), maxSheetWarnings+1)
	}
	if !res.Truncated {
		t.Fatal("expected res.Truncated=true")
	}
}

func TestParseWorkbookCapsSheetRefs(t *testing.T) {
	const hostileCount = 50_000
	var xmlBody strings.Builder
	xmlBody.WriteString(xmlHead + `<workbook ` + xlsxNS + `><sheets>`)
	for i := 1; i <= hostileCount; i++ {
		fmt.Fprintf(&xmlBody, `<sheet name="S%d" sheetId="%d" r:id="rId%d"/>`, i, i, i)
	}
	xmlBody.WriteString(`</sheets></workbook>`)

	wb, err := parseWorkbook(strings.NewReader(xmlBody.String()))
	if err != nil {
		t.Fatalf("parseWorkbook failed: %v", err)
	}
	if len(wb.sheets) != maxWorkbookSheetRefs {
		t.Fatalf("len(wb.sheets) = %d, want %d", len(wb.sheets), maxWorkbookSheetRefs)
	}
	if !wb.truncated {
		t.Fatal("expected wb.truncated=true")
	}
}

func TestXLSXDateRejectsNonFiniteFloats(t *testing.T) {
	x := &xlsx{}
	for _, raw := range []string{"NaN", "+NaN", "-NaN", "Inf", "+Inf", "-Inf", " NaN "} {
		if got := x.date(raw); got != raw {
			t.Errorf("xlsx.date(%q) = %q, want original input", raw, got)
		}
	}
	if got := x.date("45000"); got != "2023-03-15" {
		t.Errorf("xlsx.date(45000) = %q, want 2023-03-15", got)
	}
}
