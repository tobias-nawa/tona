// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package charts

import (
	"archive/zip"
	"bytes"
	"encoding/xml"
	"fmt"
	"image/png"
	"math"
	"strings"
	"testing"
)

// buildTestXLSX creates a real multi-sheet .xlsx archive in memory using only the Go standard library.
func buildTestXLSX(t *testing.T, sheets map[string][][]string, order []string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)

	var wbSheets strings.Builder
	var rels strings.Builder
	for i, name := range order {
		idx := i + 1
		fmt.Fprintf(&wbSheets, `<sheet name="%s" sheetId="%d" r:id="rId%d"/>`, escXML(name), idx, idx)
		fmt.Fprintf(&rels, `<Relationship Id="rId%d" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet%d.xml"/>`, idx, idx)
	}
	writeZipEntry(t, zw, "xl/workbook.xml",
		`<?xml version="1.0" encoding="UTF-8"?>`+
			`<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">`+
			`<sheets>`+wbSheets.String()+`</sheets></workbook>`)
	writeZipEntry(t, zw, "xl/_rels/workbook.xml.rels",
		`<?xml version="1.0" encoding="UTF-8"?>`+
			`<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">`+
			rels.String()+`</Relationships>`)

	for i, name := range order {
		writeZipEntry(t, zw, fmt.Sprintf("xl/worksheets/sheet%d.xml", i+1), buildSheetXML(sheets[name]))
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func buildSheetXML(rows [][]string) string {
	var sb strings.Builder
	sb.WriteString(`<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>`)
	for rIdx, row := range rows {
		fmt.Fprintf(&sb, `<row r="%d">`, rIdx+1)
		for cIdx, val := range row {
			ref := fmt.Sprintf("%c%d", 'A'+cIdx, rIdx+1)
			fmt.Fprintf(&sb, `<c r="%s" t="inlineStr"><is><t>%s</t></is></c>`, ref, escXML(val))
		}
		sb.WriteString(`</row>`)
	}
	sb.WriteString(`</sheetData></worksheet>`)
	return sb.String()
}

func writeZipEntry(t *testing.T, zw *zip.Writer, name, body string) {
	t.Helper()
	w, err := zw.Create(name)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write([]byte(body)); err != nil {
		t.Fatal(err)
	}
}

func escXML(s string) string {
	var b bytes.Buffer
	_ = xml.EscapeText(&b, []byte(s))
	return b.String()
}

func sampleWorkbook(t *testing.T) *Workbook {
	t.Helper()
	xlsx := buildTestXLSX(t, map[string][][]string{
		"Q1 Revenue": {
			{"Region", "Quarter", "Revenue", "Cost"},
			{"North", "Q1", "12000.50 EUR", "8000.25 EUR"},
			{"North", "Q2", "15000.25 EUR", "9000.50 EUR"},
			{"South", "Q1", "9500.00 EUR", "6200.00 EUR"},
			{"South", "Q2", "11200.00 EUR", "7100.00 EUR"},
			{"East", "Q1", "7800.00 EUR", "5000.00 EUR"},
			{"West", "Q1", "14100.00 EUR", "8900.00 EUR"},
		},
		"Monthly Trend": {
			{"Month", "Visits", "Signups"},
			{"Jan", "1240", "88"},
			{"Feb", "1580", "114"},
			{"Mar", "1920", "149"},
		},
	}, []string{"Q1 Revenue", "Monthly Trend"})
	wb, err := ParseWorkbook("regional-sales.xlsx", xlsx)
	if err != nil {
		t.Fatalf("ParseWorkbook: %v", err)
	}
	return wb
}

func assertNear(t *testing.T, got, want float64, label string) {
	t.Helper()
	if math.Abs(got-want) > 1e-6 {
		t.Errorf("%s: got %.6f, want %.6f", label, got, want)
	}
}

func TestComputeBarLineAndHorizontalBarFromXLSX(t *testing.T) {
	wb := sampleWorkbook(t)
	if len(wb.Sheets) != 2 {
		t.Fatalf("expected 2 sheets, got %d", len(wb.Sheets))
	}

	// 1. Bar chart: sum Revenue and Cost by Region on Q1 Revenue
	bar, err := Compute(wb, Spec{
		Source: "src1",
		Sheet:  "Q1 Revenue",
		Kind:   KindBar,
		Title:  "Revenue vs Cost by Region",
		X:      "Region",
		Y:      []string{"Revenue", "Cost"},
		Agg:    AggSum,
	})
	if err != nil {
		t.Fatalf("Compute bar: %v", err)
	}
	if bar.Spec.File != "regional-sales.xlsx" || bar.Spec.Sheet != "Q1 Revenue" {
		t.Errorf("unexpected attribution: %+v", bar.Spec)
	}
	if bar.Spec.Unit != "EUR" {
		t.Errorf("expected detected unit EUR, got %q", bar.Spec.Unit)
	}
	wantCats := []string{"North", "South", "East", "West"}
	if strings.Join(bar.Categories, ",") != strings.Join(wantCats, ",") {
		t.Fatalf("categories = %v, want %v", bar.Categories, wantCats)
	}
	assertNear(t, bar.Series[0].Values[0], 27000.75, "North Revenue")
	assertNear(t, bar.Series[0].Values[1], 20700.00, "South Revenue")
	assertNear(t, bar.Series[0].Values[2], 7800.00, "East Revenue")
	assertNear(t, bar.Series[0].Values[3], 14100.00, "West Revenue")
	assertNear(t, bar.Series[1].Values[0], 17000.75, "North Cost")
	assertNear(t, bar.Series[1].Values[1], 13300.00, "South Cost")

	// 2. Line chart from second sheet
	line, err := Compute(wb, Spec{
		Source: "src1",
		Sheet:  "Monthly Trend",
		Kind:   KindLine,
		Title:  "Monthly Traffic",
		X:      "Month",
		Y:      []string{"Visits", "Signups"},
		Agg:    AggNone,
	})
	if err != nil {
		t.Fatalf("Compute line: %v", err)
	}
	assertNear(t, line.Series[0].Values[0], 1240, "Jan Visits")
	assertNear(t, line.Series[0].Values[2], 1920, "Mar Visits")
	assertNear(t, line.Series[1].Values[1], 114, "Feb Signups")

	// 3. Horizontal bar chart with row filter ("only North and South") and average aggregation
	hbar, err := Compute(wb, Spec{
		Source:  "src1",
		Sheet:   "Q1 Revenue",
		Kind:    KindHorizontalBar,
		Title:   "Average Revenue (North & South)",
		X:       "Region",
		Y:       []string{"Revenue"},
		Agg:     AggAvg,
		Filters: []Filter{{Column: "Region", Op: "in", Values: []string{"North", "South"}}},
		Colors:  []string{"#1e40af"},
	})
	if err != nil {
		t.Fatalf("Compute horizontal_bar: %v", err)
	}
	if len(hbar.Categories) != 2 || hbar.Categories[0] != "North" || hbar.Categories[1] != "South" {
		t.Fatalf("filtered categories = %v", hbar.Categories)
	}
	assertNear(t, hbar.Series[0].Values[0], 13500.375, "North avg Revenue")
	assertNear(t, hbar.Series[0].Values[1], 10350.0, "South avg Revenue")
	if !hbar.Series[0].Custom || hbar.Series[0].Color != "#1e40af" {
		t.Errorf("custom color not preserved: %+v", hbar.Series[0])
	}
	if hbar.FilterText != "Region: North, South" {
		t.Errorf("unexpected FilterText: %q", hbar.FilterText)
	}
}

func TestCSVAndExactRationalArithmetic(t *testing.T) {
	// European semicolon CSV with comma decimals and exact 0.10 + 0.20 = 0.30 check
	csvData := "Region;Amount\nNorth;0,10 €\nNorth;0,20 €\nSouth;1.250,50 €\nSouth;(50,50 €)\n"
	wb, err := ParseWorkbook("sales-eu.csv", []byte(csvData))
	if err != nil {
		t.Fatalf("ParseWorkbook csv: %v", err)
	}
	c, err := Compute(wb, Spec{
		Source: "csv1",
		Kind:   KindBar,
		Title:  "Sales",
		X:      "Region",
		Y:      []string{"Amount"},
		Agg:    AggSum,
	})
	if err != nil {
		t.Fatalf("Compute csv: %v", err)
	}
	if c.Series[0].Values[0] != 0.3 {
		t.Errorf("expected exact 0.3, got %.17g", c.Series[0].Values[0])
	}
	if c.Series[0].Values[1] != 1200 {
		t.Errorf("expected exact 1200 (1250.50 - 50.50), got %.17g", c.Series[0].Values[1])
	}
}

func TestRenderSVGAndPNGAllKindsAndThemes(t *testing.T) {
	wb := sampleWorkbook(t)
	specs := []Spec{
		{Source: "s", Sheet: "Q1 Revenue", Kind: KindBar, Title: "Bar <script>alert(1)</script>", X: "Region", Y: []string{"Revenue", "Cost"}},
		{Source: "s", Sheet: "Monthly Trend", Kind: KindLine, Title: "Trend", X: "Month", Y: []string{"Visits", "Signups"}, Agg: AggNone},
		{Source: "s", Sheet: "Q1 Revenue", Kind: KindHorizontalBar, Title: "Filtered", X: "Region", Y: []string{"Revenue"}, Filters: []Filter{{Column: "Region", Op: "in", Values: []string{"North", "South"}}}},
	}
	for _, sp := range specs {
		c, err := Compute(wb, sp)
		if err != nil {
			t.Fatalf("Compute %s: %v", sp.Kind, err)
		}
		for _, theme := range []string{"light", "dark"} {
			svg := RenderSVG(*c, RenderOptions{Theme: theme})
			if !strings.HasPrefix(svg, "<svg ") || !strings.Contains(svg, "</svg>") {
				t.Errorf("%s/%s: invalid SVG envelope", sp.Kind, theme)
			}
			if strings.Contains(svg, "<script>") {
				t.Errorf("%s/%s: unescaped script tag in SVG", sp.Kind, theme)
			}
			if !strings.Contains(svg, "regional-sales.xlsx") || !strings.Contains(svg, c.Spec.Sheet) {
				t.Errorf("%s/%s: SVG missing file/sheet attribution", sp.Kind, theme)
			}
			var parsed any
			if err := xml.Unmarshal([]byte(svg), &parsed); err != nil {
				t.Errorf("%s/%s: SVG is not well-formed XML: %v", sp.Kind, theme, err)
			}

			pngBytes, err := RenderPNG(*c, RenderOptions{Theme: theme})
			if err != nil {
				t.Fatalf("%s/%s: RenderPNG error: %v", sp.Kind, theme, err)
			}
			img, err := png.Decode(bytes.NewReader(pngBytes))
			if err != nil {
				t.Fatalf("%s/%s: png.Decode error: %v", sp.Kind, theme, err)
			}
			if img.Bounds().Dx() < 1000 || img.Bounds().Dy() < 600 {
				t.Errorf("%s/%s: unexpected PNG size %v", sp.Kind, theme, img.Bounds())
			}
		}
	}
}

func TestFont5x7GermanUmlautsAndSymbols(t *testing.T) {
	qGlyph := font5x7['?']
	required := "\u00c4\u00d6\u00dc\u00e4\u00f6\u00fc\u00df\u00b0\u20ac\u2013\u2014\u00b7\u00a7\u00e9\u00e8\u00ea\u00e1\u00e0\u00f1\u00e7"
	for _, r := range required {
		g, ok := font5x7[r]
		if !ok {
			t.Errorf("missing font5x7 glyph for %q (U+%04X)", r, r)
			continue
		}
		if g == qGlyph {
			t.Errorf("glyph for %q (U+%04X) matches fallback '?'", r, r)
		}
	}

	label := "H\u00f6chsttemp. 2 \u00b0C \u00b7 15.150 \u20ac"
	for _, r := range label {
		if _, ok := font5x7[r]; !ok {
			t.Errorf("label rune %q (U+%04X) would fall back to '?'", r, r)
		}
	}
	c := Computed{
		Spec: Spec{
			Kind:  KindBar,
			Title: label,
			Unit:  "\u00b0C",
		},
		Categories: []string{"M\u00e4rz", "\u00c4nderung", "Gr\u00f6\u00dfe"},
		Series: []Series{
			{Name: "H\u00f6chstwert", Values: []float64{2, 15, 22}},
		},
	}
	pngBytes, err := RenderPNG(c, RenderOptions{Theme: "light"})
	if err != nil {
		t.Fatalf("RenderPNG failed: %v", err)
	}
	if _, err := png.Decode(bytes.NewReader(pngBytes)); err != nil {
		t.Fatalf("png.Decode failed: %v", err)
	}
}
