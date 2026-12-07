// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sheet

import (
	"reflect"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

func TestODSValuesAndRepeats(t *testing.T) {
	body := `<table:table table:name="Data">` +
		`<table:table-row><table:table-cell office:value-type="string"><text:p>Name</text:p><text:p>second line</text:p></table:table-cell>` +
		`<table:table-cell table:number-columns-repeated="3"/><table:table-cell office:value-type="float" office:value="1.5"><text:p>1,50</text:p></table:table-cell></table:table-row>` +
		`<table:table-row table:number-rows-repeated="2"><table:table-cell office:value-type="date" office:date-value="2026-11-29"><text:p>29.11.2026</text:p></table:table-cell>` +
		`<table:table-cell office:value-type="boolean" office:boolean-value="true"/><table:table-cell office:value-type="string"><text:p>a<text:s text:c="2"/>b</text:p></table:table-cell></table:table-row>` +
		`<table:table-row table:number-rows-repeated="1048576"><table:table-cell table:number-columns-repeated="16384"/></table:table-row></table:table>` +
		`<table:table table:name="Empty"/>`
	res, err := ParseODS(odsOf(t, body))
	if err != nil {
		t.Fatal(err)
	}
	want := [][]string{
		{"Name\nsecond line", "", "", "", "1.5"},
		{"2026-11-29", "TRUE", "a  b"},
		{"2026-11-29", "TRUE", "a  b"},
	}
	if got := rowsOf(t, res, 0); !reflect.DeepEqual(got, want) {
		t.Fatalf("rows\n got %q\nwant %q", got, want)
	}
	if len(res.Sheets) != 2 || res.Sheets[1].Name != "Empty" || res.Truncated {
		t.Fatalf("sheets %+v truncated=%v", res.Sheets, res.Truncated)
	}
}

func TestODSRepeatedRowsEndAtTheBudget(t *testing.T) {
	body := `<table:table table:name="T"><table:table-row table:number-rows-repeated="99999999">` +
		`<table:table-cell office:value-type="string"><text:p>x</text:p></table:table-cell></table:table-row></table:table>`
	res, err := ParseODS(odsOf(t, body))
	if err != nil {
		t.Fatal(err)
	}
	if !res.Truncated || len(rowsOf(t, res, 0)) > doc.MaxCells {
		t.Fatalf("truncated=%v rows=%d", res.Truncated, len(rowsOf(t, res, 0)))
	}
}

func TestODSRejectsOtherFiles(t *testing.T) {
	if _, err := ParseODS(zipOf(t, map[string]string{"x": "y"})); err == nil {
		t.Fatal("want an error")
	}
	if _, err := ParseODS([]byte("plain")); err == nil {
		t.Fatal("want an error")
	}
}

func TestODSDeepNesting(t *testing.T) {
	body := `<table:table table:name="T">` + strings.Repeat("<a>", doc.MaxXMLDepth+5)
	res, err := ParseODS(odsOf(t, body))
	if err != nil {
		t.Fatal(err)
	}
	if !res.Truncated {
		t.Fatal("want truncated")
	}
}

func TestCSV(t *testing.T) {
	cases := map[string]struct {
		in   string
		want [][]string
	}{
		"bom quotes newline": {"\xef\xbb\xbfName,Note\n\"Keller, Anna\",\"said \"\"yes\"\"\"\nB,\"two\nlines\"\n", [][]string{{"Name", "Note"}, {"Keller, Anna", `said "yes"`}, {"B", "two\nlines"}}},
		"semicolon":          {"a;b;c\n1;2;3\n", [][]string{{"a", "b", "c"}, {"1", "2", "3"}}},
		"tab and ragged":     {"a\tb\n1\n\n3\t4\t5\n", [][]string{{"a", "b"}, {"1"}, {"3", "4", "5"}}},
		"latin1":             {"caf\xe9;x\n", [][]string{{"café", "x"}}},
		"bad quote":          {"a,b\"c,d\n", [][]string{{"a", "b\"c", "d"}}},
	}
	for name, c := range cases {
		res, err := ParseCSV([]byte(c.in))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if got := rowsOf(t, res, 0); !reflect.DeepEqual(got, c.want) {
			t.Errorf("%s:\n got %q\nwant %q", name, got, c.want)
		}
	}
}

func TestCSVRefusesBinary(t *testing.T) {
	if _, err := ParseCSV([]byte("a,b\x00c")); err == nil {
		t.Fatal("want an error for NUL bytes")
	}
}

func TestCSVBudget(t *testing.T) {
	res, err := ParseCSV([]byte(strings.Repeat("a,b,c,d\n", doc.MaxCells/4+100)))
	if err != nil {
		t.Fatal(err)
	}
	if !res.Truncated {
		t.Fatal("want truncated")
	}
}

func TestCSVLongCellIsClipped(t *testing.T) {
	res, err := ParseCSV([]byte("a," + strings.Repeat("é", doc.MaxCellBytes) + "\n"))
	if err != nil {
		t.Fatal(err)
	}
	cell := rowsOf(t, res, 0)[0][1]
	if len(cell) > doc.MaxCellBytes || !res.Truncated {
		t.Fatalf("cell %d bytes, truncated=%v", len(cell), res.Truncated)
	}
}
