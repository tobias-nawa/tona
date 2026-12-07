// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sheet

import "testing"

// The fuzz targets of scripts/fuzz.sh: any input may fail, none may panic or run away.

func FuzzXLSX(f *testing.F) {
	f.Add(xlsxOf(f, [][2]string{{"S", `<row r="1"><c r="A1" t="inlineStr"><is><t>x</t></is></c></row>`}}, nil))
	f.Fuzz(func(t *testing.T, data []byte) { _, _ = ParseXLSX(data) })
}

func FuzzODS(f *testing.F) {
	f.Add(odsOf(f, `<table:table table:name="T"><table:table-row><table:table-cell office:value-type="string"><text:p>x</text:p></table:table-cell></table:table-row></table:table>`))
	f.Fuzz(func(t *testing.T, data []byte) { _, _ = ParseODS(data) })
}

func FuzzCSV(f *testing.F) {
	f.Add([]byte("a,b\n\"c\nd\",e\n"))
	f.Fuzz(func(t *testing.T, data []byte) { _, _ = ParseCSV(data) })
}
