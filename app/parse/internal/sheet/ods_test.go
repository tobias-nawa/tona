// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package sheet

import (
	"fmt"
	"strings"
	"testing"
)

func TestODSSheetCountCap(t *testing.T) {
	var exact strings.Builder
	for i := 1; i <= maxSheets; i++ {
		fmt.Fprintf(&exact, `<table:table table:name="S%d"><table:table-row><table:table-cell office:value-type="string"><text:p>v%d</text:p></table:table-cell></table:table-row></table:table>`, i, i)
	}
	exactRes, err := ParseODS(odsOf(t, exact.String()))
	if err != nil {
		t.Fatalf("ParseODS(%d sheets): %v", maxSheets, err)
	}
	if exactRes.Truncated || len(exactRes.Sheets) != maxSheets || len(exactRes.Warnings) != 0 {
		t.Fatalf("exact limit: truncated=%v sheets=%d warnings=%v", exactRes.Truncated, len(exactRes.Sheets), exactRes.Warnings)
	}

	var over strings.Builder
	for i := 1; i <= maxSheets+25; i++ {
		fmt.Fprintf(&over, `<table:table table:name="S%d"><table:table-row><table:table-cell office:value-type="string"><text:p>v%d</text:p></table:table-cell></table:table-row></table:table>`, i, i)
	}
	overRes, err := ParseODS(odsOf(t, over.String()))
	if err != nil {
		t.Fatalf("ParseODS(%d sheets): %v", maxSheets+25, err)
	}
	if !overRes.Truncated {
		t.Fatal("expected Truncated == true when ODS exceeds maxSheets")
	}
	if len(overRes.Sheets) != maxSheets {
		t.Fatalf("expected exactly %d sheets, got %d", maxSheets, len(overRes.Sheets))
	}
	wantWarn := fmt.Sprintf("workbook exceeds %d sheet limit", maxSheets)
	if len(overRes.Warnings) == 0 || !strings.Contains(overRes.Warnings[len(overRes.Warnings)-1], wantWarn) {
		t.Fatalf("expected warning %q, got %v", wantWarn, overRes.Warnings)
	}
}
