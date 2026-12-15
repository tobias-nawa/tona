// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sheet

import "github.com/tobias-nawa/tona/parse/internal/doc"

// builder collects the rows of one sheet under the budget of the run.
type builder struct {
	budget  *doc.Budget
	rows    [][]string
	clipped bool
}

// add appends a row. Trailing empty cells are cut and an empty row is dropped without cost. times is how often the
// row repeats (ODS); a repeated row is charged every time, so a repeat count cannot outgrow the budget.
func (b *builder) add(cells []string, times int) error {
	n := len(cells)
	for n > 0 && cells[n-1] == "" {
		n--
	}
	if n == 0 || times <= 0 {
		return nil
	}
	cells = cells[:n]
	if err := b.budget.Cells(n); err != nil {
		return err
	}
	rawSize, jsonSize := 0, 0
	for i, c := range cells {
		// Check remaining text budget before cloning an oversized cell so a wide row cannot spike memory.
		if len(c) > doc.MaxCellBytes && b.budget.TextRemaining() < doc.MaxCellBytes-3 {
			return doc.ErrBudget
		}
		var cut bool
		cells[i], cut = doc.Clip(c)
		b.clipped = b.clipped || cut
		escLen := doc.JSONEscapedLen(cells[i])
		if err := b.budget.TextBytes(len(cells[i]), escLen); err != nil {
			return err
		}
		rawSize += len(cells[i])
		jsonSize += escLen
	}
	b.rows = append(b.rows, append([]string(nil), cells...))
	for times--; times > 0; times-- {
		if err := b.budget.Cells(n); err != nil {
			return err
		}
		if err := b.budget.TextBytes(rawSize, jsonSize); err != nil {
			return err
		}
		b.rows = append(b.rows, append([]string(nil), cells...))
	}
	return nil
}
