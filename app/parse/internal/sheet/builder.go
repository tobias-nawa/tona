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
	if n == 0 {
		return nil
	}
	cells = cells[:n]
	size := 0
	for i, c := range cells {
		var cut bool
		cells[i], cut = doc.Clip(c)
		b.clipped = b.clipped || cut
		size += len(cells[i])
	}
	for ; times > 0; times-- {
		if err := b.budget.Cells(n); err != nil {
			return err
		}
		if err := b.budget.Text(size); err != nil {
			return err
		}
		b.rows = append(b.rows, append([]string(nil), cells...))
	}
	return nil
}
