// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import "github.com/tobias-nawa/tona/app/internal/index"

// searchLimitBytes is how much of the document's text the search index holds when the text is longer than its cap, else 0.
func searchLimitBytes(d Document) int {
	total := 0
	for _, p := range d.Pages {
		total += len(p.Text)
	}
	if !index.MayHitChunkCap(len(d.Pages), total) {
		return 0 // cheap exit: every normal document
	}
	kept, limited := index.PageSearchLimit(pageStringsWithMeta(d.OrigName, d.Pages, d.StructuredJSON))
	if !limited {
		return 0
	}
	return kept
}
