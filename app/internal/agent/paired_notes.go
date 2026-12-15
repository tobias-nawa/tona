// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"

	"github.com/tobias-nawa/tona/app/internal/notes"
)

// pairedAppendMakesLocal reports whether a paired device's append would declare local scope. Appending to an empty
// note or to an open "---" header can complete a local frontmatter, so the resulting text counts, not only the added text.
func pairedAppendMakesLocal(ctx context.Context, added, next string) bool {
	return PairedDeviceFromContext(ctx) && (notes.HasLocalFrontmatter(added) || notes.HasLocalFrontmatter(next))
}
