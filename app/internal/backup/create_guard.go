// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/notes"
)

// maxReportedWarnings keeps status and API payloads small when a workspace holds many unrestorable names.
const maxReportedWarnings = 20

// restorableItems applies the path rules Verify and Restore enforce, so every archive Create writes
// verifies. Offending files stay out of the archive and are reported as warnings; the first file in
// sorted order wins a case or NFC collision.
func restorableItems(items []sourceItem) ([]sourceItem, []string) {
	kept := make([]sourceItem, 0, len(items))
	seen := make(map[string]string, len(items))
	var warnings []string
	skip := func(rel, why string) {
		if len(warnings) < maxReportedWarnings {
			warnings = append(warnings, fmt.Sprintf("skipped %q: %s", rel, why))
		}
	}
	skipped := 0
	for _, it := range items {
		why := unrestorableReason(it.relPosix)
		if why == "" {
			folded := strings.ToLower(notes.NormalizeNFC(it.relPosix))
			if prev, clash := seen[folded]; clash {
				why = fmt.Sprintf("name collides with %q on case-insensitive file systems", prev)
			} else {
				seen[folded] = it.relPosix
			}
		}
		if why != "" {
			skipped++
			skip(it.relPosix, why)
			continue
		}
		kept = append(kept, it)
	}
	if skipped > len(warnings) {
		warnings = append(warnings, fmt.Sprintf("and %d more files skipped", skipped-len(warnings)))
	}
	return kept, warnings
}

func unrestorableReason(rel string) string {
	if !utf8.ValidString(rel) {
		return "name is not valid UTF-8"
	}
	if err := validateZipPath(rel); err != nil {
		return "name cannot be restored on every platform"
	}
	if isForbiddenArchiveEntry(rel) {
		return "reserved name"
	}
	return ""
}
