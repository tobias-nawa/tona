// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"errors"
	"fmt"
	"io/fs"
	"path/filepath"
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

// ErrEmptyArchive means the workspace holds user files but the archive would hold none. Failing the run keeps
// retention from deleting older good archives in favor of an empty one.
var ErrEmptyArchive = errors.New("backup would contain no workspace files although the data directory is not empty; nothing was written")

// guardEmptyArchive rejects a zero-file archive when the data directory has user content. items is the
// current candidate list: pass the collected list to catch a walk that missed everything, and the
// restorable list to catch a name filter that dropped everything.
func guardEmptyArchive(absData string, items []sourceItem) error {
	if len(items) > 0 {
		return nil
	}
	found := false
	err := filepath.WalkDir(absData, func(cur string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil || cur == absData {
			return nil
		}
		rel, relErr := filepath.Rel(absData, cur)
		if relErr != nil {
			return nil
		}
		relPosix := filepath.ToSlash(rel)
		switch {
		case d.IsDir():
			if shouldSkipDir(relPosix, d.Name()) {
				return filepath.SkipDir
			}
		case d.Type().IsRegular() && !shouldSkipFile(relPosix, d.Name()):
			found = true
			return filepath.SkipAll
		}
		return nil
	})
	if err != nil {
		return fmt.Errorf("inspect data directory: %w", err)
	}
	if found {
		return ErrEmptyArchive
	}
	return nil
}
