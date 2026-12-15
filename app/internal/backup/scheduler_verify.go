// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"fmt"
	"os"
	"sort"
	"strings"
)

// verifyCreated proves a fresh archive restorable before retention may delete older good archives or the
// archive is uploaded. A failing archive is removed so it never counts as a backup.
func verifyCreated(res *CreateResult, passphrase string) error {
	if _, err := Verify(res.Path, passphrase); err != nil {
		_ = os.Remove(res.Path)
		return fmt.Errorf("new backup failed verification and was discarded: %w", err)
	}
	return nil
}

// warningSummary joins create warnings for the run status shown to the user.
func warningSummary(warnings []string) string {
	return strings.Join(warnings, "; ")
}

// CreateVerified writes an archive and proves it restorable before any caller streams, uploads, or
// prunes around it. Every non-test caller of Create goes through here (checked by a source scan test).
func CreateVerified(opts CreateOptions) (*CreateResult, error) {
	res, err := Create(opts)
	if err != nil {
		return nil, err
	}
	if err := verifyCreated(res, opts.Passphrase); err != nil {
		return nil, err
	}
	return res, nil
}

// pruneVictims returns the archive names beyond keepCount (names sorted newest first) except
// protect. warn is set when protect itself would have been pruned, which happens when older
// archives carry later names, for example after the clock moved backward.
func pruneVictims(names []string, keepCount int, protect string) (victims []string, warn string) {
	if len(names) <= keepCount {
		return nil, ""
	}
	names = append([]string(nil), names...)
	sort.Sort(sort.Reverse(sort.StringSlice(names)))
	for _, name := range names[keepCount:] {
		if !ArchiveNamePattern.MatchString(name) {
			continue
		}
		if name == protect {
			warn = fmt.Sprintf("the new backup %s sorts after %d existing archives (system clock behind?) and was kept; retention left extra archives", name, keepCount)
			continue
		}
		victims = append(victims, name)
	}
	return victims, warn
}

func appendWarning(warnings []string, w string) []string {
	if w == "" {
		return warnings
	}
	return append(warnings, w)
}
