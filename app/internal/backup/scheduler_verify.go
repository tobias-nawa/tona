// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"fmt"
	"os"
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
