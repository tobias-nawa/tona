// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"fmt"
	"strings"
)

func isForbiddenArchiveEntry(name string) bool {
	lower := strings.ToLower(name)
	segs := strings.Split(lower, "/")
	for i, raw := range segs {
		seg := strings.TrimRight(raw, ". ")
		if seg == "" {
			continue
		}
		if isForbiddenSegment(seg) {
			return true
		}
		// Reject any directory segment ending in .db so an archive cannot pre-create
		// a directory at sync.db, todos.db, or any SQLite database path.
		if i < len(segs)-1 && strings.HasSuffix(seg, ".db") {
			return true
		}
	}
	return false
}

func isForbiddenSegment(seg string) bool {
	switch seg {
	case ConfigFilename, PassphraseFilename, RemoteSecretsFilename, "devices.db":
		return true
	}
	// Reject paired device token databases so an archive cannot inject or revive device credentials (#710).
	if strings.HasPrefix(seg, "devices.db-") {
		return true
	}
	for _, suffix := range []string{"-wal", "-shm", "-journal"} {
		if strings.HasSuffix(seg, suffix) {
			return true
		}
	}
	return false
}

func validateZipPath(name string) error {
	if name == "" || strings.HasPrefix(name, "/") || strings.Contains(name, "\\") {
		return fmt.Errorf("%w: %q", ErrZipSlip, name)
	}
	for i := 0; i < len(name); i++ {
		if name[i] < 0x20 || name[i] == 0x7f {
			return fmt.Errorf("%w: control character in %q", ErrZipSlip, name)
		}
	}
	for _, seg := range strings.Split(name, "/") {
		if err := validateZipSegment(name, seg); err != nil {
			return err
		}
	}
	return nil
}

func validateZipSegment(fullName, seg string) error {
	if seg == "" || seg == "." || seg == ".." {
		return fmt.Errorf("%w: %q", ErrZipSlip, fullName)
	}
	// Reject drive letters and Windows NTFS Alternate Data Streams (e.g. "notes/foo:bar.md").
	if strings.ContainsRune(seg, ':') {
		return fmt.Errorf("%w: colon not allowed in %q", ErrZipSlip, fullName)
	}
	// Reject trailing dots or spaces that Windows NTFS silently strips when resolving filenames.
	if strings.HasSuffix(seg, ".") || strings.HasSuffix(seg, " ") {
		return fmt.Errorf("%w: trailing dot or space in %q", ErrZipSlip, fullName)
	}
	if isWindowsReservedDeviceName(seg) {
		return fmt.Errorf("%w: reserved device name in %q", ErrZipSlip, fullName)
	}
	return nil
}

func isWindowsReservedDeviceName(seg string) bool {
	stem := seg
	if dot := strings.IndexByte(stem, '.'); dot >= 0 {
		stem = stem[:dot]
	}
	upper := strings.ToUpper(strings.TrimRight(stem, " ."))
	switch upper {
	case "CON", "PRN", "AUX", "NUL",
		"COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
		"LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9":
		return true
	default:
		return false
	}
}
