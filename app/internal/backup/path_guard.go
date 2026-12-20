// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"fmt"
	"strings"
)

// ownedDatabases lists the SQLite files Tona's stores open inside the data directory (matched by
// base name at any depth, because .tona/ and documents/.tona/ hold some; app-sessions.db lives next to the app token,
// and listing it keeps a backup archive from carrying sign-ins in or out). A test scans the Go
// sources so a new store cannot appear without being listed here.
var ownedDatabases = []string{
	"app-sessions.db", "batch-jobs.db", "devices.db", "documents.db", "index.db",
	"knowledge.db", "scheduled.db", "sync.db", "todos.db",
}

var sqliteSidecarSuffixes = []string{"-wal", "-shm", "-journal"}

func isOwnedDatabase(seg string) bool {
	for _, db := range ownedDatabases {
		if seg == db {
			return true
		}
	}
	return false
}

// isSQLiteSidecar reports whether seg is "<name>.db-wal", "-shm", or "-journal". Plain names such
// as "Trip-journal" or "a-wal" are user content and stay restorable.
func isSQLiteSidecar(seg string) bool {
	for _, suffix := range sqliteSidecarSuffixes {
		if strings.HasSuffix(seg, ".db"+suffix) && len(seg) > len(".db"+suffix) {
			return true
		}
	}
	return false
}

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
		// A directory at a database path would block the store from creating the file, so
		// reject directories named like an owned database (not every "*.db" folder).
		if i < len(segs)-1 && isOwnedDatabase(seg) {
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
	// Only "<name>.db-wal|-shm|-journal" counts, so a folder called "Trip-journal" keeps its children;
	// a directory with a real sidecar name is still refused because it would block the live sidecar.
	return isSQLiteSidecar(seg)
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
