// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

// User files are stored as raw bytes even when they carry a SQLite header or are damaged copies of one.
func TestRoundTripKeepsUserFilesWithSQLiteMagicByteIdentical(t *testing.T) {
	dataDir := t.TempDir()
	valid := append([]byte("SQLite format 3\x00"), bytes.Repeat([]byte{0x41}, 4096)...)
	damaged := append([]byte("SQLite format 3\x00"), bytes.Repeat([]byte{0xFF}, 100)...)
	files := map[string][]byte{
		"documents/Inbox/export.db":     damaged,
		"documents/Inbox/valid.db":      valid,
		"documents/Inbox/other.sqlite3": valid,
	}
	for rel, body := range files {
		p := filepath.Join(dataDir, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, body, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	res, err := CreateVerified(CreateOptions{DataDir: dataDir, OutPath: t.TempDir(), Passphrase: "pw"})
	if err != nil {
		t.Fatalf("CreateVerified: %v", err)
	}
	if _, err := Restore(res.Path, dataDir, "pw"); err != nil {
		t.Fatalf("Restore: %v", err)
	}
	for rel, want := range files {
		got, err := os.ReadFile(filepath.Join(dataDir, filepath.FromSlash(rel)))
		if err != nil || !bytes.Equal(got, want) {
			t.Errorf("%s changed by the round trip: err=%v len=%d want %d", rel, err, len(got), len(want))
		}
	}
}

func TestIsSQLiteFileOnlyForOwnedStores(t *testing.T) {
	dir := t.TempDir()
	magic := append([]byte("SQLite format 3\x00"), make([]byte, 100)...)
	for name, want := range map[string]bool{"todos.db": true, "export.db": false, "Todos.db": false, "x.db-wal": false} {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, magic, 0o600); err != nil {
			t.Fatal(err)
		}
		if got := isSQLiteFile(p); got != want {
			t.Errorf("isSQLiteFile(%s) = %v, want %v", name, got, want)
		}
	}
}

func TestShouldSkipDirNearMisses(t *testing.T) {
	cases := []struct {
		rel  string
		skip bool
	}{
		{".tona/thumbs", true},
		{"documents/.tona/thumbs", true},
		{"notes/Trip.tona/thumbs", false},
		{"notes/x.tona/thumbs", false},
		{"notes/Trip-journal", false},
		{"thumbs", false},
		{"notes/thumbs", false},
		{".tona-tmp-convert", true},
		{"notes/.tona-tmp-x", true},
		{"models", true},
		{"models/a", true},
		{"modelsx", false},
	}
	for _, c := range cases {
		name := filepath.Base(c.rel)
		if got := shouldSkipDir(c.rel, name); got != c.skip {
			t.Errorf("shouldSkipDir(%q) = %v, want %v", c.rel, got, c.skip)
		}
	}
}

func TestShouldSkipFileNearMisses(t *testing.T) {
	for _, rel := range []string{"notes/Trip-journal.md", "notes/x.db-backup", "notes/index.dbx"} {
		if shouldSkipFile(rel, filepath.Base(rel)) {
			t.Errorf("shouldSkipFile(%q) = true, want false", rel)
		}
	}
}
