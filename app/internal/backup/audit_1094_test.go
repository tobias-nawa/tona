// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"archive/zip"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestForbiddenArchiveEntryRejectsDirectoryPrefixBypass(t *testing.T) {
	forbidden := []string{
		"devices.db/x",
		"devices.db-wal/x",
		"backup-passphrase/x",
		"backup-remote-secrets.json/x",
		"backup-config.json/x",
		"sync.db/x",
		"todos.db/x",
		"nested/sync.db/x",
		"nested/devices.db/a/b",
		"Backup-Passphrase/x",
		"DEVICES.DB/x",
		"notes/foo.db-wal/x",
		"notes/foo.db-shm/x",
		"notes/foo.db-journal/x",
		"devices.db/",
		"sync.db/",
	}
	for _, entry := range forbidden {
		if !isForbiddenArchiveEntry(entry) {
			t.Errorf("isForbiddenArchiveEntry(%q) = false; want true", entry)
		}
	}

	allowed := []string{
		"sync.db",
		"todos.db",
		"notes/journal.md",
		"settings.json",
		"docs/report.pdf",
	}
	for _, entry := range allowed {
		if isForbiddenArchiveEntry(entry) {
			t.Errorf("isForbiddenArchiveEntry(%q) = true; want false", entry)
		}
	}
}

func TestVerifyAndRestoreRejectDirectoryPrefixBypass(t *testing.T) {
	cases := []struct {
		name  string
		entry string
	}{
		{"devices_db_dir", "devices.db/x"},
		{"passphrase_dir", PassphraseFilename + "/x"},
		{"remote_secrets_dir", RemoteSecretsFilename + "/x"},
		{"config_dir", ConfigFilename + "/x"},
		{"sync_db_dir", "sync.db/x"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			parent := t.TempDir()
			zp := filepath.Join(parent, tc.name+".zip")
			writeCustomZip(t, zp, map[string][]byte{tc.entry: []byte("payload")}, true)

			if _, err := Verify(zp, ""); !errors.Is(err, ErrCorruptArchive) {
				t.Fatalf("Verify(%q) = %v; want ErrCorruptArchive", tc.entry, err)
			}

			dataDir := filepath.Join(parent, "data")
			if err := os.MkdirAll(dataDir, 0o700); err != nil {
				t.Fatal(err)
			}
			if _, err := Restore(zp, dataDir, ""); !errors.Is(err, ErrCorruptArchive) {
				t.Fatalf("Restore(%q) = %v; want ErrCorruptArchive", tc.entry, err)
			}
		})
	}
}

func TestVerifyRejectsBareForbiddenDirectoryEntries(t *testing.T) {
	for _, dirEntry := range []string{"devices.db/", "sync.db/", PassphraseFilename + "/"} {
		t.Run(dirEntry, func(t *testing.T) {
			zp := filepath.Join(t.TempDir(), "bare-dir.zip")
			f, err := os.Create(zp)
			if err != nil {
				t.Fatal(err)
			}
			zw := zip.NewWriter(f)
			if _, err := zw.Create(dirEntry); err != nil {
				t.Fatal(err)
			}
			m := Manifest{Version: FormatVersion, CreatedAt: time.Now().UTC().Format(time.RFC3339)}
			raw, _ := json.Marshal(m)
			mw, err := zw.Create(ManifestName)
			if err != nil {
				t.Fatal(err)
			}
			_, _ = mw.Write(raw)
			if err := zw.Close(); err != nil {
				t.Fatal(err)
			}
			_ = f.Close()

			if _, err := Verify(zp, ""); !errors.Is(err, ErrCorruptArchive) {
				t.Fatalf("Verify(%q) = %v; want ErrCorruptArchive", dirEntry, err)
			}
		})
	}
}

func TestPreserveMachineLocalFilesRemovesDirectoryAtLocalPath(t *testing.T) {
	parent := t.TempDir()
	liveDir := filepath.Join(parent, "live")
	extractDir := filepath.Join(parent, "extract")
	if err := os.MkdirAll(liveDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(extractDir, "devices.db"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(extractDir, "devices.db", "x"), []byte("bad"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(extractDir, PassphraseFilename), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(extractDir, PassphraseFilename, "x"), []byte("bad"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(liveDir, PassphraseFilename), []byte("real-pass"), 0o600); err != nil {
		t.Fatal(err)
	}

	if err := preserveMachineLocalFiles(liveDir, extractDir); err != nil {
		t.Fatalf("preserveMachineLocalFiles: %v", err)
	}
	if _, err := os.Stat(filepath.Join(extractDir, "devices.db")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected devices.db directory to be removed, got err=%v", err)
	}
	got, err := os.ReadFile(filepath.Join(extractDir, PassphraseFilename))
	if err != nil || string(got) != "real-pass" {
		t.Fatalf("preserved %s = %q (err=%v); want real-pass", PassphraseFilename, string(got), err)
	}
}

func TestRotateWorkspaceEpochRejectsDirectoryAtDBPath(t *testing.T) {
	dir := t.TempDir()
	dbDir := filepath.Join(dir, "sync.db")
	if err := os.MkdirAll(dbDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dbDir, "x"), []byte("nested"), 0o600); err != nil {
		t.Fatal(err)
	}
	err := rotateWorkspaceEpochIfPresent(dbDir)
	if !errors.Is(err, ErrCorruptArchive) {
		t.Fatalf("rotateWorkspaceEpochIfPresent(dir) = %v; want ErrCorruptArchive", err)
	}
}
