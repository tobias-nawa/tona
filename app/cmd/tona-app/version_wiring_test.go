// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package main

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
	"testing/fstest"

	"github.com/tobias-nawa/tona/app/internal/backup"
)

func TestVersionWiringServerAndBackup(t *testing.T) {
	origVer := version
	t.Cleanup(func() { version = origVer })
	version = "2.4.6"

	dataDir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dataDir, "notes"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dataDir, "notes", "hello.md"), []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}

	cfg := baseServerConfig(options{port: "8667", dataDir: dataDir}, "tok", fstest.MapFS{})
	if cfg.Version != "2.4.6" {
		t.Fatalf("baseServerConfig Version = %q, want 2.4.6", cfg.Version)
	}

	sched, stop := openBackupScheduler(dataDir, nil)
	defer stop()
	if sched.AppVersion() != "2.4.6" {
		t.Fatalf("openBackupScheduler AppVersion = %q, want 2.4.6", sched.AppVersion())
	}

	archivePath := filepath.Join(t.TempDir(), "ver.zip")
	var out bytes.Buffer
	if err := runBackupCLI([]string{"create", "--data-dir", dataDir, "--out", archivePath}, &out); err != nil {
		t.Fatalf("runBackupCLI create: %v", err)
	}
	verified, err := backup.Verify(archivePath, "")
	if err != nil {
		t.Fatalf("backup.Verify: %v", err)
	}
	if verified.AppVersion != "2.4.6" {
		t.Fatalf("CLI backup manifest AppVersion = %q, want 2.4.6", verified.AppVersion)
	}
}
