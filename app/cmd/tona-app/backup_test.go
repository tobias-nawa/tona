// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBackupCLICreateVerifyRestore(t *testing.T) {
	parent := t.TempDir()
	dataDir := filepath.Join(parent, "data")
	outDir := filepath.Join(parent, "backups")
	if err := os.MkdirAll(filepath.Join(dataDir, "notes"), 0o700); err != nil {
		t.Fatalf("mkdir notes: %v", err)
	}
	if err := os.MkdirAll(outDir, 0o700); err != nil {
		t.Fatalf("mkdir out: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dataDir, "notes", "cli.md"), []byte("cli backup content"), 0o600); err != nil {
		t.Fatalf("write note: %v", err)
	}
	passFile := filepath.Join(parent, "pass.txt")
	if err := os.WriteFile(passFile, []byte("cli-passphrase\n"), 0o600); err != nil {
		t.Fatalf("write passfile: %v", err)
	}

	archivePath := filepath.Join(outDir, "manual.tona-backup")
	var buf bytes.Buffer
	if err := runBackupCLI([]string{"create", "--data-dir", dataDir, "--out", archivePath, "--passphrase-file", passFile}, &buf); err != nil {
		t.Fatalf("backup create CLI: %v", err)
	}
	if !strings.Contains(buf.String(), "encrypted") {
		t.Fatalf("expected encrypted output summary, got %q", buf.String())
	}

	buf.Reset()
	if err := runBackupCLI([]string{"verify", archivePath, "--passphrase-file", passFile}, &buf); err != nil {
		t.Fatalf("backup verify CLI: %v", err)
	}
	if !strings.Contains(buf.String(), "verified") {
		t.Fatalf("expected verified output, got %q", buf.String())
	}

	// Mutate workspace and restore via CLI.
	if err := os.WriteFile(filepath.Join(dataDir, "notes", "cli.md"), []byte("mutated"), 0o600); err != nil {
		t.Fatalf("mutate note: %v", err)
	}
	buf.Reset()
	if err := runBackupCLI([]string{"restore", archivePath, "--data-dir", dataDir, "--passphrase-file", passFile}, &buf); err != nil {
		t.Fatalf("backup restore CLI: %v", err)
	}
	if !strings.Contains(buf.String(), "safety copy:") {
		t.Fatalf("expected safety copy in restore output, got %q", buf.String())
	}
	got, err := os.ReadFile(filepath.Join(dataDir, "notes", "cli.md"))
	if err != nil || string(got) != "cli backup content" {
		t.Fatalf("restored file = %q, err=%v", string(got), err)
	}
}
