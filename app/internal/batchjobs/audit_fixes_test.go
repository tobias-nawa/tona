// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package batchjobs

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestOpenSpecialCharsInPathPreservesPragmas(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), specialDirName("batch"), "batch-jobs.db")
	st, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open(%q): %v", dbPath, err)
	}
	defer st.Close()
	var mode string
	if err := st.db.QueryRow(`PRAGMA journal_mode`).Scan(&mode); err != nil || strings.ToLower(mode) != "wal" {
		t.Fatalf("journal_mode = %q err=%v; want wal", mode, err)
	}
	var busy int
	if err := st.db.QueryRow(`PRAGMA busy_timeout`).Scan(&busy); err != nil || busy != 5000 {
		t.Fatalf("busy_timeout = %d err=%v; want 5000", busy, err)
	}
	var fk int
	if err := st.db.QueryRow(`PRAGMA foreign_keys`).Scan(&fk); err != nil || fk != 1 {
		t.Fatalf("foreign_keys = %d err=%v; want 1", fk, err)
	}
}

func TestScanFolderPreviewSkipsSHA256(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"a.txt", "b.txt", "c.txt", "d.txt"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("Invoice Total: 42.00 EUR"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	_, files, err := ScanFolderPreview(dir, TaskExtractInvoices)
	if err != nil {
		t.Fatalf("ScanFolderPreview: %v", err)
	}
	if len(files) != 4 {
		t.Fatalf("len(files) = %d; want 4", len(files))
	}
	for _, f := range files {
		if f.SHA256 != "" {
			t.Fatalf("Preview scan must not hash files, got SHA256=%q for %s", f.SHA256, f.RelPath)
		}
	}
	proc := &Processor{}
	res, err := proc.Preview(context.Background(), PreviewRequest{Folder: dir, Task: TaskExtractInvoices})
	if err != nil {
		t.Fatalf("Preview: %v", err)
	}
	if res.TotalMatched != 4 || res.SampledCount != 3 {
		t.Fatalf("Preview = %+v; want TotalMatched=4 SampledCount=3", res)
	}
}

func TestRecountJobZeroItemsSucceeds(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "inv.txt"), []byte("Invoice Total: 10.00 EUR"), 0o600); err != nil {
		t.Fatal(err)
	}
	st, err := Open(filepath.Join(t.TempDir(), "batch-jobs.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	job, err := st.CreateJob(CreateRequest{Folder: dir, Task: TaskExtractInvoices})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.db.Exec(`DELETE FROM batch_job_items WHERE job_id = ?`, job.ID); err != nil {
		t.Fatal(err)
	}

	if err := st.recountJob(job.ID); err != nil {
		t.Fatalf("recountJob on zero items failed: %v", err)
	}
	got, err := st.GetJob(job.ID)
	if err != nil {
		t.Fatal(err)
	}
	if got.TotalFiles != 0 || got.DoneFiles != 0 || got.ReviewFiles != 0 || got.FailedFiles != 0 || got.SkippedFiles != 0 {
		t.Fatalf("expected all zero counts, got %+v", got)
	}

	if _, err := st.RetryFailed(job.ID); err != nil {
		t.Fatalf("RetryFailed on zero items failed: %v", err)
	}
	if _, err := st.Cancel(job.ID); err != nil {
		t.Fatalf("Cancel on zero items failed: %v", err)
	}
}

// specialDirName returns a folder name with the characters that matter to a SQLite URI: "#", "%" and, where the file
// system allows it, "?" (Windows does not allow "?" in a name).
func specialDirName(prefix string) string {
	if runtime.GOOS == "windows" {
		return prefix + "#1&q=a%20b"
	}
	return prefix + "#1?q=a%20b"
}
