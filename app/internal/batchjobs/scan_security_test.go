// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package batchjobs

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

func TestScanAndOpenRejectSymlinkFileAndDir(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	if err := os.WriteFile(filepath.Join(outside, "secret.txt"), []byte("secret"), 0o600); err != nil {
		t.Fatal(err)
	}
	sub := filepath.Join(root, "real")
	if err := os.Mkdir(sub, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sub, "ok.txt"), []byte("Total: 12.00 EUR"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(sub, "ok.txt"), filepath.Join(root, "internal_link.txt")); err != nil {
		t.Skipf("symlink unsupported: %v", err)
	}
	if err := os.Symlink(outside, filepath.Join(root, "outside_dir")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(sub, filepath.Join(root, "internal_dir")); err != nil {
		t.Fatal(err)
	}

	realRoot, files, err := ScanFolder(root, TaskExtractInvoices)
	if err != nil {
		t.Fatalf("ScanFolder: %v", err)
	}
	if len(files) != 1 || files[0].RelPath != "real/ok.txt" {
		t.Fatalf("expected only real/ok.txt, got %+v", files)
	}
	for _, bad := range []string{"internal_link.txt", "outside_dir/secret.txt", "internal_dir/ok.txt"} {
		if f, _, err := OpenFileSafe(realRoot, bad); err == nil {
			_ = f.Close()
			t.Fatalf("expected OpenFileSafe to reject symlink path %q", bad)
		}
	}
}

func TestScanFolderHaltsAtMaxFilesPerJob(t *testing.T) {
	root := t.TempDir()
	total := MaxFilesPerJob + 25
	for i := range total {
		name := fmt.Sprintf("f%05d.txt", i)
		if err := os.WriteFile(filepath.Join(root, name), []byte("a"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	_, files, err := ScanFolder(root, TaskExtractInvoices)
	if err != nil {
		t.Fatalf("ScanFolder: %v", err)
	}
	if len(files) != MaxFilesPerJob {
		t.Fatalf("want %d files, got %d", MaxFilesPerJob, len(files))
	}
	// Verify lexical early stop via fs.SkipAll before later subdirectories.
	sub := filepath.Join(root, "z_tail")
	if err := os.Mkdir(sub, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sub, "late.txt"), []byte("a"), 0o600); err != nil {
		t.Fatal(err)
	}
	_, limited, err := scanFolderLimit(root, TaskExtractInvoices, 3, true)
	if err != nil {
		t.Fatalf("scanFolderLimit: %v", err)
	}
	if len(limited) != 3 {
		t.Fatalf("want 3 files, got %d", len(limited))
	}
	for _, f := range limited {
		if strings.HasPrefix(f.RelPath, "z_tail/") {
			t.Fatalf("walk did not halt early at limit: %+v", limited)
		}
	}
}

func TestRunTranscribeAudioEnforcesSizeLimit(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		_, _ = io.Copy(io.Discard, r.Body)
		_ = json.NewEncoder(w).Encode(map[string]any{"text": "ok"})
	}))
	defer srv.Close()
	eng, err := engine.New(srv.URL, "test-model")
	if err != nil {
		t.Fatal(err)
	}

	dir := t.TempDir()
	bigPath := filepath.Join(dir, "huge.wav")
	f, err := os.Create(bigPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(MaxAudioFileBytes + 1); err != nil {
		_ = f.Close()
		t.Fatal(err)
	}
	_ = f.Close()

	proc := &Processor{Engine: eng}
	oc := proc.ProcessFile(context.Background(), dir, "huge.wav", TaskTranscribeAudio, "")
	if oc.Status != ItemFailed || oc.UncertaintyReason != "read_error" {
		t.Fatalf("expected oversized audio failure, got %+v", oc)
	}
	if hits.Load() != 0 {
		t.Fatalf("oversized audio should be rejected before upload, got %d requests", hits.Load())
	}

	// Verify boundedReader rejects streams exceeding the cap during Read.
	br := newBoundedReader(bytes.NewReader(make([]byte, 17)), 16)
	if _, err := io.ReadAll(br); err == nil || !br.exceeded {
		t.Fatalf("expected boundedReader error and exceeded=true, err=%v exceeded=%v", err, br.exceeded)
	}
}

func TestStoreOpenEnforcesOwnerOnlyPerms(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX permission bits not enforced on Windows")
	}
	dir := filepath.Join(t.TempDir(), "data")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.Chmod(dir, 0o755)
	dbPath := filepath.Join(dir, "batch-jobs.db")
	if err := os.WriteFile(dbPath, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	_ = os.Chmod(dbPath, 0o644)

	st, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer st.Close()

	dirInfo, err := os.Stat(dir)
	if err != nil || dirInfo.Mode().Perm() != 0o700 {
		t.Fatalf("dir perm want 0700, got %v err=%v", dirInfo, err)
	}
	dbInfo, err := os.Stat(dbPath)
	if err != nil || dbInfo.Mode().Perm() != 0o600 {
		t.Fatalf("db perm want 0600, got %v err=%v", dbInfo, err)
	}
}
