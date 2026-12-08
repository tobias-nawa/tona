// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build unix

package batchjobs

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"syscall"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

func TestScanAndOpenRejectFIFO(t *testing.T) {
	root := t.TempDir()
	fifoDoc := filepath.Join(root, "trap.txt")
	if err := syscall.Mkfifo(fifoDoc, 0o600); err != nil {
		t.Skipf("mkfifo unsupported: %v", err)
	}
	fifoAudio := filepath.Join(root, "trap.wav")
	if err := syscall.Mkfifo(fifoAudio, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "real.txt"), []byte("Total: 15.00 EUR"), 0o600); err != nil {
		t.Fatal(err)
	}

	realRoot, files, err := ScanFolder(root, TaskExtractInvoices)
	if err != nil {
		t.Fatalf("ScanFolder: %v", err)
	}
	if len(files) != 1 || files[0].RelPath != "real.txt" {
		t.Fatalf("expected FIFO skipped and only real.txt returned, got %+v", files)
	}
	if f, _, err := OpenFileSafe(realRoot, "trap.txt"); err == nil {
		_ = f.Close()
		t.Fatal("expected OpenFileSafe to reject FIFO")
	}
	if _, err := ReadFileSafe(realRoot, "trap.txt", MaxDocFileBytes); err == nil {
		t.Fatal("expected ReadFileSafe to reject FIFO")
	}

	srv := httptest.NewServer(http.NotFoundHandler())
	defer srv.Close()
	eng, err := engine.New(srv.URL, "test-model")
	if err != nil {
		t.Fatal(err)
	}
	proc := &Processor{Engine: eng}
	oc := proc.ProcessFile(context.Background(), realRoot, "trap.wav", TaskTranscribeAudio, "")
	if oc.Status != ItemFailed || oc.UncertaintyReason != "read_error" {
		t.Fatalf("expected runTranscribeAudio to reject FIFO, got %+v", oc)
	}
}
