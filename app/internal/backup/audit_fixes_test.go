// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestSFTPCancelAndIdleTimeoutOnStalledPeer(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	var conns []net.Conn
	var mu sync.Mutex
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			mu.Lock()
			conns = append(conns, c)
			mu.Unlock()
		}
	}()
	t.Cleanup(func() {
		mu.Lock()
		for _, c := range conns {
			_ = c.Close()
		}
		mu.Unlock()
	})
	host, portStr, _ := net.SplitHostPort(ln.Addr().String())
	port := 0
	for _, ch := range portStr {
		port = port*10 + int(ch-'0')
	}

	target, err := NewSFTPTarget(SFTPConfig{
		Host:               host,
		Port:               port,
		Username:           "u",
		AuthMode:           SFTPAuthPassword,
		HostKeyFingerprint: "SHA256:dummy",
	}, RemoteSecrets{SFTPPassword: "p"})
	if err != nil {
		t.Fatal(err)
	}

	// Context cancellation unblocks stalled handshake promptly.
	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	start := time.Now()
	err = target.Test(ctx)
	if err == nil {
		t.Fatal("expected error on canceled stalled SFTP peer")
	}
	if time.Since(start) > 3*time.Second {
		t.Fatalf("SFTP cancel took too long: %v", time.Since(start))
	}

	// Rolling idle deadline unblocks stalled peer even with background context.
	target.idleTimeout = 150 * time.Millisecond
	start = time.Now()
	if err := target.Test(context.Background()); err == nil {
		t.Fatal("expected idle timeout error on stalled SFTP peer")
	}
	if time.Since(start) > 3*time.Second {
		t.Fatalf("SFTP idle timeout took too long: %v", time.Since(start))
	}
}

func TestRestorePreservesMachineLocalFilesAndRollback(t *testing.T) {
	parent := t.TempDir()
	dataDir := filepath.Join(parent, "data")
	outDir := filepath.Join(parent, "backups")
	if err := os.MkdirAll(dataDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dataDir, "note.txt"), []byte("v1"), 0o600); err != nil {
		t.Fatal(err)
	}
	res, err := Create(CreateOptions{DataDir: dataDir, OutPath: outDir, Passphrase: "secret-passphrase"})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}

	// Write machine-local files and mutate workspace.
	if err := os.WriteFile(filepath.Join(dataDir, "note.txt"), []byte("v2"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dataDir, "devices.db"), []byte("devdb-bytes"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dataDir, PassphraseFilename), []byte("saved-pass"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dataDir, RemoteSecretsFilename), []byte(`{"s3_secret_key":"k"}`), 0o600); err != nil {
		t.Fatal(err)
	}

	restored, err := Restore(res.Path, dataDir, "secret-passphrase")
	if err != nil {
		t.Fatalf("Restore: %v", err)
	}
	gotNote, _ := os.ReadFile(filepath.Join(dataDir, "note.txt"))
	if string(gotNote) != "v1" {
		t.Fatalf("note = %q; want v1", string(gotNote))
	}
	for name, want := range map[string]string{
		"devices.db":          "devdb-bytes",
		PassphraseFilename:    "saved-pass",
		RemoteSecretsFilename: `{"s3_secret_key":"k"}`,
	} {
		got, err := os.ReadFile(filepath.Join(dataDir, name))
		if err != nil || string(got) != want {
			t.Fatalf("preserved %s = %q (err=%v); want %q", name, string(got), err, want)
		}
	}

	// RollbackRestore moves safety backup back to dataDir.
	if err := RollbackRestore(dataDir, restored.SafetyBackup); err != nil {
		t.Fatalf("RollbackRestore: %v", err)
	}
	gotNote, _ = os.ReadFile(filepath.Join(dataDir, "note.txt"))
	if string(gotNote) != "v2" {
		t.Fatalf("rolled back note = %q; want v2", string(gotNote))
	}
}

func TestS3UnknownSizeMultipartAndAbortOnCanceledContext(t *testing.T) {
	var initCalled, partCalled, completeCalled, abortCalled atomic.Int32
	failPart := atomic.Bool{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		switch {
		case r.Method == http.MethodPost && q.Has("uploads"):
			initCalled.Add(1)
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, `<InitiateMultipartUploadResult><UploadId>u-123</UploadId></InitiateMultipartUploadResult>`)
		case r.Method == http.MethodPut && q.Has("partNumber"):
			partCalled.Add(1)
			_, _ = io.Copy(io.Discard, r.Body)
			if failPart.Load() {
				w.WriteHeader(http.StatusInternalServerError)
				return
			}
			w.Header().Set("ETag", `"etag-1"`)
			w.WriteHeader(http.StatusOK)
		case r.Method == http.MethodPost && q.Has("uploadId"):
			completeCalled.Add(1)
			w.Header().Set("Content-Type", "application/xml")
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, `<CompleteMultipartUploadResult><ETag>"etag-final"</ETag></CompleteMultipartUploadResult>`)
		case r.Method == http.MethodDelete && q.Has("uploadId"):
			abortCalled.Add(1)
			w.WriteHeader(http.StatusNoContent)
		default:
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	defer srv.Close()

	target, err := NewS3Target(S3Config{
		Endpoint:          srv.URL,
		Bucket:            "bkt",
		Region:            "us-east-1",
		AccessKey:         "ak",
		PathStyle:         true,
		AllowInsecureHTTP: true,
	}, "sk")
	if err != nil {
		t.Fatal(err)
	}
	if target.client.Timeout != 0 {
		t.Fatalf("expected streaming S3 client Timeout == 0, got %v", target.client.Timeout)
	}
	payload := append([]byte(EnvelopeMagic), bytes.Repeat([]byte("a"), 128)...)
	if err := target.Upload(context.Background(), "tona-backup-2026-12-10-000000.tona-backup", bytes.NewReader(payload), -1); err != nil {
		t.Fatalf("Upload size=-1: %v", err)
	}
	if initCalled.Load() != 1 || partCalled.Load() != 1 || completeCalled.Load() != 1 {
		t.Fatalf("expected multipart for size=-1, got init=%d part=%d complete=%d", initCalled.Load(), partCalled.Load(), completeCalled.Load())
	}

	// Verify abortMultipart still succeeds even when caller ctx is already canceled.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	target.abortMultipart(ctx, "k", "u-123")
	if abortCalled.Load() != 1 {
		t.Fatalf("expected abortMultipart to succeed on canceled ctx, abortCalled=%d", abortCalled.Load())
	}
}

func TestWebDAVAtomicUploadAndTempCleanupOnMoveFailure(t *testing.T) {
	var sawPutTmp, sawMove, sawDeleteTmp atomic.Bool
	var failMove atomic.Bool
	var mu sync.Mutex
	files := map[string][]byte{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p := r.URL.Path
		switch r.Method {
		case http.MethodPut:
			if strings.Contains(p, ".tmp-") {
				sawPutTmp.Store(true)
			}
			b, _ := io.ReadAll(r.Body)
			mu.Lock()
			files[p] = b
			mu.Unlock()
			w.WriteHeader(http.StatusCreated)
		case "MOVE":
			sawMove.Store(true)
			if r.Header.Get("Overwrite") != "T" {
				t.Errorf("expected Overwrite: T header, got %q", r.Header.Get("Overwrite"))
			}
			if failMove.Load() {
				w.WriteHeader(http.StatusInternalServerError)
				return
			}
			dst := r.Header.Get("Destination")
			dstPath := dst[strings.Index(dst[8:], "/")+8:]
			mu.Lock()
			files[dstPath] = files[p]
			delete(files, p)
			mu.Unlock()
			w.WriteHeader(http.StatusCreated)
		case http.MethodDelete:
			if strings.Contains(p, ".tmp-") {
				sawDeleteTmp.Store(true)
			}
			mu.Lock()
			delete(files, p)
			mu.Unlock()
			w.WriteHeader(http.StatusNoContent)
		default:
			w.WriteHeader(http.StatusMethodNotAllowed)
		}
	}))
	defer srv.Close()

	target, err := NewWebDAVTarget(WebDAVConfig{
		URL:               srv.URL,
		Username:          "u",
		AllowInsecureHTTP: true,
	}, "p")
	if err != nil {
		t.Fatal(err)
	}
	if target.client.Timeout != 0 {
		t.Fatalf("expected streaming WebDAV client Timeout == 0, got %v", target.client.Timeout)
	}
	payload := append([]byte(EnvelopeMagic), []byte("ciphertext")...)
	name := "tona-backup-2026-12-10-010203.tona-backup"
	if err := target.Upload(context.Background(), name, bytes.NewReader(payload), int64(len(payload))); err != nil {
		t.Fatalf("WebDAV Upload: %v", err)
	}
	if !sawPutTmp.Load() || !sawMove.Load() {
		t.Fatalf("expected temp PUT + MOVE, got putTmp=%v move=%v", sawPutTmp.Load(), sawMove.Load())
	}

	failMove.Store(true)
	if err := target.Upload(context.Background(), name, bytes.NewReader(payload), int64(len(payload))); err == nil {
		t.Fatal("expected error when WebDAV MOVE fails")
	}
	if !sawDeleteTmp.Load() {
		t.Fatal("expected temp file DELETE cleanup when WebDAV MOVE fails")
	}
}

func TestDownloadRemoteToDirStagesInTargetParent(t *testing.T) {
	parent := t.TempDir()
	fake := &memRemoteTarget{data: map[string][]byte{"tona-backup-2026-12-10-000000.tona-backup": append([]byte(EnvelopeMagic), []byte("abc")...)}}
	dlPath, cleanup, err := DownloadRemoteToDir(context.Background(), fake, "tona-backup-2026-12-10-000000.tona-backup", parent)
	if err != nil {
		t.Fatalf("DownloadRemoteToDir: %v", err)
	}
	if !strings.HasPrefix(dlPath, parent) {
		t.Fatalf("download path %q not under persistent parent %q", dlPath, parent)
	}
	cleanup()
	if _, err := os.Stat(filepath.Dir(dlPath)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("staging dir not cleaned up: %v", err)
	}
}

type memRemoteTarget struct {
	data map[string][]byte
}

func (m *memRemoteTarget) Test(context.Context) error                             { return nil }
func (m *memRemoteTarget) Upload(context.Context, string, io.Reader, int64) error { return nil }
func (m *memRemoteTarget) List(context.Context) ([]ArchiveInfo, error)            { return nil, nil }
func (m *memRemoteTarget) Delete(context.Context, string) error                   { return nil }
func (m *memRemoteTarget) Download(_ context.Context, name string, w io.Writer, maxBytes int64) (int64, error) {
	return copyBounded(w, bytes.NewReader(m.data[name]), maxBytes)
}
