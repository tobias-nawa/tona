// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// These tests change package limits, so none of them may run in parallel.
func lowerLimit(t *testing.T, n int64) {
	t.Helper()
	old := MaxUncompressedBytes
	MaxUncompressedBytes = n
	t.Cleanup(func() { MaxUncompressedBytes = old })
}

func createAndVerify(t *testing.T, dataDir, pass string) (*CreateResult, error) {
	t.Helper()
	out := t.TempDir()
	res, err := Create(CreateOptions{DataDir: dataDir, OutPath: out, Passphrase: pass, AppVersion: "t"})
	if err != nil {
		return nil, err
	}
	if _, err := Verify(res.Path, pass); err != nil {
		t.Fatalf("archive written by Create does not verify: %v", err)
	}
	return res, nil
}

// Property: Create either fails or writes an archive that Verify accepts, around the size limit, both paths.
func TestCreateOutputAlwaysVerifiesAroundSizeLimit(t *testing.T) {
	lowerLimit(t, 4096)
	for _, pass := range []string{"", "pw-limit-test"} {
		for _, size := range []int{0, 1, 1000, 2048, 2049, 4095, 4096, 4097, 9000} {
			dir := t.TempDir()
			mustWrite(t, filepath.Join(dir, "notes", "a.md"), strings.Repeat("x", size))
			mustWrite(t, filepath.Join(dir, "notes", "b.md"), strings.Repeat("y", size/2))
			res, err := createAndVerify(t, dir, pass)
			total := size + size/2
			switch {
			case total > 4096 && err == nil:
				t.Fatalf("pass=%q size=%d: Create accepted %d bytes above the limit", pass, size, total)
			case total <= 4096 && err != nil && !errors.Is(err, ErrBackupTooLarge):
				t.Fatalf("pass=%q size=%d: unexpected error %v", pass, size, err)
			case total > 4096 && !errors.Is(err, ErrBackupTooLarge):
				t.Fatalf("pass=%q size=%d: err = %v; want ErrBackupTooLarge", pass, size, err)
			}
			if err == nil && res.FileCount != 2 {
				t.Fatalf("file count = %d", res.FileCount)
			}
		}
	}
}

func TestCreateTooLargeLeavesNoArchive(t *testing.T) {
	lowerLimit(t, 100)
	dir := t.TempDir()
	mustWrite(t, filepath.Join(dir, "big.txt"), strings.Repeat("z", 500))
	out := t.TempDir()
	if _, err := Create(CreateOptions{DataDir: dir, OutPath: out}); !errors.Is(err, ErrBackupTooLarge) {
		t.Fatalf("err = %v; want ErrBackupTooLarge", err)
	}
	if ents, _ := os.ReadDir(out); len(ents) != 0 {
		t.Fatalf("failed Create left %d files behind", len(ents))
	}
}

func TestSchedulerRunRecordsTooLargeAndKeepsOldArchives(t *testing.T) {
	dataDir := seedWorkspace(t)
	target := t.TempDir()
	sched := NewScheduler(dataDir, "t", nil)
	cfg := DefaultConfig()
	cfg.TargetDir = target
	cfg.KeepCount = 1
	if err := sched.Store().Save(cfg); err != nil {
		t.Fatal(err)
	}
	if _, err := sched.RunNow(context.Background(), ""); err != nil {
		t.Fatal(err)
	}
	before, _ := ListBackups(target)
	lowerLimit(t, 10)
	if _, err := sched.RunNow(context.Background(), ""); !errors.Is(err, ErrBackupTooLarge) {
		t.Fatalf("err = %v; want ErrBackupTooLarge", err)
	}
	after, _ := ListBackups(target)
	if len(after) != len(before) || len(before) != 1 {
		t.Fatalf("archives before=%d after=%d; old good archive must survive", len(before), len(after))
	}
	st, _ := sched.Store().Load()
	if st.LastStatus != "error" || !strings.Contains(st.LastError, "too large") {
		t.Fatalf("status = %q %q", st.LastStatus, st.LastError)
	}
}

func TestCreateSkipsUnrestorableNamesWithWarnings(t *testing.T) {
	dir := t.TempDir()
	mustWrite(t, filepath.Join(dir, "notes", "ok.md"), "ok")
	names := []string{"notes/trailing.", "notes/ctl\x01.md", "notes/con.txt", "notes/bad\xff.md", "docs.db/inner.md"}
	if runtime.GOOS != "windows" {
		names = append(names, "notes/a:b.md", "notes/Case.md", "notes/case.md")
	}
	for _, n := range names {
		_ = os.MkdirAll(filepath.Dir(filepath.Join(dir, n)), 0o700)
		_ = os.WriteFile(filepath.Join(dir, filepath.FromSlash(n)), []byte("x"), 0o600)
	}
	res, err := createAndVerify(t, dir, "")
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Warnings) == 0 {
		t.Fatal("expected warnings for skipped files")
	}
	for _, w := range res.Warnings {
		if !strings.HasPrefix(w, "skipped ") {
			t.Fatalf("warning = %q", w)
		}
	}
}

func TestRestorableItemsCapsWarnings(t *testing.T) {
	var items []sourceItem
	for i := 0; i < 50; i++ {
		items = append(items, sourceItem{relPosix: fmt.Sprintf("n/bad%d.", i)})
	}
	kept, warns := restorableItems(items)
	if len(kept) != 0 || len(warns) != maxReportedWarnings+1 || !strings.Contains(warns[len(warns)-1], "30 more") {
		t.Fatalf("kept=%d warns=%d last=%q", len(kept), len(warns), warns[len(warns)-1])
	}
}

type memTarget struct{ data map[string][]byte }

func (m *memTarget) Test(context.Context) error                             { return nil }
func (m *memTarget) Upload(context.Context, string, io.Reader, int64) error { return nil }
func (m *memTarget) List(context.Context) ([]ArchiveInfo, error)            { return nil, nil }
func (m *memTarget) Delete(context.Context, string) error                   { return nil }
func (m *memTarget) Download(_ context.Context, name string, w io.Writer, _ int64) (int64, error) {
	n, err := w.Write(m.data[name])
	return int64(n), err
}

func plainZip(t *testing.T) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	_, _ = zw.Create("manifest.json")
	_ = zw.Close()
	return buf.Bytes()
}

func TestDownloadRemoteRequiresEncryptedEnvelope(t *testing.T) {
	enc, err := EncryptEnvelope(plainZip(t), "pw")
	if err != nil {
		t.Fatal(err)
	}
	m := &memTarget{data: map[string][]byte{
		"tona-backup-2026-12-10-020000.tona-backup": plainZip(t),
		"tona-backup-2026-12-11-020000.tona-backup": enc,
		"tona-backup-2026-12-12-020000.zip":         enc,
	}}
	ctx := context.Background()
	if _, _, err := DownloadRemoteToDir(ctx, m, "tona-backup-2026-12-10-020000.tona-backup", t.TempDir()); !errors.Is(err, ErrRemoteEncryptionRequired) {
		t.Fatalf("plaintext under encrypted name: err = %v", err)
	}
	if _, _, err := DownloadRemoteToDir(ctx, m, "tona-backup-2026-12-12-020000.zip", t.TempDir()); !errors.Is(err, ErrRemoteEncryptionRequired) {
		t.Fatalf(".zip name: err = %v", err)
	}
	p, cleanup, err := DownloadRemoteToDir(ctx, m, "tona-backup-2026-12-11-020000.tona-backup", t.TempDir())
	if err != nil {
		t.Fatalf("encrypted download: %v", err)
	}
	cleanup()
	_ = p
}

func TestDownloadRemoteRejectsPlaintextFromS3(t *testing.T) {
	srv, fs := newFakeS3Server(t, "ak", "sk", "eu-central-1", "b")
	target, err := NewS3Target(S3Config{Endpoint: srv.URL, Bucket: "b", Region: "eu-central-1", AccessKey: "ak", AllowInsecureHTTP: true}, "sk")
	if err != nil {
		t.Fatal(err)
	}
	const name = "tona-backup-2026-12-10-020000.tona-backup"
	fs.mu.Lock()
	fs.objects[name] = plainZip(t)
	fs.mu.Unlock()
	if _, _, err := DownloadRemoteToDir(context.Background(), target, name, t.TempDir()); !errors.Is(err, ErrRemoteEncryptionRequired) {
		t.Fatalf("err = %v; want ErrRemoteEncryptionRequired", err)
	}
}

func TestVerifyRefusesPlaintextArchiveWhenPassphraseGiven(t *testing.T) {
	dir := seedWorkspace(t)
	res, err := Create(CreateOptions{DataDir: dir, OutPath: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Verify(res.Path, ""); err != nil {
		t.Fatalf("plain verify: %v", err)
	}
	if _, err := Verify(res.Path, "pw"); !errors.Is(err, ErrPlaintextArchive) {
		t.Fatalf("err = %v; want ErrPlaintextArchive", err)
	}
}

func FuzzCreateThenVerify(f *testing.F) {
	for _, s := range []string{"a.md", "A.md", "a:b", "x.", "con", "CON.txt", "é.md", "é.md", "d.db", "q\x01", "sp ", "..", "-wal", "devices.db"} {
		f.Add(s, s+"2")
	}
	f.Fuzz(func(t *testing.T, a, b string) {
		dir := t.TempDir()
		for _, n := range []string{a, b, "dir/" + a, a + ".db/" + b} {
			if n == "" || strings.ContainsRune(n, 0) {
				continue
			}
			p := filepath.Join(dir, "ws", filepath.FromSlash(n))
			if !strings.HasPrefix(p, filepath.Join(dir, "ws")+string(filepath.Separator)) {
				continue
			}
			if os.MkdirAll(filepath.Dir(p), 0o700) != nil {
				continue
			}
			_ = os.WriteFile(p, []byte(n), 0o600)
		}
		_ = os.MkdirAll(filepath.Join(dir, "ws"), 0o700)
		out := t.TempDir()
		res, err := Create(CreateOptions{DataDir: filepath.Join(dir, "ws"), OutPath: out})
		if errors.Is(err, ErrEmptyArchive) {
			return // every file name was unrestorable; refusing is the contract
		}
		if err != nil {
			t.Fatalf("Create: %v", err)
		}
		if _, err := Verify(res.Path, ""); err != nil {
			t.Fatalf("Verify after Create (a=%q b=%q): %v", a, b, err)
		}
	})
}
