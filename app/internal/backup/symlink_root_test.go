// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package backup

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
	"unicode/utf8"
)

// linkedDataDir returns a symlink to a seeded workspace, or skips where the OS refuses symlinks.
func linkedDataDir(t *testing.T) (link, real string) {
	t.Helper()
	real = seedWorkspace(t)
	link = filepath.Join(t.TempDir(), "data-link")
	if err := os.Symlink(real, link); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	return link, real
}

func TestCreateThroughSymlinkedDataDirKeepsAllFiles(t *testing.T) {
	link, real := linkedDataDir(t)
	want, err := createAndVerify(t, real, "")
	if err != nil {
		t.Fatal(err)
	}
	got, err := createAndVerify(t, link, "")
	if err != nil {
		t.Fatalf("Create via symlink: %v", err)
	}
	if got.FileCount == 0 || got.FileCount != want.FileCount {
		t.Fatalf("file count via symlink = %d; real dir = %d", got.FileCount, want.FileCount)
	}
}

func TestRestoreIntoSymlinkedDataDirWritesThroughLink(t *testing.T) {
	link, real := linkedDataDir(t)
	res, err := Create(CreateOptions{DataDir: real, OutPath: t.TempDir(), AppVersion: "t"})
	if err != nil {
		t.Fatal(err)
	}
	mustWrite(t, filepath.Join(real, "notes", "later.md"), "added after the backup")
	if _, err := Restore(res.Path, link, ""); err != nil {
		t.Fatalf("Restore via symlink: %v", err)
	}
	st, err := os.Lstat(link)
	if err != nil || st.Mode()&os.ModeSymlink == 0 {
		t.Fatalf("data dir link was replaced: %v %v", st, err)
	}
	if _, err := os.Stat(filepath.Join(real, "notes", "welcome.md")); err != nil {
		t.Fatalf("restored file missing in real dir: %v", err)
	}
	if _, err := os.Stat(filepath.Join(real, "notes", "later.md")); !os.IsNotExist(err) {
		t.Fatalf("workspace was not replaced: %v", err)
	}
}

// Property: a workspace with user files never yields an empty archive, through the real dir or a link.
func TestNonEmptyWorkspaceNeverProducesEmptyArchive(t *testing.T) {
	link, real := linkedDataDir(t)
	for _, dir := range []string{real, link} {
		res, err := Create(CreateOptions{DataDir: dir, OutPath: t.TempDir(), AppVersion: "t"})
		if err != nil || res.FileCount == 0 {
			t.Fatalf("dir %s: files=%v err=%v", dir, res, err)
		}
	}
	// Only unrestorable names: the filtered archive would be empty, so Create must refuse.
	onlyBad := t.TempDir()
	writeInvalidUTF8Name(t, onlyBad)
	if _, err := Create(CreateOptions{DataDir: onlyBad, OutPath: t.TempDir(), AppVersion: "t"}); !errors.Is(err, ErrEmptyArchive) {
		t.Fatalf("err = %v; want ErrEmptyArchive", err)
	}
	// A genuinely empty workspace still backs up.
	if _, err := Create(CreateOptions{DataDir: t.TempDir(), OutPath: t.TempDir(), AppVersion: "t"}); err != nil {
		t.Fatalf("empty workspace: %v", err)
	}
}

func TestRunNowEmptyArchiveKeepsOlderLocalArchives(t *testing.T) {
	dataDir := t.TempDir()
	writeInvalidUTF8Name(t, dataDir)
	target := t.TempDir()
	old := []string{"2026-01-01-000000", "2026-01-02-000000", "2026-01-03-000000"}
	for _, n := range old {
		mustWrite(t, filepath.Join(target, "tona-backup-"+n+".zip"), "old")
	}
	sched := NewScheduler(dataDir, "1.0.0", nil)
	cfg := DefaultConfig()
	cfg.Enabled, cfg.Schedule, cfg.Hour, cfg.KeepCount, cfg.TargetDir = true, ScheduleDaily, 2, MinKeepCount, target
	if err := sched.Store().Save(cfg); err != nil {
		t.Fatal(err)
	}
	sched.SetNow(func() time.Time { return time.Date(2026, 12, 9, 2, 0, 0, 0, time.UTC) })
	if _, err := sched.RunNow(context.Background(), ""); !errors.Is(err, ErrEmptyArchive) {
		t.Fatalf("RunNow err = %v; want ErrEmptyArchive", err)
	}
	for _, n := range old {
		if _, err := os.Stat(filepath.Join(target, "tona-backup-"+n+".zip")); err != nil {
			t.Fatalf("older archive %s was pruned: %v", n, err)
		}
	}
	got, _ := sched.Store().Load()
	if got.LastStatus != "error" || got.LastError == "" {
		t.Fatalf("status = %q err = %q; want a visible error", got.LastStatus, got.LastError)
	}
}

func TestRunNowEmptyArchiveKeepsOlderRemoteArchives(t *testing.T) {
	srv, fs := newFakeS3Server(t, "test-access-key", "test-secret-key", "eu-central-1", "tona-bkp")
	names := []string{"2026-01-01-000000", "2026-01-02-000000", "2026-01-03-000000"}
	fs.mu.Lock()
	for _, n := range names {
		fs.objects["pre/tona-backup-"+n+".tona-backup"] = []byte("old")
	}
	fs.mu.Unlock()
	dataDir := t.TempDir()
	writeInvalidUTF8Name(t, dataDir)
	sched := NewScheduler(dataDir, "1.0.0", nil)
	if err := sched.Store().SetPassphrase("remote-s3-passphrase-2026"); err != nil {
		t.Fatal(err)
	}
	if err := sched.Store().SaveSecrets(RemoteSecrets{S3SecretKey: "test-secret-key"}); err != nil {
		t.Fatal(err)
	}
	cfg := Config{
		Enabled: true, Schedule: ScheduleDaily, Hour: 2, TargetType: TargetS3,
		S3: S3Config{
			Endpoint: srv.URL, Bucket: "tona-bkp", Region: "eu-central-1",
			Prefix: "pre", AccessKey: "test-access-key", AllowInsecureHTTP: true,
		},
		KeepCount: MinKeepCount, EncryptEnabled: true,
	}
	if err := sched.Store().Save(cfg); err != nil {
		t.Fatal(err)
	}
	sched.SetNow(func() time.Time { return time.Date(2026, 12, 9, 2, 0, 0, 0, time.UTC) })
	if _, err := sched.RunNow(context.Background(), ""); !errors.Is(err, ErrEmptyArchive) {
		t.Fatalf("RunNow err = %v; want ErrEmptyArchive", err)
	}
	fs.mu.Lock()
	defer fs.mu.Unlock()
	if len(fs.objects) != len(names) {
		t.Fatalf("remote objects = %d; want %d untouched", len(fs.objects), len(names))
	}
}

// writeInvalidUTF8Name creates a file whose name is not valid UTF-8 and skips the test where the file system cannot
// hold one: Windows stores names as UTF-16, so the byte 0xff turns into U+FFFD and the name is valid again.
func writeInvalidUTF8Name(t *testing.T, dir string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, "\xff.md"), []byte("x"), 0o600); err != nil {
		t.Skipf("invalid UTF-8 names unsupported: %v", err)
	}
	entries, err := os.ReadDir(dir)
	if err != nil || len(entries) != 1 || utf8.ValidString(entries[0].Name()) {
		t.Skip("the file system stores the name as valid UTF-8, so the test cannot build its case")
	}
}
