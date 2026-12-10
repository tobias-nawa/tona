// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/notify"
	_ "modernc.org/sqlite"
)

func seedWorkspace(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	mustWrite(t, filepath.Join(dir, "notes", "welcome.md"), "# Welcome\nLocal workspace note.\n")
	mustWrite(t, filepath.Join(dir, "notes", ".tona-history", "journal.json"), `{"entries":[]}`)
	mustWrite(t, filepath.Join(dir, "chats", "chat-1.json"), `{"id":"chat-1","title":"Hello"}`)
	mustWrite(t, filepath.Join(dir, "canvas", "sheet-1.json"), `{"widgets":[]}`)
	mustWrite(t, filepath.Join(dir, "sources", "src-1.txt"), "source body")
	mustWrite(t, filepath.Join(dir, "documents", "Inbox", "invoice.txt"), "Invoice #42")
	mustWrite(t, filepath.Join(dir, "notes-chat.json"), `{"turns":[]}`)
	// Rebuildable/excluded files that must NOT enter the archive.
	mustWrite(t, filepath.Join(dir, "documents", ".tona", "thumbs", "doc1_p1_600.png"), "cached-thumb")
	mustWrite(t, filepath.Join(dir, "temp.tmp"), "transient")
	mustWrite(t, filepath.Join(dir, "models", "demo.gguf"), "weights")
	mustWrite(t, filepath.Join(dir, PassphraseFilename), "do-not-archive-secret")

	createWALDB(t, filepath.Join(dir, "documents", ".tona", "documents.db"), "docs", 5)
	createWALDB(t, filepath.Join(dir, ".tona", "knowledge.db"), "entities", 4)
	createWALDB(t, filepath.Join(dir, "scheduled.db"), "jobs", 3)
	createWALDB(t, filepath.Join(dir, "todos.db"), "todos", 2)
	createWALDB(t, filepath.Join(dir, "index.db"), "fts", 2)
	return dir
}

func mustWrite(t *testing.T, p, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
		t.Fatalf("mkdir %s: %v", p, err)
	}
	if err := os.WriteFile(p, []byte(content), 0o600); err != nil {
		t.Fatalf("write %s: %v", p, err)
	}
}

func createWALDB(t *testing.T, dbPath, table string, rows int) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(dbPath), 0o700); err != nil {
		t.Fatalf("mkdir db dir: %v", err)
	}
	db, err := sql.Open("sqlite", buildSQLiteDSN(dbPath))
	if err != nil {
		t.Fatalf("open db: %v", err)
	}
	defer db.Close()
	if _, err := db.Exec(`PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS ` + table + ` (id INTEGER PRIMARY KEY, val TEXT);`); err != nil {
		t.Fatalf("create table: %v", err)
	}
	for i := 1; i <= rows; i++ {
		if _, err := db.Exec(`INSERT INTO `+table+` (val) VALUES (?)`, fmt.Sprintf("row-%d", i)); err != nil {
			t.Fatalf("insert row: %v", err)
		}
	}
}

func TestLiveWALSnapshotAndExclusions(t *testing.T) {
	dataDir := seedWorkspace(t)
	dbPath := filepath.Join(dataDir, "documents", ".tona", "documents.db")
	liveDB, err := sql.Open("sqlite", buildSQLiteDSN(dbPath))
	if err != nil {
		t.Fatalf("open live db: %v", err)
	}
	defer liveDB.Close()
	liveDB.SetMaxOpenConns(1)

	stop := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 100; ; i++ {
			select {
			case <-stop:
				return
			default:
				_, _ = liveDB.Exec(`INSERT INTO docs (val) VALUES (?)`, fmt.Sprintf("live-%d", i))
				time.Sleep(2 * time.Millisecond)
			}
		}
	}()

	outDir := t.TempDir()
	res, err := Create(CreateOptions{DataDir: dataDir, OutPath: outDir, AppVersion: "1.2.3"})
	close(stop)
	wg.Wait()
	if err != nil {
		t.Fatalf("Create during live WAL writes failed: %v", err)
	}
	if res.Encrypted {
		t.Fatalf("expected unencrypted zip")
	}

	ver, err := Verify(res.Path, "")
	if err != nil {
		t.Fatalf("Verify failed: %v", err)
	}
	if !ver.Valid || !ver.DBChecksOK || ver.DBCount != 4 {
		t.Fatalf("unexpected VerifyResult: %+v", ver)
	}
	assertZipIncludesAndExcludes(t, res.Path)
}

func assertZipIncludesAndExcludes(t *testing.T, zipPath string) {
	t.Helper()
	zr, err := zip.OpenReader(zipPath)
	if err != nil {
		t.Fatalf("open zip: %v", err)
	}
	defer zr.Close()
	names := map[string]bool{}
	for _, f := range zr.File {
		names[f.Name] = true
	}
	for _, mustInclude := range []string{
		"manifest.json",
		"notes/welcome.md",
		"notes/.tona-history/journal.json",
		"documents/.tona/documents.db",
		".tona/knowledge.db",
		"scheduled.db",
		"todos.db",
		"chats/chat-1.json",
		"canvas/sheet-1.json",
		"sources/src-1.txt",
	} {
		if !names[mustInclude] {
			t.Errorf("archive missing expected file %q", mustInclude)
		}
	}
	for _, mustSkip := range []string{
		"index.db",
		"index.db-wal",
		"index.db-shm",
		"documents/.tona/documents.db-wal",
		"documents/.tona/thumbs/doc1_p1_600.png",
		"temp.tmp",
		"models/demo.gguf",
		PassphraseFilename,
	} {
		if names[mustSkip] {
			t.Errorf("archive must skip %q", mustSkip)
		}
	}
}

func TestEncryptedRoundTripAndTamperDetection(t *testing.T) {
	dataDir := seedWorkspace(t)
	outDir := t.TempDir()
	pass := "correct horse battery staple 2026"
	res, err := Create(CreateOptions{
		DataDir:    dataDir,
		OutPath:    outDir,
		Passphrase: pass,
		AppVersion: "1.0.0",
	})
	if err != nil {
		t.Fatalf("Create encrypted: %v", err)
	}
	if !res.Encrypted || filepath.Ext(res.Path) != ".tona-backup" {
		t.Fatalf("expected .tona-backup encrypted output, got %+v", res)
	}
	enc, err := IsEncryptedFile(res.Path)
	if err != nil || !enc {
		t.Fatalf("IsEncryptedFile = %v, %v; want true", enc, err)
	}
	if _, err := Verify(res.Path, ""); !errors.Is(err, ErrPassphraseRequired) {
		t.Fatalf("empty passphrase err = %v; want ErrPassphraseRequired", err)
	}
	if _, err := Verify(res.Path, "wrong-passphrase"); !errors.Is(err, ErrBadPassphrase) {
		t.Fatalf("wrong passphrase err = %v; want ErrBadPassphrase", err)
	}
	ver, err := Verify(res.Path, pass)
	if err != nil {
		t.Fatalf("Verify with right passphrase: %v", err)
	}
	if !ver.Encrypted || !ver.Valid || !ver.DBChecksOK {
		t.Fatalf("unexpected verify result: %+v", ver)
	}

	// Tamper ciphertext byte.
	raw, err := os.ReadFile(res.Path)
	if err != nil {
		t.Fatalf("read encrypted: %v", err)
	}
	tampered := append([]byte(nil), raw...)
	tampered[len(tampered)-5] ^= 0xff
	tamperedPath := filepath.Join(outDir, "tampered-body.tona-backup")
	mustWrite(t, tamperedPath, string(tampered))
	if _, err := Verify(tamperedPath, pass); !errors.Is(err, ErrBadPassphrase) {
		t.Fatalf("tampered ciphertext err = %v; want ErrBadPassphrase", err)
	}

	// Tamper AAD header byte (salt).
	tamperedHdr := append([]byte(nil), raw...)
	tamperedHdr[10] ^= 0x01
	tamperedHdrPath := filepath.Join(outDir, "tampered-hdr.tona-backup")
	mustWrite(t, tamperedHdrPath, string(tamperedHdr))
	if _, err := Verify(tamperedHdrPath, pass); !errors.Is(err, ErrBadPassphrase) {
		t.Fatalf("tampered header err = %v; want ErrBadPassphrase", err)
	}
}

func TestVerifyRejectsZipSlipAndCorruptDB(t *testing.T) {
	dir := t.TempDir()
	for _, badName := range []string{"../escape.txt", "/abs.txt", "notes/../../escape.txt", `a\b.txt`} {
		zp := filepath.Join(dir, fmt.Sprintf("slip-%x.zip", sha256.Sum256([]byte(badName))))
		writeCustomZip(t, zp, map[string][]byte{badName: []byte("boom")}, false)
		if _, err := Verify(zp, ""); !errors.Is(err, ErrZipSlip) {
			t.Errorf("path %q: err = %v; want ErrZipSlip", badName, err)
		}
	}

	// Symlink entry inside zip must be rejected.
	symZip := filepath.Join(dir, "symlink.zip")
	writeSymlinkZip(t, symZip)
	if _, err := Verify(symZip, ""); !errors.Is(err, ErrZipSlip) {
		t.Fatalf("symlink zip err = %v; want ErrZipSlip", err)
	}

	// Corrupted SQLite file with valid manifest SHA-256 must fail PRAGMA integrity_check.
	badDB := append([]byte("SQLite format 3\x00"), bytes.Repeat([]byte{0xde, 0xad}, 2048)...)
	corruptZip := filepath.Join(dir, "corrupt-db.zip")
	writeCustomZip(t, corruptZip, map[string][]byte{"scheduled.db": badDB}, true)
	if _, err := Verify(corruptZip, ""); err == nil {
		t.Fatalf("expected corrupted sqlite db to fail Verify")
	}
}

func writeCustomZip(t *testing.T, zipPath string, files map[string][]byte, includeManifest bool) {
	t.Helper()
	f, err := os.Create(zipPath)
	if err != nil {
		t.Fatalf("create zip: %v", err)
	}
	defer f.Close()
	zw := zip.NewWriter(f)
	m := Manifest{Version: FormatVersion, CreatedAt: time.Now().UTC().Format(time.RFC3339)}
	for name, body := range files {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatalf("zip entry %s: %v", name, err)
		}
		_, _ = w.Write(body)
		sum := sha256.Sum256(body)
		m.Files = append(m.Files, ManifestEntry{Path: name, Size: int64(len(body)), SHA256: hex.EncodeToString(sum[:])})
	}
	if includeManifest || len(files) > 0 {
		raw, _ := json.Marshal(m)
		w, _ := zw.Create(ManifestName)
		_, _ = w.Write(raw)
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("close zip: %v", err)
	}
}

func writeSymlinkZip(t *testing.T, zipPath string) {
	t.Helper()
	f, err := os.Create(zipPath)
	if err != nil {
		t.Fatalf("create symlink zip: %v", err)
	}
	defer f.Close()
	zw := zip.NewWriter(f)
	hdr := &zip.FileHeader{Name: "notes/link.md", Method: zip.Deflate}
	hdr.SetMode(os.ModeSymlink | 0o777)
	w, _ := zw.CreateHeader(hdr)
	_, _ = w.Write([]byte("/etc/passwd"))
	raw, _ := json.Marshal(Manifest{Version: FormatVersion, CreatedAt: time.Now().UTC().Format(time.RFC3339)})
	mw, _ := zw.Create(ManifestName)
	_, _ = mw.Write(raw)
	_ = zw.Close()
}

func TestRestoreCreatesSafetyCopyAndPermissions(t *testing.T) {
	parent := t.TempDir()
	dataDir := filepath.Join(parent, "workspace")
	if err := os.MkdirAll(dataDir, 0o700); err != nil {
		t.Fatalf("mkdir workspace: %v", err)
	}
	mustWrite(t, filepath.Join(dataDir, "notes", "page.md"), "original version")
	createWALDB(t, filepath.Join(dataDir, "scheduled.db"), "jobs", 2)

	outDir := t.TempDir()
	created, err := Create(CreateOptions{DataDir: dataDir, OutPath: outDir, Passphrase: "secret"})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}

	// Mutate live workspace after backup.
	mustWrite(t, filepath.Join(dataDir, "notes", "page.md"), "mutated version")
	mustWrite(t, filepath.Join(dataDir, "notes", "extra.md"), "should move to safety copy")

	restored, err := Restore(created.Path, dataDir, "secret")
	if err != nil {
		t.Fatalf("Restore: %v", err)
	}
	if restored.SafetyBackup == "" {
		t.Fatalf("expected safety backup path")
	}
	got, err := os.ReadFile(filepath.Join(dataDir, "notes", "page.md"))
	if err != nil || string(got) != "original version" {
		t.Fatalf("restored note = %q, err=%v; want original version", string(got), err)
	}
	if _, err := os.Stat(filepath.Join(dataDir, "notes", "extra.md")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("extra file should not remain in restored workspace")
	}
	safetyNote, err := os.ReadFile(filepath.Join(restored.SafetyBackup, "notes", "page.md"))
	if err != nil || string(safetyNote) != "mutated version" {
		t.Fatalf("safety copy note = %q, err=%v; want mutated version", string(safetyNote), err)
	}
	if runtime.GOOS != "windows" {
		di, _ := os.Stat(dataDir)
		fi, _ := os.Stat(filepath.Join(dataDir, "notes", "page.md"))
		if di.Mode().Perm() != 0o700 {
			t.Errorf("restored dataDir perm = %o; want 0700", di.Mode().Perm())
		}
		if fi.Mode().Perm() != 0o600 {
			t.Errorf("restored file perm = %o; want 0600", fi.Mode().Perm())
		}
	}
}

func TestPruneOnlyRemovesTonaBackupFiles(t *testing.T) {
	dir := t.TempDir()
	for i := 1; i <= 6; i++ {
		ext := ".zip"
		if i%2 == 0 {
			ext = ".tona-backup"
		}
		mustWrite(t, filepath.Join(dir, fmt.Sprintf("tona-backup-2026-12-0%d-020000%s", i, ext)), "data")
	}
	// Unrelated files and a directory matching the name pattern must NEVER be touched.
	mustWrite(t, filepath.Join(dir, "keep-me.txt"), "user file")
	mustWrite(t, filepath.Join(dir, "other-backup.zip"), "other zip")
	mustWrite(t, filepath.Join(dir, "tona-backup-custom.zip"), "custom name")
	if err := os.MkdirAll(filepath.Join(dir, "tona-backup-2020-01-01-000000.zip"), 0o700); err != nil {
		t.Fatalf("mkdir trap dir: %v", err)
	}

	removed, err := Prune(dir, 2)
	if err != nil {
		t.Fatalf("Prune: %v", err)
	}
	if removed != 4 {
		t.Fatalf("removed = %d; want 4", removed)
	}
	remaining, err := ListBackups(dir)
	if err != nil || len(remaining) != 2 {
		t.Fatalf("remaining = %+v, err=%v; want 2", remaining, err)
	}
	if remaining[0].Filename != "tona-backup-2026-12-06-020000.tona-backup" ||
		remaining[1].Filename != "tona-backup-2026-12-05-020000.zip" {
		t.Fatalf("unexpected remaining backups: %+v", remaining)
	}
	for _, keep := range []string{"keep-me.txt", "other-backup.zip", "tona-backup-custom.zip", "tona-backup-2020-01-01-000000.zip"} {
		if _, err := os.Stat(filepath.Join(dir, keep)); err != nil {
			t.Errorf("unrelated entry %q was modified or deleted: %v", keep, err)
		}
	}
}

func TestRejectRecursiveTargetDir(t *testing.T) {
	dataDir := seedWorkspace(t)
	if err := ValidateTargetDir(dataDir, dataDir, false); !errors.Is(err, ErrRecursiveTarget) {
		t.Fatalf("same dir err = %v; want ErrRecursiveTarget", err)
	}
	sub := filepath.Join(dataDir, "backups")
	if err := ValidateTargetDir(dataDir, sub, false); !errors.Is(err, ErrRecursiveTarget) {
		t.Fatalf("nested subdir err = %v; want ErrRecursiveTarget", err)
	}
	if _, err := Create(CreateOptions{DataDir: dataDir, OutPath: sub}); !errors.Is(err, ErrRecursiveTarget) {
		t.Fatalf("Create into nested subdir err = %v; want ErrRecursiveTarget", err)
	}
	if runtime.GOOS != "windows" {
		linkDir := filepath.Join(t.TempDir(), "sneaky-link")
		if err := os.Symlink(dataDir, linkDir); err == nil {
			if err := ValidateTargetDir(dataDir, linkDir, true); !errors.Is(err, ErrRecursiveTarget) {
				t.Fatalf("symlink into dataDir err = %v; want ErrRecursiveTarget", err)
			}
		}
	}
}

type fakeNotifier struct {
	mu   sync.Mutex
	sent []notify.Notification
}

func (f *fakeNotifier) Send(_ context.Context, n notify.Notification) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.sent = append(f.sent, n)
	return "id-1", nil
}
func (f *fakeNotifier) Available() bool  { return true }
func (f *fakeNotifier) Platform() string { return "test" }
func (f *fakeNotifier) Close() error     { return nil }

func TestSchedulerTickAndFailureNotification(t *testing.T) {
	dataDir := seedWorkspace(t)
	targetDir := t.TempDir()
	notif := &fakeNotifier{}
	sched := NewScheduler(dataDir, "1.0.0", notif)

	day1 := time.Date(2026, 12, 9, 3, 0, 0, 0, time.Local)
	sched.SetNow(func() time.Time { return day1 })
	cfg := Config{Enabled: true, Schedule: ScheduleDaily, Hour: 2, TargetDir: targetDir, KeepCount: 2}
	if err := sched.Store().Save(cfg); err != nil {
		t.Fatalf("save cfg: %v", err)
	}

	ran, err := sched.Tick(context.Background())
	if err != nil || !ran {
		t.Fatalf("first Tick = (%v, %v); want (true, nil)", ran, err)
	}
	// Second tick same day should not run again.
	ran, err = sched.Tick(context.Background())
	if err != nil || ran {
		t.Fatalf("same-day Tick = (%v, %v); want (false, nil)", ran, err)
	}

	// Next day with missing target folder must record error and send OS notification.
	_ = os.RemoveAll(targetDir)
	day2 := day1.Add(24 * time.Hour)
	sched.SetNow(func() time.Time { return day2 })
	ran, err = sched.Tick(context.Background())
	if err == nil || !ran {
		t.Fatalf("missing target Tick = (%v, %v); want (true, error)", ran, err)
	}
	after, _ := sched.Store().Load()
	if after.LastStatus != "error" || after.LastError == "" {
		t.Fatalf("expected recorded error status, got %+v", after)
	}
	notif.mu.Lock()
	gotNotifs := len(notif.sent)
	notif.mu.Unlock()
	if gotNotifs != 1 {
		t.Fatalf("expected 1 failure notification, got %d", gotNotifs)
	}
}

func TestWindowsLockRenameErrorHint(t *testing.T) {
	const wantHint = "stop the running tona-app server and tona-agent before restoring from the command line"
	for _, err := range []error{os.ErrPermission, syscall.Errno(5), syscall.Errno(32), syscall.Errno(33)} {
		wrapped := wrapWorkspaceRenameErrorForOS("windows", "move current workspace", err)
		if !strings.Contains(wrapped.Error(), wantHint) {
			t.Errorf("windows err %v -> %q; missing hint", err, wrapped.Error())
		}
		if !errors.Is(wrapped, err) {
			t.Errorf("wrapped error lost underlying %v", err)
		}
	}
	nonWin := wrapWorkspaceRenameErrorForOS("linux", "move current workspace", os.ErrPermission)
	if strings.Contains(nonWin.Error(), wantHint) {
		t.Errorf("unexpected windows hint on linux: %q", nonWin.Error())
	}
}
