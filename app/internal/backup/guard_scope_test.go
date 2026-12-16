// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"context"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

// Names every store accepts must be accepted by the backup guard unless they are a real SQLite sidecar.
func TestGuardAcceptsStoreNamesExceptRealSidecars(t *testing.T) {
	pages := []string{"Trip-journal", "X.db", "a-wal", "notes-shm", "my.db-backup", "Travel-journal", "sync.dbx"}
	for _, raw := range pages {
		name, err := notes.CleanName(raw)
		if err != nil {
			t.Fatalf("CleanName(%q): %v", raw, err)
		}
		for _, rel := range []string{"notes/" + name + ".md", "notes/" + name + "/child.md"} {
			if why := unrestorableReason(rel); why != "" {
				t.Errorf("unrestorableReason(%q) = %q; want accepted", rel, why)
			}
		}
	}
	for _, raw := range []string{"Travel-journal", "X.db", "a-wal", "Taxes/2026-journal"} {
		folder, err := documents.SanitizeFolderPath(raw)
		if err != nil {
			t.Fatalf("SanitizeFolderPath(%q): %v", raw, err)
		}
		if why := unrestorableReason("documents/" + folder + "/a.pdf"); why != "" {
			t.Errorf("document folder %q rejected: %s", folder, why)
		}
	}
	rejected := []string{
		"sync.db-wal", "notes/x.db-shm", "documents/.tona/documents.db-journal",
		"sync.db/x", "todos.db/", ".tona/knowledge.db/x", "devices.db-wal",
	}
	for _, rel := range rejected {
		if unrestorableReason(rel) == "" {
			t.Errorf("unrestorableReason(%q) accepted; want rejected", rel)
		}
	}
}

func TestRoundTripKeepsJournalAndDBNamedUserContent(t *testing.T) {
	dataDir := t.TempDir()
	files := map[string]string{
		"notes/Trip-journal.md":          "# trip",
		"notes/Trip-journal/Day 1.md":    "day one",
		"notes/X.db/Child.md":            "under a db-named page",
		"documents/Travel-journal/a.pdf": "pdf bytes",
	}
	for rel, body := range files {
		mustWrite(t, filepath.Join(dataDir, filepath.FromSlash(rel)), body)
	}
	res, err := CreateVerified(CreateOptions{DataDir: dataDir, OutPath: t.TempDir(), Passphrase: "pw"})
	if err != nil {
		t.Fatalf("CreateVerified: %v", err)
	}
	if len(res.Warnings) != 0 || res.FileCount != len(files) {
		t.Fatalf("warnings=%v file_count=%d; want none and %d", res.Warnings, res.FileCount, len(files))
	}
	if _, err := Verify(res.Path, "pw"); err != nil {
		t.Fatalf("Verify: %v", err)
	}
	if _, err := Restore(res.Path, dataDir, "pw"); err != nil {
		t.Fatalf("Restore: %v", err)
	}
	for rel, body := range files {
		got, err := os.ReadFile(filepath.Join(dataDir, filepath.FromSlash(rel)))
		if err != nil || string(got) != body {
			t.Errorf("%s after restore = %q, %v; want %q", rel, got, err, body)
		}
	}
}

// Every database file name literal opened by a store outside this package must be in ownedDatabases.
func TestOwnedDatabasesCoverStoreSources(t *testing.T) {
	lit := regexp.MustCompile(`"([A-Za-z0-9_-]+\.db)"`)
	owned := map[string]bool{}
	for _, n := range ownedDatabases {
		owned[n] = true
	}
	walkGoSources(t, func(rel, src string) {
		if strings.HasPrefix(rel, "internal/backup/") || strings.HasPrefix(rel, "cmd/uifixture/") {
			return
		}
		for _, m := range lit.FindAllStringSubmatch(src, -1) {
			if !owned[m[1]] {
				t.Errorf("%s opens %q, which is missing from ownedDatabases in path_guard.go", rel, m[1])
			}
		}
	})
}

// SnapshotSQLite opens its source read-write and runs its schema SQL, so only call sites that are
// guarded by isSQLiteFile (owned stores) may use it.
func TestSnapshotSQLiteOnlyForOwnedStores(t *testing.T) {
	guarded := map[string]bool{"internal/backup/archive.go": true, "internal/backup/verify_restore.go": true}
	call := regexp.MustCompile(`\bSnapshotSQLite\(`)
	walkGoSources(t, func(rel, src string) {
		if rel == "internal/backup/sqlite.go" || !call.MatchString(src) {
			return
		}
		if !guarded[rel] || !strings.Contains(src, "isSQLiteFile(") {
			t.Errorf("%s calls SnapshotSQLite without an isSQLiteFile guard", rel)
		}
	})
}

// Archives must be verified before they are streamed, uploaded, or used to prune older ones.
func TestEveryCreateCallIsVerified(t *testing.T) {
	outside := regexp.MustCompile(`\bbackup\.Create\(`)
	inside := regexp.MustCompile(`(^|[^.\w])Create\(CreateOptions`)
	walkGoSources(t, func(rel, src string) {
		re := outside
		if strings.HasPrefix(rel, "internal/backup/") {
			re = inside
		}
		if re.MatchString(src) && rel != "internal/backup/scheduler_verify.go" {
			t.Errorf("%s calls Create directly; use CreateVerified", rel)
		}
	})
}

func walkGoSources(t *testing.T, fn func(rel, src string)) {
	t.Helper()
	root := filepath.Join("..", "..")
	err := filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() || !strings.HasSuffix(p, ".go") || strings.HasSuffix(p, "_test.go") {
			return nil
		}
		b, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(root, p)
		fn(filepath.ToSlash(rel), string(b))
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestRunNowKeepsFreshArchiveWhenOlderNamesSortLater(t *testing.T) {
	dataDir := seedWorkspace(t)
	targetDir := t.TempDir()
	for _, n := range []string{"2099-01-01-000000", "2099-01-02-000000", "2099-01-03-000000"} {
		mustWrite(t, filepath.Join(targetDir, "tona-backup-"+n+".zip"), "old")
	}
	sched := NewScheduler(dataDir, "1.0.0", nil)
	now := time.Date(2026, 12, 9, 3, 0, 0, 0, time.UTC)
	sched.SetNow(func() time.Time { return now })
	if err := sched.Store().Save(Config{Enabled: true, Schedule: ScheduleDaily, Hour: 2, TargetDir: targetDir, KeepCount: 2}); err != nil {
		t.Fatal(err)
	}
	res, err := sched.RunNow(context.Background(), "")
	if err != nil {
		t.Fatalf("RunNow: %v", err)
	}
	if _, err := os.Stat(filepath.Join(targetDir, res.Filename)); err != nil {
		t.Fatalf("fresh archive was pruned: %v", err)
	}
	if len(res.Warnings) == 0 || !strings.Contains(res.Warnings[len(res.Warnings)-1], "clock") {
		t.Fatalf("warnings = %v; want a clock warning", res.Warnings)
	}
}

func TestPruneVictimsProtectsAndWarns(t *testing.T) {
	names := []string{
		"tona-backup-2099-01-03-000000.zip", "tona-backup-2099-01-02-000000.zip",
		"tona-backup-2026-12-09-030000.zip", "tona-backup-2026-12-08-030000.zip", "note.txt",
	}
	victims, warn := pruneVictims(names, 2, "tona-backup-2026-12-09-030000.zip")
	if len(victims) != 1 || victims[0] != "tona-backup-2026-12-08-030000.zip" || warn == "" {
		t.Fatalf("victims=%v warn=%q", victims, warn)
	}
	if v, w := pruneVictims(names, 2, "tona-backup-2099-01-03-000000.zip"); len(v) != 2 || w != "" {
		t.Fatalf("protected newest: victims=%v warn=%q", v, w)
	}
}
