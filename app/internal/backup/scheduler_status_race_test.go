// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package backup

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"
)

func seedBackupWorkspace(t *testing.T) string {
	t.Helper()
	dataDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dataDir, "settings.json"), []byte(`{"version":1}`), 0o600); err != nil {
		t.Fatal(err)
	}
	return dataDir
}

func TestSchedulerRunNowPreservesConcurrentConfigEditsLocal(t *testing.T) {
	dataDir := seedBackupWorkspace(t)
	targetDir := t.TempDir()

	sched := NewScheduler(dataDir, "1.2.3", nil)
	initial := DefaultConfig()
	initial.Enabled, initial.Schedule, initial.Hour, initial.KeepCount, initial.TargetDir = true, ScheduleDaily, 2, 5, targetDir
	if err := sched.Store().Save(initial); err != nil {
		t.Fatalf("Save initial: %v", err)
	}

	runAt := time.Date(2026, 4, 15, 10, 0, 0, 0, time.UTC)
	var edited atomic.Bool
	// Mutate config on disk after RunNow loads initial cfg and before RunNow saves status.
	sched.SetNow(func() time.Time {
		if edited.CompareAndSwap(false, true) {
			cur, _ := sched.Store().Load()
			cur.Schedule, cur.Hour, cur.KeepCount = ScheduleWeekly, 6, 14
			_ = sched.Store().Save(cur)
		}
		return runAt
	})

	res, err := sched.RunNow(context.Background(), "")
	if err != nil {
		t.Fatalf("RunNow: %v", err)
	}
	got, err := sched.Store().Load()
	if err != nil {
		t.Fatalf("Load after RunNow: %v", err)
	}
	if got.Schedule != ScheduleWeekly || got.Hour != 6 || got.KeepCount != 14 {
		t.Fatalf("concurrent config edit clobbered: got schedule=%q hour=%d keep=%d", got.Schedule, got.Hour, got.KeepCount)
	}
	if got.LastStatus != "ok" || got.LastError != "" || got.LastFile != res.Filename {
		t.Fatalf("status fields not updated: status=%q err=%q file=%q want=%q", got.LastStatus, got.LastError, got.LastFile, res.Filename)
	}

	assertRunNowErrorPreservesEditsAndLastFile(t, sched, got, res.Filename, runAt.Add(time.Hour))
}

func assertRunNowErrorPreservesEditsAndLastFile(t *testing.T, sched *Scheduler, base Config, wantLastFile string, runAt time.Time) {
	t.Helper()
	badCfg := base
	badCfg.TargetDir = filepath.Join(t.TempDir(), "does-not-exist")
	if err := sched.Store().Save(badCfg); err != nil {
		t.Fatalf("Save badCfg: %v", err)
	}
	var edited atomic.Bool
	sched.SetNow(func() time.Time {
		if edited.CompareAndSwap(false, true) {
			cur, _ := sched.Store().Load()
			cur.Hour = 9
			_ = sched.Store().Save(cur)
		}
		return runAt
	})
	if _, err := sched.RunNow(context.Background(), ""); err == nil {
		t.Fatal("expected RunNow error for missing target dir")
	}
	afterErr, err := sched.Store().Load()
	if err != nil {
		t.Fatalf("Load after error: %v", err)
	}
	if afterErr.Hour != 9 || afterErr.LastStatus != "error" || afterErr.LastFile != wantLastFile {
		t.Fatalf("error path clobbered config or LastFile: hour=%d status=%q file=%q", afterErr.Hour, afterErr.LastStatus, afterErr.LastFile)
	}
}

func newBlockingWebDAVServer(t *testing.T) (*httptest.Server, chan struct{}, chan struct{}) {
	t.Helper()
	inUpload := make(chan struct{})
	editDone := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodPut:
			close(inUpload)
			<-editDone
			w.WriteHeader(http.StatusCreated)
		case "PROPFIND":
			w.Header().Set("Content-Type", "application/xml")
			w.WriteHeader(http.StatusMultiStatus)
			_, _ = w.Write([]byte(`<?xml version="1.0"?><d:multistatus xmlns:d="DAV:"></d:multistatus>`))
		default:
			w.WriteHeader(http.StatusOK)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, inUpload, editDone
}

func TestSchedulerRunNowPreservesConcurrentConfigEditsRemote(t *testing.T) {
	dataDir := seedBackupWorkspace(t)
	srv, inUpload, editDone := newBlockingWebDAVServer(t)

	sched := NewScheduler(dataDir, "1.2.3", nil)
	if err := sched.Store().SetPassphrase("secret-pass"); err != nil {
		t.Fatalf("SetPassphrase: %v", err)
	}
	cfg := DefaultConfig()
	cfg.Enabled, cfg.Schedule, cfg.Hour, cfg.KeepCount = true, ScheduleDaily, 3, 7
	cfg.EncryptEnabled, cfg.TargetType = true, TargetWebDAV
	cfg.WebDAV = WebDAVConfig{URL: srv.URL + "/backups/", Username: "user", AllowInsecureHTTP: true}
	if err := sched.Store().Save(cfg); err != nil {
		t.Fatalf("Save remote cfg: %v", err)
	}
	if err := sched.Store().SaveSecrets(RemoteSecrets{WebDAVPassword: "pw"}); err != nil {
		t.Fatalf("SaveSecrets: %v", err)
	}

	type runOut struct {
		res *CreateResult
		err error
	}
	done := make(chan runOut, 1)
	go func() {
		res, err := sched.RunNow(context.Background(), "")
		done <- runOut{res: res, err: err}
	}()

	<-inUpload
	cur, err := sched.Store().Load()
	if err != nil {
		t.Fatalf("concurrent Load: %v", err)
	}
	cur.Schedule, cur.Hour, cur.KeepCount = ScheduleWeekly, 11, 21
	if err := sched.Store().Save(cur); err != nil {
		t.Fatalf("concurrent Save: %v", err)
	}
	close(editDone)

	out := <-done
	if out.err != nil {
		t.Fatalf("remote RunNow: %v", out.err)
	}
	got, err := sched.Store().Load()
	if err != nil {
		t.Fatalf("Load after remote RunNow: %v", err)
	}
	if got.Schedule != ScheduleWeekly || got.Hour != 11 || got.KeepCount != 21 {
		t.Fatalf("remote RunNow clobbered concurrent edit: schedule=%q hour=%d keep=%d", got.Schedule, got.Hour, got.KeepCount)
	}
	if got.LastStatus != "ok" || got.LastFile != out.res.Filename {
		t.Fatalf("remote status not recorded: status=%q file=%q want=%q", got.LastStatus, got.LastFile, out.res.Filename)
	}
}
