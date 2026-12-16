// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"context"
	"testing"
	"time"
)

func TestS3RunNowKeepsFreshArchiveWhenOlderNamesSortLater(t *testing.T) {
	srv, fs := newFakeS3Server(t, "test-access-key", "test-secret-key", "eu-central-1", "tona-bkp")
	fs.mu.Lock()
	for _, n := range []string{"2099-01-01-000000", "2099-01-02-000000", "2099-01-03-000000"} {
		fs.objects["pre/tona-backup-"+n+".tona-backup"] = []byte("old")
	}
	fs.mu.Unlock()
	sched := NewScheduler(seedWorkspace(t), "1.0.0", nil)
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
		KeepCount: 2, EncryptEnabled: true,
	}
	if err := sched.Store().Save(cfg); err != nil {
		t.Fatal(err)
	}
	ts := time.Date(2026, 12, 9, 2, 0, 0, 0, time.UTC)
	sched.SetNow(func() time.Time { return ts })
	res, err := sched.RunNow(context.Background(), "")
	if err != nil {
		t.Fatalf("RunNow: %v", err)
	}
	fs.mu.Lock()
	_, kept := fs.objects["pre/"+res.Filename]
	fs.mu.Unlock()
	if !kept {
		t.Fatalf("fresh remote archive %s was pruned", res.Filename)
	}
	if len(res.Warnings) == 0 {
		t.Fatalf("want a retention warning, got none")
	}
}
