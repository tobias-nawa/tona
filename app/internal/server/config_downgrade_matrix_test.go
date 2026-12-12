// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package server

import (
	"bytes"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/backup"
	"github.com/tobias-nawa/tona/app/internal/i18n"
	"github.com/tobias-nawa/tona/app/internal/notify"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

type configDowngradeCase struct {
	name    string
	relFile string
	payload string
	check   func(t *testing.T, dir, filePath string)
}

func TestVersionedJSONConfigDowngradeMatrix(t *testing.T) {
	cases := []configDowngradeCase{
		{
			name:    "settings.json",
			relFile: "settings.json",
			payload: "{\n  \"version\": 99,\n  \"locale\": \"de\",\n  \"onboarded\": true,\n  \"future_theme\": \"midnight\"\n}\n",
			check:   checkSettingsDowngrade,
		},
		{
			name:    "backup-config.json",
			relFile: backup.ConfigFilename,
			payload: "{\n  \"version\": 99,\n  \"enabled\": true,\n  \"schedule\": \"daily\",\n  \"hour\": 4,\n  \"keep_count\": 7,\n  \"future_tier\": \"archive\"\n}\n",
			check:   checkBackupConfigDowngrade,
		},
		{
			name:    "backup-remote-secrets.json",
			relFile: backup.RemoteSecretsFilename,
			payload: "{\n  \"version\": 99,\n  \"s3_secret_key\": \"future-secret\",\n  \"future_kms_key\": \"kms-v99\"\n}\n",
			check:   checkBackupSecretsDowngrade,
		},
		{
			name:    "notify-policy.json",
			relFile: "notify-policy.json",
			payload: "{\n  \"version\": 99,\n  \"quiet_hours\": {\"enabled\": true, \"start\": \"22:00\", \"end\": \"07:00\"},\n  \"future_channels\": [\"push\"]\n}\n",
			check:   checkNotifyPolicyDowngrade,
		},
		{
			name:    "web-search.json",
			relFile: "web-search.json",
			payload: "{\n  \"version\": 99,\n  \"auto_approve_search\": true,\n  \"future_provider\": \"v99\"\n}\n",
			check:   checkWebSearchDowngrade,
		},
		{
			name:    "sources/settings.json",
			relFile: filepath.Join("sources", "settings.json"),
			payload: "{\n  \"version\": 99,\n  \"forget_days\": 90,\n  \"future_policy\": \"keep\"\n}\n",
			check:   checkSourcesSettingsDowngrade,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			filePath := filepath.Join(dir, tc.relFile)
			if err := os.MkdirAll(filepath.Dir(filePath), 0o700); err != nil {
				t.Fatalf("mkdir %s: %v", tc.relFile, err)
			}
			orig := []byte(tc.payload)
			if err := os.WriteFile(filePath, orig, 0o600); err != nil {
				t.Fatalf("seed %s: %v", tc.relFile, err)
			}

			tc.check(t, dir, filePath)

			after, err := os.ReadFile(filePath)
			if err != nil {
				t.Fatalf("%s disappeared or became unreadable: %v", tc.relFile, err)
			}
			if !bytes.Equal(after, orig) {
				t.Fatalf("%s bytes clobbered!\ngot:\n%s\nwant:\n%s", tc.relFile, string(after), string(orig))
			}
		})
	}
}

func assertFutureVersionErr(t *testing.T, label string, err, wantSentinel error) {
	t.Helper()
	if err == nil {
		t.Fatalf("%s unexpectedly succeeded on version 99 config", label)
	}
	if wantSentinel != nil && !errors.Is(err, wantSentinel) {
		t.Fatalf("%s err = %v, want %v", label, err, wantSentinel)
	}
	if !strings.Contains(err.Error(), "version 99") {
		t.Fatalf("%s err = %q, want message mentioning \"version 99\"", label, err.Error())
	}
}

func checkSettingsDowngrade(t *testing.T, _ string, filePath string) {
	t.Helper()
	cat, err := i18n.Default()
	if err != nil {
		t.Fatal(err)
	}
	_, err = LoadSettingsFile(filePath, cat)
	assertFutureVersionErr(t, "LoadSettingsFile", err, ErrUnsupportedSettingsVersion)

	st := newSettingsStore(filePath, cat)
	en := "en"
	onboarded := false
	_, err = st.update(&en, &onboarded)
	assertFutureVersionErr(t, "settingsStore.update", err, ErrUnsupportedSettingsVersion)

	err = writeSettingsFile(filePath, AppSettings{Locale: "en", Onboarded: false})
	assertFutureVersionErr(t, "writeSettingsFile", err, ErrUnsupportedSettingsVersion)

	f := newFixture(t, "http://127.0.0.1:1", "")
	f.cfg.SettingsPath = filePath
	f.h = New(f.cfg)
	f.login(t)
	res := f.do(t, f.api(http.MethodPatch, "/api/settings", `{"locale":"en","onboarded":false}`))
	if res.Code != http.StatusConflict {
		t.Fatalf("PATCH /api/settings status = %d, want 409 (%s)", res.Code, res.Body.String())
	}
}

func assertBackupDowngrade409(t *testing.T, f *fixture, method, path, body string) {
	t.Helper()
	res := f.do(t, f.api(method, path, body))
	if res.Code != http.StatusConflict || !strings.Contains(res.Body.String(), "unsupported_config_version") {
		t.Fatalf("%s %s status = %d body = %s, want 409 unsupported_config_version", method, path, res.Code, res.Body.String())
	}
}

func checkBackupConfigDowngrade(t *testing.T, dir, _ string) {
	t.Helper()
	store := backup.NewConfigStore(dir)
	_, err := store.Load()
	assertFutureVersionErr(t, "ConfigStore.Load", err, backup.ErrUnsupportedConfigVersion)

	cfg := backup.DefaultConfig()
	cfg.Enabled = true
	cfg.Schedule = backup.ScheduleDaily
	err = store.Save(cfg)
	assertFutureVersionErr(t, "ConfigStore.Save", err, backup.ErrUnsupportedConfigVersion)

	err = store.UpdateStatus("2026-04-01T10:00:00Z", "ok", "", "backup.zip")
	assertFutureVersionErr(t, "ConfigStore.UpdateStatus", err, backup.ErrUnsupportedConfigVersion)

	f := newFixture(t, "http://127.0.0.1:1", "")
	f.cfg.Backup = backup.NewScheduler(dir, "1.0.0", nil)
	f.h = New(f.cfg)
	f.login(t)
	assertBackupDowngrade409(t, f, http.MethodGet, "/api/backup/config", "")
	assertBackupDowngrade409(t, f, http.MethodPatch, "/api/backup/config", `{"enabled":true,"schedule":"daily"}`)
	assertBackupDowngrade409(t, f, http.MethodGet, "/api/backup/archives", "")
	assertBackupDowngrade409(t, f, http.MethodPost, "/api/backup/remote/test", `{"target_type":"s3"}`)
}

func checkBackupSecretsDowngrade(t *testing.T, dir, filePath string) {
	t.Helper()
	store := backup.NewConfigStore(dir)
	_, err := store.LoadSecrets()
	assertFutureVersionErr(t, "ConfigStore.LoadSecrets", err, backup.ErrUnsupportedConfigVersion)

	err = store.SaveSecrets(backup.RemoteSecrets{S3SecretKey: "downgraded-overwrite"})
	assertFutureVersionErr(t, "ConfigStore.SaveSecrets(non-empty)", err, backup.ErrUnsupportedConfigVersion)

	err = store.SaveSecrets(backup.RemoteSecrets{})
	assertFutureVersionErr(t, "ConfigStore.SaveSecrets(empty)", err, backup.ErrUnsupportedConfigVersion)

	f := newFixture(t, "http://127.0.0.1:1", "")
	f.cfg.Backup = backup.NewScheduler(dir, "1.0.0", nil)
	f.h = New(f.cfg)
	f.login(t)
	assertBackupDowngrade409(t, f, http.MethodGet, "/api/backup/config", "")
	assertBackupDowngrade409(t, f, http.MethodPatch, "/api/backup/config", `{"s3_secret_key":"downgraded"}`)
	assertBackupDowngrade409(t, f, http.MethodPost, "/api/backup/remote/test", `{"target_type":"s3"}`)

	// Also verify GET /api/backup/archives returns 409 when remote backup-config.json is v1 and secrets are v99.
	liveDir := t.TempDir()
	remoteCfg := backup.DefaultConfig()
	remoteCfg.TargetType = backup.TargetS3
	remoteCfg.EncryptEnabled = true
	remoteCfg.S3 = backup.S3Config{Endpoint: "https://s3.example.com", Bucket: "b", AccessKey: "ak"}
	if err := backup.NewConfigStore(liveDir).Save(remoteCfg); err != nil {
		t.Fatalf("seed remote backup-config.json: %v", err)
	}
	futureBytes, err := os.ReadFile(filePath)
	if err != nil {
		t.Fatal(err)
	}
	liveSecrets := filepath.Join(liveDir, backup.RemoteSecretsFilename)
	if err := os.WriteFile(liveSecrets, futureBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	fLive := newFixture(t, "http://127.0.0.1:1", "")
	fLive.cfg.Backup = backup.NewScheduler(liveDir, "1.0.0", nil)
	fLive.h = New(fLive.cfg)
	fLive.login(t)
	assertBackupDowngrade409(t, fLive, http.MethodGet, "/api/backup/archives", "")
	afterLive, err := os.ReadFile(liveSecrets)
	if err != nil || !bytes.Equal(afterLive, futureBytes) {
		t.Fatalf("live backup-remote-secrets.json was modified: err=%v got=%q", err, string(afterLive))
	}
}

func checkNotifyPolicyDowngrade(t *testing.T, _ string, filePath string) {
	t.Helper()
	_, err := notify.OpenPolicy(filePath)
	assertFutureVersionErr(t, "notify.OpenPolicy", err, notify.ErrUnsupportedPolicyVersion)

	// Also verify an already-open Policy refuses to clobber a future-version file replaced on disk.
	liveDir := t.TempDir()
	livePath := filepath.Join(liveDir, "notify-policy.json")
	pol, err := notify.OpenPolicy(livePath)
	if err != nil {
		t.Fatalf("OpenPolicy empty: %v", err)
	}
	futureBytes, err := os.ReadFile(filePath)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(livePath, futureBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	before := pol.Snapshot()
	err = pol.SetQuietHours(notify.QuietHours{Enabled: false, Start: "23:00", End: "06:00"})
	assertFutureVersionErr(t, "Policy.SetQuietHours", err, notify.ErrUnsupportedPolicyVersion)

	err = pol.PauseFor(time.Hour)
	assertFutureVersionErr(t, "Policy.PauseFor", err, notify.ErrUnsupportedPolicyVersion)

	err = pol.Resume()
	assertFutureVersionErr(t, "Policy.Resume", err, notify.ErrUnsupportedPolicyVersion)

	if got := pol.Snapshot(); got != before {
		t.Fatalf("Policy in-memory state mutated on future-version error: got=%+v want=%+v", got, before)
	}

	f := newFixture(t, "http://127.0.0.1:1", "")
	f.cfg.NotifyPolicy = pol
	f.h = New(f.cfg)
	f.login(t)
	for _, body := range []string{
		`{"minutes":60}`,
		`{"resume":true}`,
		`{"quiet_hours":{"enabled":true,"start":"22:00","end":"07:00"}}`,
	} {
		res := f.do(t, f.api(http.MethodPost, "/api/agent/notifications", body))
		if res.Code != http.StatusConflict || !strings.Contains(res.Body.String(), "unsupported_policy_version") {
			t.Fatalf("POST /api/agent/notifications (%s) status = %d body = %s, want 409 unsupported_policy_version", body, res.Code, res.Body.String())
		}
	}

	afterLive, err := os.ReadFile(livePath)
	if err != nil || !bytes.Equal(afterLive, futureBytes) {
		t.Fatalf("live notify-policy.json was modified: err=%v got=%q", err, string(afterLive))
	}
}

func checkWebSearchDowngrade(t *testing.T, _ string, filePath string) {
	t.Helper()
	_, err := websearch.OpenSettings(filePath)
	assertFutureVersionErr(t, "websearch.OpenSettings", err, websearch.ErrUnsupportedSettingsVersion)

	livePath := filepath.Join(t.TempDir(), "web-search.json")
	st, err := websearch.OpenSettings(livePath)
	if err != nil {
		t.Fatalf("OpenSettings empty: %v", err)
	}
	futureBytes, err := os.ReadFile(filePath)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(livePath, futureBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	err = st.Set(websearch.Settings{AutoApproveSearch: false})
	assertFutureVersionErr(t, "SettingsStore.Set", err, websearch.ErrUnsupportedSettingsVersion)

	f := newFixture(t, "http://127.0.0.1:1", "")
	f.cfg.WebSearch = &websearch.Service{Settings: st}
	f.h = New(f.cfg)
	f.login(t)
	res := f.do(t, f.api(http.MethodPut, "/api/web-search/settings", `{"auto_approve_search":false}`))
	if res.Code != http.StatusConflict {
		t.Fatalf("PUT /api/web-search/settings status = %d, want 409 (%s)", res.Code, res.Body.String())
	}
	afterLive, err := os.ReadFile(livePath)
	if err != nil || !bytes.Equal(afterLive, futureBytes) {
		t.Fatalf("live web-search.json was modified: err=%v got=%q", err, string(afterLive))
	}
}

func checkSourcesSettingsDowngrade(t *testing.T, _ string, filePath string) {
	t.Helper()
	_, err := sources.Open(filepath.Dir(filePath))
	assertFutureVersionErr(t, "sources.Open", err, sources.ErrUnsupportedSettingsVersion)

	liveDir := t.TempDir()
	st, err := sources.Open(liveDir)
	if err != nil {
		t.Fatalf("sources.Open empty: %v", err)
	}
	livePath := filepath.Join(liveDir, "settings.json")
	futureBytes, err := os.ReadFile(filePath)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(livePath, futureBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	_, err = st.LoadSettings()
	assertFutureVersionErr(t, "sources.Store.LoadSettings", err, sources.ErrUnsupportedSettingsVersion)
	err = st.SetSettings(sources.Settings{ForgetDays: 0})
	assertFutureVersionErr(t, "sources.Store.SetSettings", err, sources.ErrUnsupportedSettingsVersion)
	_, err = st.Sweep()
	assertFutureVersionErr(t, "sources.Store.Sweep", err, sources.ErrUnsupportedSettingsVersion)

	f := newFixture(t, "http://127.0.0.1:1", "")
	f.cfg.Sources = st
	f.h = New(f.cfg)
	f.login(t)
	res := f.do(t, f.api(http.MethodPut, "/api/sources/settings", `{"forget_days":0}`))
	if res.Code != http.StatusConflict {
		t.Fatalf("PUT /api/sources/settings status = %d, want 409 (%s)", res.Code, res.Body.String())
	}
	afterLive, err := os.ReadFile(livePath)
	if err != nil || !bytes.Equal(afterLive, futureBytes) {
		t.Fatalf("live sources/settings.json was modified: err=%v got=%q", err, string(afterLive))
	}
}
