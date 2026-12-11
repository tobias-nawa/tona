// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestBackupConfigVersioning(t *testing.T) {
	dir := t.TempDir()
	store := NewConfigStore(dir)

	cfg := DefaultConfig()
	cfg.Enabled = true
	cfg.Schedule = ScheduleDaily
	cfg.Hour = 4
	if err := store.Save(cfg); err != nil {
		t.Fatalf("Save: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, ConfigFilename))
	if err != nil {
		t.Fatal(err)
	}
	var disk map[string]any
	if err := json.Unmarshal(raw, &disk); err != nil {
		t.Fatalf("unmarshal raw backup-config.json: %v", err)
	}
	if disk["version"] != float64(1) {
		t.Fatalf("backup-config.json version = %#v, want 1", disk["version"])
	}
	loaded, err := store.Load()
	if err != nil || loaded.Version != 1 || loaded.Schedule != ScheduleDaily || loaded.Hour != 4 {
		t.Fatalf("Load round-trip = (%+v, %v)", loaded, err)
	}

	// Legacy v0 JSON without "version" defaults to version 1.
	legacyJSON := `{"enabled":true,"schedule":"weekly","hour":3,"keep_count":5}`
	if err := os.WriteFile(filepath.Join(dir, ConfigFilename), []byte(legacyJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	legacy, err := store.Load()
	if err != nil || legacy.Version != 1 || legacy.Schedule != ScheduleWeekly || legacy.KeepCount != 5 {
		t.Fatalf("Load legacy = (%+v, %v)", legacy, err)
	}

	// Unsupported and non-integer versions fail with a clear error.
	for _, tc := range []struct {
		name string
		raw  string
	}{
		{"version_2", `{"version":2,"schedule":"off"}`},
		{"version_0", `{"version":0,"schedule":"off"}`},
		{"version_negative", `{"version":-1,"schedule":"off"}`},
		{"version_string", `{"version":"1","schedule":"off"}`},
		{"version_float", `{"version":1.5,"schedule":"off"}`},
		{"version_bool", `{"version":true,"schedule":"off"}`},
		{"version_null", `{"version":null,"schedule":"off"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := t.TempDir()
			if err := os.WriteFile(filepath.Join(d, ConfigFilename), []byte(tc.raw), 0o600); err != nil {
				t.Fatal(err)
			}
			if _, err := NewConfigStore(d).Load(); err == nil {
				t.Fatalf("Load(%s) unexpectedly succeeded", tc.raw)
			}
		})
	}
}

func TestBackupRemoteSecretsVersioning(t *testing.T) {
	dir := t.TempDir()
	store := NewConfigStore(dir)

	if err := store.SaveSecrets(RemoteSecrets{S3SecretKey: "s3-top-secret"}); err != nil {
		t.Fatalf("SaveSecrets: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, RemoteSecretsFilename))
	if err != nil {
		t.Fatal(err)
	}
	var disk map[string]any
	if err := json.Unmarshal(raw, &disk); err != nil {
		t.Fatalf("unmarshal raw backup-remote-secrets.json: %v", err)
	}
	if disk["version"] != float64(1) {
		t.Fatalf("backup-remote-secrets.json version = %#v, want 1", disk["version"])
	}
	loaded, err := store.LoadSecrets()
	if err != nil || loaded.Version != 1 || loaded.S3SecretKey != "s3-top-secret" {
		t.Fatalf("LoadSecrets round-trip = (%+v, %v)", loaded, err)
	}

	// Clearing all secret fields still removes the file even when Version is populated.
	loaded.S3SecretKey = ""
	if err := store.SaveSecrets(loaded); err != nil {
		t.Fatalf("SaveSecrets empty: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, RemoteSecretsFilename)); !os.IsNotExist(err) {
		t.Fatalf("expected secrets file removed when empty, stat err=%v", err)
	}

	// Legacy v0 JSON without "version" defaults to version 1.
	if err := os.WriteFile(filepath.Join(dir, RemoteSecretsFilename), []byte(`{"webdav_password":"pw"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	legacy, err := store.LoadSecrets()
	if err != nil || legacy.Version != 1 || legacy.WebDAVPassword != "pw" {
		t.Fatalf("LoadSecrets legacy = (%+v, %v)", legacy, err)
	}

	// Unsupported and non-integer versions fail with a clear error.
	for _, tc := range []struct {
		name string
		raw  string
	}{
		{"version_2", `{"version":2,"s3_secret_key":"k"}`},
		{"version_0", `{"version":0,"s3_secret_key":"k"}`},
		{"version_negative", `{"version":-1,"s3_secret_key":"k"}`},
		{"version_string", `{"version":"1","s3_secret_key":"k"}`},
		{"version_float", `{"version":1.5,"s3_secret_key":"k"}`},
		{"version_bool", `{"version":true,"s3_secret_key":"k"}`},
		{"version_null", `{"version":null,"s3_secret_key":"k"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := t.TempDir()
			if err := os.WriteFile(filepath.Join(d, RemoteSecretsFilename), []byte(tc.raw), 0o600); err != nil {
				t.Fatal(err)
			}
			if _, err := NewConfigStore(d).LoadSecrets(); err == nil {
				t.Fatalf("LoadSecrets(%s) unexpectedly succeeded", tc.raw)
			}
		})
	}
}
