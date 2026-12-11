// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package devices

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

func assertPrivateDBPerms(t *testing.T, dir, dbPath string) {
	t.Helper()
	if runtime.GOOS == "windows" {
		return
	}
	dInfo, err := os.Stat(dir)
	if err != nil || dInfo.Mode().Perm() != 0o700 {
		t.Fatalf("dir perm = %v (err=%v), want 0700", dInfo.Mode().Perm(), err)
	}
	fInfo, err := os.Stat(dbPath)
	if err != nil || fInfo.Mode().Perm() != 0o600 {
		t.Fatalf("db perm = %v (err=%v), want 0600", fInfo.Mode().Perm(), err)
	}
}

func assertTokenNotOnDisk(t *testing.T, dbPath, tok string) {
	t.Helper()
	suffix := tok[len(TokenPrefix):]
	for _, p := range []string{dbPath, dbPath + "-wal", dbPath + "-shm"} {
		raw, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		if bytes.Contains(raw, []byte(tok)) || bytes.Contains(raw, []byte(suffix)) {
			t.Fatalf("raw device token leaked into %s", p)
		}
	}
}

func mustAuth(t *testing.T, st *Store, tok string, forceTouch bool) Device {
	t.Helper()
	dev, ok, err := st.Authenticate(tok, forceTouch)
	if err != nil || !ok {
		t.Fatalf("Authenticate(%v) = (%+v, %v, %v), want ok", forceTouch, dev, ok, err)
	}
	return dev
}

func mustRejectToken(t *testing.T, st *Store, tok string) {
	t.Helper()
	if _, ok, err := st.Authenticate(tok, true); err != nil || ok {
		t.Fatalf("token %q unexpectedly accepted: ok=%v err=%v", tok, ok, err)
	}
}

func TestStoreCreateAndPermsAndNoPlaintextLeak(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "nested")
	dbPath := filepath.Join(dir, "devices.db")
	st, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	assertPrivateDBPerms(t, dir, dbPath)

	var uv int
	if err := st.db.QueryRow("PRAGMA user_version").Scan(&uv); err != nil || uv != 1 {
		t.Fatalf("PRAGMA user_version = %d (err=%v), want 1", uv, err)
	}
	dev, tok, err := st.Create("Tobias's iPhone", "ios")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if !IsDeviceToken(tok) || !strings.HasPrefix(tok, TokenPrefix) {
		t.Fatalf("unexpected token format: %q", tok)
	}
	if !IsValidID(dev.ID) || dev.Name != "Tobias's iPhone" || dev.Platform != PlatformIOS {
		t.Fatalf("unexpected device: %+v", dev)
	}
	if err := st.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	assertTokenNotOnDisk(t, dbPath, tok)
}

func TestStorePersistReopenAndLastSeenThrottle(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "devices.db")
	st, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	now := time.Date(2026, 12, 9, 15, 0, 0, 0, time.UTC)
	st.SetNow(func() time.Time { return now })
	dev, tok, err := st.Create("Tobias's iPhone", "ios")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if err := st.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	// Reopen database (simulating tona-app restart / PC reboot).
	st2, err := Open(dbPath)
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	defer st2.Close()

	// Throttled auth within 1 minute preserves original last_seen_at.
	st2.SetNow(func() time.Time { return now.Add(30 * time.Second) })
	got := mustAuth(t, st2, tok, false)
	if got.ID != dev.ID || !got.LastSeenAt.Equal(now) {
		t.Fatalf("throttled auth = %+v, want id=%s last_seen=%v", got, dev.ID, now)
	}

	// After 1 minute, throttled auth refreshes last_seen_at.
	t3 := now.Add(65 * time.Second)
	st2.SetNow(func() time.Time { return t3 })
	got = mustAuth(t, st2, tok, false)
	if !got.LastSeenAt.Equal(t3) {
		t.Fatalf("unthrottled last_seen_at = %v, want %v", got.LastSeenAt, t3)
	}

	mustRejectToken(t, st2, TokenPrefix+strings.Repeat("0", 64))
	mustRejectToken(t, st2, "not-a-device-token")
}

func TestStoreRevokeIndividualAndAll(t *testing.T) {
	st, err := Open(filepath.Join(t.TempDir(), "devices.db"))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer st.Close()

	now := time.Date(2026, 12, 9, 16, 0, 0, 0, time.UTC)
	st.SetNow(func() time.Time { return now })
	devA, tokA, err := st.Create("iPhone", "ios")
	if err != nil {
		t.Fatal(err)
	}
	now = now.Add(10 * time.Second)
	devB, tokB, err := st.Create("Pixel 9", "android")
	if err != nil {
		t.Fatal(err)
	}

	list, err := st.ListActive()
	if err != nil || len(list) != 2 || list[0].ID != devB.ID || list[1].ID != devA.ID {
		t.Fatalf("ListActive = %+v (err=%v)", list, err)
	}
	if revoked, err := st.Revoke(devA.ID); err != nil || !revoked {
		t.Fatalf("Revoke(A) = (%v, %v)", revoked, err)
	}
	if revokedAgain, err := st.Revoke(devA.ID); err != nil || revokedAgain {
		t.Fatalf("second Revoke(A) = (%v, %v), want false", revokedAgain, err)
	}
	mustRejectToken(t, st, tokA)
	mustAuth(t, st, tokB, true)

	if n, err := st.RevokeAll(); err != nil || n != 1 {
		t.Fatalf("RevokeAll = (%d, %v), want 1", n, err)
	}
	mustRejectToken(t, st, tokB)
	assertRevokedCounts(t, st, 0, 2)
}

func assertRevokedCounts(t *testing.T, st *Store, wantActive, wantRevoked int) {
	t.Helper()
	list, err := st.ListActive()
	if err != nil || len(list) != wantActive {
		t.Fatalf("ListActive len = %d (err=%v), want %d", len(list), err, wantActive)
	}
	var revokedCount int
	if err := st.db.QueryRow(`SELECT COUNT(*) FROM devices WHERE revoked_at IS NOT NULL`).Scan(&revokedCount); err != nil || revokedCount != wantRevoked {
		t.Fatalf("revoked_at count = %d (err=%v), want %d", revokedCount, err, wantRevoked)
	}
}

func TestStoreMaxPairedDevicesCap(t *testing.T) {
	st, err := Open(filepath.Join(t.TempDir(), "devices.db"))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer st.Close()

	var firstID string
	for i := range MaxPairedDevices {
		dev, _, err := st.Create("Phone", "ios")
		if err != nil {
			t.Fatalf("Create #%d: %v", i, err)
		}
		if i == 0 {
			firstID = dev.ID
		}
	}
	if _, _, err := st.Create("One too many", "android"); !errors.Is(err, ErrDeviceLimit) {
		t.Fatalf("Create beyond cap err = %v, want ErrDeviceLimit", err)
	}
	if ok, err := st.Revoke(firstID); err != nil || !ok {
		t.Fatalf("Revoke(first) = (%v, %v)", ok, err)
	}
	if _, _, err := st.Create("Replacement", "android"); err != nil {
		t.Fatalf("Create after revoke failed: %v", err)
	}
}

func TestSanitizeNameAndPlatformHelpers(t *testing.T) {
	if got := NormalizePlatform("  IOS "); got != PlatformIOS {
		t.Fatalf("NormalizePlatform(IOS) = %q", got)
	}
	if got := NormalizePlatform("unknown"); got != PlatformOther {
		t.Fatalf("NormalizePlatform(unknown) = %q", got)
	}
	if got := SanitizeName("  My\x00\n\t  iPhone\u200b  ", PlatformIOS); got != "My iPhone" {
		t.Fatalf("SanitizeName = %q", got)
	}
	longName := strings.Repeat("\u00e9", 100)
	if got := SanitizeName(longName, PlatformOther); utf8.RuneCountInString(got) != MaxNameRunes {
		t.Fatalf("SanitizeName long rune count = %d, want %d", utf8.RuneCountInString(got), MaxNameRunes)
	}
	if got := SanitizeName("   \n\t ", PlatformAndroid); got != "Android device" {
		t.Fatalf("SanitizeName blank fallback = %q", got)
	}
	name, plat := InferFromUserAgent("Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)")
	if name != "iPhone" || plat != PlatformIOS {
		t.Fatalf("InferFromUserAgent(iPhone) = (%q, %q)", name, plat)
	}
	if !IsValidID("dev_0123456789abcdef01234567") || IsValidID("../etc/passwd") || IsValidID("short") {
		t.Fatal("IsValidID validation mismatch")
	}
}

func TestOpenRelativePath(t *testing.T) {
	t.Chdir(t.TempDir())
	st, err := Open("./rel-data/devices.db")
	if err != nil {
		t.Fatalf("Open relative path: %v", err)
	}
	defer st.Close()
	if _, err := st.ListActive(); err != nil {
		t.Fatalf("ListActive on relative devices DB: %v", err)
	}
}
