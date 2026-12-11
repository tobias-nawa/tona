// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"bytes"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func fetchI18nWithHeader(t *testing.T, f *fixture, path, acceptLang string) i18nResponse {
	t.Helper()
	req := f.api(http.MethodGet, path, "")
	if acceptLang != "" {
		req.Header.Set("Accept-Language", acceptLang)
	}
	res := f.do(t, req)
	if res.Code != http.StatusOK {
		t.Fatalf("GET %s status %d: %s", path, res.Code, res.Body)
	}
	var out i18nResponse
	if err := json.Unmarshal(res.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	return out
}

func fetchI18n(t *testing.T, f *fixture, path string) i18nResponse {
	return fetchI18nWithHeader(t, f, path, "")
}

func clearLocaleEnv(t *testing.T) {
	t.Helper()
	t.Setenv("LC_ALL", "")
	t.Setenv("LC_MESSAGES", "")
	t.Setenv("LANG", "")
}

func patchAppSettings(t *testing.T, f *fixture, body string) settingsResponse {
	t.Helper()
	res := f.do(t, f.api(http.MethodPatch, "/api/settings", body))
	if res.Code != http.StatusOK {
		t.Fatalf("PATCH /api/settings status %d: %s", res.Code, res.Body)
	}
	var st settingsResponse
	if err := json.Unmarshal(res.Body.Bytes(), &st); err != nil {
		t.Fatal(err)
	}
	return st
}

func assertMode0600(t *testing.T, path string) {
	t.Helper()
	if runtime.GOOS == "windows" {
		return
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("settings.json missing: %v", err)
	}
	if mode := info.Mode().Perm(); mode != 0o600 {
		t.Fatalf("settings.json mode %o, want 0600", mode)
	}
}

func TestI18nDefaultAndLivePreview(t *testing.T) {
	clearLocaleEnv(t)
	fe := newFakeEngine(t, "")
	f := newFixture(t, fe.URL, "")
	f.cfg.SettingsPath = filepath.Join(t.TempDir(), "settings.json")
	f.h = New(f.cfg)
	f.login(t)

	got := fetchI18n(t, f, "/api/i18n")
	if got.Locale != "en" || got.Onboarded || !got.NeedsOnboarding {
		t.Fatalf("unexpected default i18n state: locale=%q onboarded=%v needs=%v", got.Locale, got.Onboarded, got.NeedsOnboarding)
	}
	if len(got.Locales) < 2 || got.Strings["nav.settings"] != "Settings" {
		t.Fatalf("unexpected default catalog: locales=%+v nav.settings=%q", got.Locales, got.Strings["nav.settings"])
	}

	prev := fetchI18n(t, f, "/api/i18n?locale=de")
	if prev.Locale != "de" || prev.Strings["nav.settings"] != "Einstellungen" || prev.Strings["onboarding.continue"] != "Weiter" {
		t.Fatalf("unexpected German preview: locale=%q settings=%q continue=%q", prev.Locale, prev.Strings["nav.settings"], prev.Strings["onboarding.continue"])
	}

	qps := fetchI18n(t, f, "/api/i18n?locale=qps")
	if qps.Locale != "qps" || qps.Strings["nav.settings"] != "\u27e6Settings\u27e7" {
		t.Fatalf("unexpected pseudo-locale response: locale=%q settings=%q", qps.Locale, qps.Strings["nav.settings"])
	}
}

func TestAutoLocaleDetectionAndPersistedOverride(t *testing.T) {
	clearLocaleEnv(t)
	fe := newFakeEngine(t, "")
	f := newFixture(t, fe.URL, "")
	f.cfg.SettingsPath = filepath.Join(t.TempDir(), "settings.json")
	f.h = New(f.cfg)
	f.login(t)

	// 1. Accept-Language weights + regional variants (de-AT / de-CH -> de).
	if got := fetchI18nWithHeader(t, f, "/api/i18n", "fr-FR,en-US;q=0.4,de-AT;q=0.9"); got.Locale != "de" {
		t.Fatalf("Accept-Language de-AT;q=0.9 -> %q, want de", got.Locale)
	}
	if got := fetchI18nWithHeader(t, f, "/api/i18n", "de-CH,en;q=0.5"); got.Locale != "de" {
		t.Fatalf("Accept-Language de-CH -> %q, want de", got.Locale)
	}
	if got := fetchI18nWithHeader(t, f, "/api/i18n", "fr-FR,es;q=0.8"); got.Locale != "en" {
		t.Fatalf("unsupported Accept-Language -> %q, want en fallback", got.Locale)
	}

	// 2. OS env fallback when Accept-Language is absent or unsupported.
	t.Setenv("LANG", "de_DE.UTF-8")
	if got := fetchI18nWithHeader(t, f, "/api/i18n", "fr-FR"); got.Locale != "de" {
		t.Fatalf("OS LANG=de_DE.UTF-8 fallback -> %q, want de", got.Locale)
	}
	// Browser Accept-Language still beats OS env when matched.
	if got := fetchI18nWithHeader(t, f, "/api/i18n", "en-US,en;q=0.9"); got.Locale != "en" {
		t.Fatalf("browser Accept-Language en-US should beat OS LANG=de -> %q", got.Locale)
	}

	// 3. Persisted choice in settings.json overrides both Accept-Language and OS env.
	patchAppSettings(t, f, `{"locale":"en","onboarded":true}`)
	if got := fetchI18nWithHeader(t, f, "/api/i18n", "de-DE,de;q=0.9"); got.Locale != "en" {
		t.Fatalf("persisted en must override Accept-Language de-DE, got %q", got.Locale)
	}
	// Pseudo-locale qps cannot be persisted via PATCH /api/settings.
	if bad := f.do(t, f.api(http.MethodPatch, "/api/settings", `{"locale":"qps"}`)); bad.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 when persisting qps, got %d", bad.Code)
	}
}

func TestSettingsPersistenceAcrossRestart(t *testing.T) {
	fe := newFakeEngine(t, "")
	f := newFixture(t, fe.URL, "")
	settingsPath := filepath.Join(t.TempDir(), "settings.json")
	f.cfg.SettingsPath = settingsPath
	f.h = New(f.cfg)
	f.login(t)

	st := patchAppSettings(t, f, `{"locale":"de","onboarded":true}`)
	if st.Locale != "de" || !st.Onboarded || st.NeedsOnboarding {
		t.Fatalf("unexpected patched settings: %+v", st)
	}
	assertMode0600(t, settingsPath)

	f.h = New(f.cfg)
	f.login(t)
	after := fetchI18n(t, f, "/api/i18n")
	if after.Locale != "de" || !after.Onboarded || after.NeedsOnboarding {
		t.Fatalf("settings did not persist across restart: locale=%q onboarded=%v needs=%v", after.Locale, after.Onboarded, after.NeedsOnboarding)
	}
	if after.Strings["nav.new_chat"] != "Neuer Chat" {
		t.Fatalf("expected persisted German strings, got nav.new_chat=%q", after.Strings["nav.new_chat"])
	}
}

func TestSettingsValidationAndExistingWorkspaceSkipsOnboarding(t *testing.T) {
	fe := newFakeEngine(t, "")
	f := newFixture(t, fe.URL, "")

	bad := f.do(t, f.api(http.MethodPatch, "/api/settings", `{"locale":"xx"}`))
	if bad.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for unknown locale, got %d", bad.Code)
	}

	if _, err := f.store.Create("Existing chat"); err != nil {
		t.Fatal(err)
	}
	res := f.do(t, f.api(http.MethodGet, "/api/settings", ""))
	if res.Code != http.StatusOK {
		t.Fatalf("GET /api/settings status %d", res.Code)
	}
	var st settingsResponse
	if err := json.Unmarshal(res.Body.Bytes(), &st); err != nil {
		t.Fatal(err)
	}
	if st.Onboarded || st.NeedsOnboarding {
		t.Fatalf("existing workspace should skip onboarding: %+v", st)
	}

	f.cookie = nil
	unauth := f.do(t, f.api(http.MethodGet, "/api/i18n", ""))
	if unauth.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without session, got %d", unauth.Code)
	}
}

func TestSettingsConfigVersioning(t *testing.T) {
	path := filepath.Join(t.TempDir(), "settings.json")

	// Round-trip write emits "version": 1 on disk.
	if err := writeSettingsFile(path, AppSettings{Locale: "de", Onboarded: true}); err != nil {
		t.Fatalf("writeSettingsFile: %v", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var disk map[string]any
	if err := json.Unmarshal(raw, &disk); err != nil {
		t.Fatalf("decode raw settings.json: %v", err)
	}
	if disk["version"] != float64(1) {
		t.Fatalf("settings.json version = %#v, want 1", disk["version"])
	}
	loaded, err := LoadSettingsFile(path, nil)
	if err != nil || loaded.Version != 1 || loaded.Locale != "de" || !loaded.Onboarded {
		t.Fatalf("LoadSettingsFile round-trip = (%+v, %v)", loaded, err)
	}

	// Legacy v0 JSON without "version" defaults to version 1.
	if err := os.WriteFile(path, []byte(`{"locale":"en","onboarded":true}`), 0o600); err != nil {
		t.Fatal(err)
	}
	legacy, err := LoadSettingsFile(path, nil)
	if err != nil || legacy.Version != 1 || legacy.Locale != "en" || !legacy.Onboarded {
		t.Fatalf("LoadSettingsFile legacy = (%+v, %v)", legacy, err)
	}

	// Explicit version 0, negative, future (> 1), and non-integer versions fail clearly.
	for _, tc := range []struct {
		name string
		raw  string
	}{
		{"version_2", `{"version":2,"locale":"en"}`},
		{"version_0", `{"version":0,"locale":"en"}`},
		{"version_negative", `{"version":-1,"locale":"en"}`},
		{"version_string", `{"version":"1","locale":"en"}`},
		{"version_float", `{"version":1.5,"locale":"en"}`},
		{"version_bool", `{"version":true,"locale":"en"}`},
		{"version_null", `{"version":null,"locale":"en"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := filepath.Join(t.TempDir(), "settings.json")
			if err := os.WriteFile(p, []byte(tc.raw), 0o600); err != nil {
				t.Fatal(err)
			}
			if _, err := LoadSettingsFile(p, nil); err == nil {
				t.Fatalf("LoadSettingsFile(%s) unexpectedly succeeded", tc.raw)
			}
		})
	}
}

func assertFileBytesUnchanged(t *testing.T, path string, want []byte) {
	t.Helper()
	got, err := os.ReadFile(path)
	if err != nil || !bytes.Equal(got, want) {
		t.Fatalf("settings.json altered: got %q err=%v, want %q", string(got), err, string(want))
	}
}

func TestSettingsStoreFailClosedOnFutureVersionAndReloadRecovery(t *testing.T) {
	settingsPath := filepath.Join(t.TempDir(), "settings.json")
	futureRaw := []byte(`{"version": 2, "locale": "de", "onboarded": true}` + "\n")
	if err := os.WriteFile(settingsPath, futureRaw, 0o600); err != nil {
		t.Fatal(err)
	}

	// Direct settingsStore refuses update() and keeps future bytes untouched.
	st := newSettingsStore(settingsPath, nil)
	en := "en"
	if _, err := st.update(&en, nil); !errors.Is(err, ErrUnsupportedSettingsVersion) {
		t.Fatalf("settingsStore.update err = %v; want ErrUnsupportedSettingsVersion", err)
	}
	assertFileBytesUnchanged(t, settingsPath, futureRaw)

	// HTTP endpoints: GET works without touching disk, PATCH returns 409 without clobbering.
	assertFutureSettingsHTTPBehavior(t, settingsPath, futureRaw)

	// Reloading a valid version 1 file clears the error and allows updates again.
	validRaw := []byte(`{"version": 1, "locale": "de", "onboarded": true}` + "\n")
	if err := os.WriteFile(settingsPath, validRaw, 0o600); err != nil {
		t.Fatal(err)
	}
	st.reload()
	updated, err := st.update(&en, nil)
	if err != nil || updated.Locale != "en" || !updated.Onboarded {
		t.Fatalf("update after valid reload = (%+v, %v); want locale=en onboarded=true", updated, err)
	}
	reloaded, err := LoadSettingsFile(settingsPath, nil)
	if err != nil || reloaded.Version != 1 || reloaded.Locale != "en" {
		t.Fatalf("persisted v1 settings = (%+v, %v)", reloaded, err)
	}
}

func assertFutureSettingsHTTPBehavior(t *testing.T, settingsPath string, futureRaw []byte) {
	t.Helper()
	fe := newFakeEngine(t, "")
	f := newFixture(t, fe.URL, "")
	f.cfg.SettingsPath = settingsPath
	f.h = New(f.cfg)
	f.login(t)

	_ = fetchI18n(t, f, "/api/i18n")
	if getRes := f.do(t, f.api(http.MethodGet, "/api/settings", "")); getRes.Code != http.StatusOK {
		t.Fatalf("GET /api/settings status = %d; want 200", getRes.Code)
	}
	patchRes := f.do(t, f.api(http.MethodPatch, "/api/settings", `{"locale":"en","onboarded":false}`))
	if patchRes.Code != http.StatusConflict || !strings.Contains(patchRes.Body.String(), "unsupported_settings_version") {
		t.Fatalf("PATCH /api/settings = %d %s; want 409 unsupported_settings_version", patchRes.Code, patchRes.Body)
	}
	assertFileBytesUnchanged(t, settingsPath, futureRaw)
}
