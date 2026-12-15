// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/devices"
)

type pairAuthResp struct {
	OK           bool     `json:"ok"`
	DeviceID     string   `json:"device_id"`
	DeviceToken  string   `json:"device_token"`
	DeviceName   string   `json:"device_name"`
	Platform     string   `json:"platform"`
	APIVersion   int      `json:"api_version"`
	MinClientAPI int      `json:"min_client_api"`
	Capabilities []string `json:"capabilities"`
}

type devicesListResp struct {
	Devices []deviceListItem `json:"devices"`
}

func newPersistentLANFixture(t *testing.T, dbPath string) (*fixture, *devices.Store) {
	t.Helper()
	devStore, err := devices.Open(dbPath)
	if err != nil {
		t.Fatalf("devices.Open: %v", err)
	}
	f := newFixture(t, "http://127.0.0.1:1", "")
	f.cfg.LANEnabled = true
	f.cfg.BaseURL = "http://192.168.1.50:" + testPort
	f.cfg.AllowedHosts = []string{"192.168.1.50"}
	f.cfg.Devices = devStore
	f.h = New(f.cfg)
	f.login(t)
	return f, devStore
}

func createPairToken(t *testing.T, f *fixture) string {
	t.Helper()
	res := f.do(t, f.api(http.MethodPost, "/api/pair/create", `{}`))
	if res.Code != http.StatusOK {
		t.Fatalf("POST /api/pair/create: %d %s", res.Code, res.Body)
	}
	var pair struct {
		URL string `json:"url"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &pair); err != nil {
		t.Fatal(err)
	}
	parts := strings.SplitN(pair.URL, "#token=", 2)
	if len(parts) != 2 {
		t.Fatalf("unexpected pair url: %q", pair.URL)
	}
	return parts[1]
}

func lanBearerRequest(method, path, body, bearer string) *http.Request {
	req := lanAPIRequest(method, path, body, nil)
	req.Header.Set("Authorization", "Bearer "+bearer)
	return req
}

func pairDeviceVia(t *testing.T, f *fixture, route, name, platform string) (pairAuthResp, *http.Cookie) {
	t.Helper()
	tok := createPairToken(t, f)
	payload, _ := json.Marshal(map[string]string{
		"token":       tok,
		"device_name": name,
		"platform":    platform,
	})
	res := f.do(t, lanAPIRequest(http.MethodPost, route, string(payload), nil))
	if res.Code != http.StatusOK {
		t.Fatalf("POST %s: %d %s", route, res.Code, res.Body)
	}
	var out pairAuthResp
	if err := json.Unmarshal(res.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	cookies := res.Result().Cookies()
	if len(cookies) == 0 {
		t.Fatalf("POST %s returned no session cookie", route)
	}
	return out, cookies[0]
}

func assertDeviceListSafe(t *testing.T, f *fixture, req *http.Request, wantCount int, forbiddenSecrets ...string) {
	t.Helper()
	res := f.do(t, req)
	if res.Code != http.StatusOK {
		t.Fatalf("GET /api/devices: %d %s", res.Code, res.Body)
	}
	rawBody := res.Body.String()
	for _, secret := range append([]string{"token_hash"}, forbiddenSecrets...) {
		if secret != "" && strings.Contains(rawBody, secret) {
			t.Fatalf("GET /api/devices leaked %q: %s", secret, rawBody)
		}
	}
	var list devicesListResp
	if err := json.Unmarshal(res.Body.Bytes(), &list); err != nil {
		t.Fatal(err)
	}
	if len(list.Devices) != wantCount {
		t.Fatalf("device count = %d, want %d", len(list.Devices), wantCount)
	}
}

func TestDevicePairExchangeAndSingleUse(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "devices.db")
	f, devStore := newPersistentLANFixture(t, dbPath)
	defer devStore.Close()

	// Redeem single-use QR via POST /api/auth.
	pairTok := createPairToken(t, f)
	res := f.do(t, lanAPIRequest(http.MethodPost, "/api/auth",
		`{"token":"`+pairTok+`","device_name":"Tobias's iPhone","platform":"ios"}`, nil))
	if res.Code != http.StatusOK {
		t.Fatalf("POST /api/auth redeem: %d %s", res.Code, res.Body)
	}
	var devA pairAuthResp
	if err := json.Unmarshal(res.Body.Bytes(), &devA); err != nil {
		t.Fatal(err)
	}
	if !devA.OK || !devices.IsValidID(devA.DeviceID) || !devices.IsDeviceToken(devA.DeviceToken) {
		t.Fatalf("unexpected auth resp: %+v", devA)
	}
	if devA.DeviceName != "Tobias's iPhone" || devA.Platform != "ios" {
		t.Fatalf("unexpected metadata: %+v", devA)
	}
	assertDevicesAPICapabilities(t, devA.APIVersion, devA.MinClientAPI, devA.Capabilities)
	cookieA := res.Result().Cookies()[0]

	// Second redemption of the same pair_token must fail.
	if again := f.do(t, lanAPIRequest(http.MethodPost, "/api/auth", `{"token":"`+pairTok+`"}`, nil)); again.Code != http.StatusUnauthorized {
		t.Fatalf("second redeem status = %d, want 401", again.Code)
	}

	// Redeem a second QR via POST /api/pair/exchange and verify non-pair tokens are rejected.
	devB, _ := pairDeviceVia(t, f, "/api/pair/exchange", "Pixel 9", "android")
	if !devB.OK || devB.Platform != "android" || devB.DeviceName != "Pixel 9" {
		t.Fatalf("unexpected pair/exchange resp: %+v", devB)
	}
	assertDevicesAPICapabilities(t, devB.APIVersion, devB.MinClientAPI, devB.Capabilities)
	assertAuthTokensAdvertiseCapabilities(t, f, devA.DeviceToken, testToken)
	for _, bad := range []string{testToken, devA.DeviceToken} {
		if r := f.do(t, lanAPIRequest(http.MethodPost, "/api/pair/exchange", `{"token":"`+bad+`"}`, nil)); r.Code != http.StatusUnauthorized {
			t.Errorf("pair/exchange accepted non-pair token: %d", r.Code)
		}
	}

	// Paired devices cannot list all paired devices (desktop-only); desktop can without leaking secrets.
	if got := f.do(t, lanAPIRequest(http.MethodGet, "/api/devices", "", cookieA)); got.Code != http.StatusForbidden {
		t.Fatalf("paired GET /api/devices = %d %s, want 403", got.Code, got.Body)
	}
	assertDeviceListSafe(t, f, f.api(http.MethodGet, "/api/devices", ""), 2, devA.DeviceToken, devB.DeviceToken)
}

func assertAuthTokensAdvertiseCapabilities(t *testing.T, f *fixture, tokens ...string) {
	t.Helper()
	for _, tok := range tokens {
		reauth := f.do(t, lanAPIRequest(http.MethodPost, "/api/auth", `{"token":"`+tok+`"}`, nil))
		if reauth.Code != http.StatusOK {
			t.Fatalf("POST /api/auth reauth = %d %s", reauth.Code, reauth.Body)
		}
		var out pairAuthResp
		if err := json.Unmarshal(reauth.Body.Bytes(), &out); err != nil {
			t.Fatal(err)
		}
		assertDevicesAPICapabilities(t, out.APIVersion, out.MinClientAPI, out.Capabilities)
	}
}

func TestDeviceSeamlessReconnectAfterServerRestart(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "devices.db")
	f1, devStore1 := newPersistentLANFixture(t, dbPath)
	paired, oldCookie := pairDeviceVia(t, f1, "/api/auth", "Work iPhone", "ios")

	// Simulate full tona-app restart / PC reboot: close DB, discard in-memory sessions, reopen DB.
	if err := devStore1.Close(); err != nil {
		t.Fatalf("close devStore1: %v", err)
	}
	f2, devStore2 := newPersistentLANFixture(t, dbPath)
	defer devStore2.Close()

	// Old in-memory session cookie is gone after restart.
	if res := f2.do(t, lanAPIRequest(http.MethodGet, "/api/session", "", oldCookie)); res.Code != http.StatusUnauthorized {
		t.Fatalf("old cookie after restart = %d, want 401", res.Code)
	}

	// 1. Direct Authorization: Bearer <device_token> works immediately after restart without re-scanning QR,
	// while desktop-only GET /api/devices remains forbidden to paired devices.
	if infoRes := f2.do(t, lanBearerRequest(http.MethodGet, "/api/devices/info", "", paired.DeviceToken)); infoRes.Code != http.StatusOK {
		t.Fatalf("Bearer GET /api/devices/info = %d %s", infoRes.Code, infoRes.Body)
	}
	if devRes := f2.do(t, lanBearerRequest(http.MethodGet, "/api/devices", "", paired.DeviceToken)); devRes.Code != http.StatusForbidden {
		t.Fatalf("Bearer GET /api/devices = %d %s, want 403", devRes.Code, devRes.Body)
	}
	assertDeviceListSafe(t, f2, f2.api(http.MethodGet, "/api/devices", ""), 1, paired.DeviceToken)
	if chatsRes := f2.do(t, lanBearerRequest(http.MethodGet, "/api/chats", "", paired.DeviceToken)); chatsRes.Code != http.StatusOK {
		t.Fatalf("Bearer GET /api/chats = %d %s", chatsRes.Code, chatsRes.Body)
	}
	if bad := f2.do(t, lanBearerRequest(http.MethodGet, "/api/chats", "", testToken)); bad.Code != http.StatusUnauthorized {
		t.Fatalf("master token accepted as Bearer: %d", bad.Code)
	}

	// 2. Silent re-auth via POST /api/auth and POST /api/session issues a fresh session cookie.
	assertSilentReauth(t, f2, "/api/auth", paired)
	assertSilentReauth(t, f2, "/api/session", paired)
}

func assertSilentReauth(t *testing.T, f *fixture, route string, paired pairAuthResp) {
	t.Helper()
	res := f.do(t, lanAPIRequest(http.MethodPost, route, `{"token":"`+paired.DeviceToken+`"}`, nil))
	if res.Code != http.StatusOK {
		t.Fatalf("POST %s with device_token = %d %s", route, res.Code, res.Body)
	}
	var out pairAuthResp
	if err := json.Unmarshal(res.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if !out.OK || out.DeviceID != paired.DeviceID || out.DeviceToken != "" {
		t.Fatalf("unexpected %s reauth response: %+v", route, out)
	}
	cookies := res.Result().Cookies()
	if len(cookies) == 0 {
		t.Fatalf("POST %s returned no fresh cookie", route)
	}
	if chk := f.do(t, lanAPIRequest(http.MethodGet, "/api/session", "", cookies[0])); chk.Code != http.StatusNoContent {
		t.Fatalf("fresh session cookie from %s failed: %d", route, chk.Code)
	}
}

func TestDeviceIndividualRevocationIsolation(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "devices.db")
	f, devStore := newPersistentLANFixture(t, dbPath)
	defer devStore.Close()

	devA, cookieA := pairDeviceVia(t, f, "/api/auth", "iPhone 16", "ios")
	devB, cookieB := pairDeviceVia(t, f, "/api/auth", "iPad Air", "ios")

	// Revoke Device A from desktop browser.
	delRes := f.do(t, f.api(http.MethodDelete, "/api/devices/"+devA.DeviceID, ""))
	if delRes.Code != http.StatusOK {
		t.Fatalf("DELETE /api/devices/%s: %d %s", devA.DeviceID, delRes.Code, delRes.Body)
	}

	// Device A's cookie, Bearer token, and POST /api/auth re-auth are all immediately rejected.
	if got := f.do(t, lanAPIRequest(http.MethodGet, "/api/session", "", cookieA)); got.Code != http.StatusUnauthorized {
		t.Errorf("revoked Device A cookie = %d, want 401", got.Code)
	}
	if got := f.do(t, lanBearerRequest(http.MethodGet, "/api/chats", "", devA.DeviceToken)); got.Code != http.StatusUnauthorized {
		t.Errorf("revoked Device A Bearer = %d, want 401", got.Code)
	}
	if got := f.do(t, lanAPIRequest(http.MethodPost, "/api/auth", `{"token":"`+devA.DeviceToken+`"}`, nil)); got.Code != http.StatusUnauthorized {
		t.Errorf("revoked Device A re-auth = %d, want 401", got.Code)
	}

	// Device B and Desktop remain logged in uninterrupted.
	if got := f.do(t, lanAPIRequest(http.MethodGet, "/api/session", "", cookieB)); got.Code != http.StatusNoContent {
		t.Errorf("Device B cookie broken after revoking A: %d", got.Code)
	}
	if got := f.do(t, lanBearerRequest(http.MethodGet, "/api/chats", "", devB.DeviceToken)); got.Code != http.StatusOK {
		t.Errorf("Device B Bearer broken after revoking A: %d", got.Code)
	}
	if got := f.do(t, f.api(http.MethodGet, "/api/session", "")); got.Code != http.StatusNoContent {
		t.Errorf("Desktop cookie broken after revoking A: %d", got.Code)
	}

	// Second delete returns 404; invalid ID returns 400.
	if got := f.do(t, f.api(http.MethodDelete, "/api/devices/"+devA.DeviceID, "")); got.Code != http.StatusNotFound {
		t.Errorf("second DELETE = %d, want 404", got.Code)
	}
	if got := f.do(t, f.api(http.MethodDelete, "/api/devices/bad!id", "")); got.Code != http.StatusBadRequest {
		t.Errorf("invalid ID DELETE = %d, want 400", got.Code)
	}
}

func TestRevokeAllInvalidatesPersistentDevicesAndCookies(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "devices.db")
	f, devStore := newPersistentLANFixture(t, dbPath)
	defer devStore.Close()

	devA, cookieA := pairDeviceVia(t, f, "/api/auth", "Phone A", "ios")
	devB, cookieB := pairDeviceVia(t, f, "/api/auth", "Phone B", "android")

	// Use POST /api/sessions/revoke alias (both /revoke and /revoke-all revoke all devices + sessions).
	revRes := f.do(t, f.api(http.MethodPost, "/api/sessions/revoke", `{}`))
	if revRes.Code != http.StatusOK {
		t.Fatalf("POST /api/sessions/revoke: %d %s", revRes.Code, revRes.Body)
	}

	for name, req := range map[string]*http.Request{
		"desktop-cookie": f.api(http.MethodGet, "/api/session", ""),
		"deviceA-cookie": lanAPIRequest(http.MethodGet, "/api/session", "", cookieA),
		"deviceB-cookie": lanAPIRequest(http.MethodGet, "/api/session", "", cookieB),
		"deviceA-bearer": lanBearerRequest(http.MethodGet, "/api/chats", "", devA.DeviceToken),
		"deviceB-bearer": lanBearerRequest(http.MethodGet, "/api/chats", "", devB.DeviceToken),
		"deviceA-reauth": lanAPIRequest(http.MethodPost, "/api/auth", `{"token":"`+devA.DeviceToken+`"}`, nil),
		"deviceB-reauth": lanAPIRequest(http.MethodPost, "/api/auth", `{"token":"`+devB.DeviceToken+`"}`, nil),
	} {
		if got := f.do(t, req); got.Code != http.StatusUnauthorized {
			t.Errorf("%s after revoke-all = %d, want 401", name, got.Code)
		}
	}

	// Re-login desktop and confirm paired device list is empty.
	f.login(t)
	var list devicesListResp
	listRes := f.do(t, f.api(http.MethodGet, "/api/devices", ""))
	if listRes.Code != http.StatusOK || json.Unmarshal(listRes.Body.Bytes(), &list) != nil || len(list.Devices) != 0 {
		t.Fatalf("devices after revoke-all = %d %s", listRes.Code, listRes.Body)
	}
}

func TestDevicePairCapReturnsConflict(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "devices.db")
	f, devStore := newPersistentLANFixture(t, dbPath)
	defer devStore.Close()

	for range devices.MaxPairedDevices {
		if _, _, err := devStore.Create("Phone", "ios"); err != nil {
			t.Fatal(err)
		}
	}
	pairTok := createPairToken(t, f)
	res := f.do(t, lanAPIRequest(http.MethodPost, "/api/auth", `{"token":"`+pairTok+`"}`, nil))
	if res.Code != http.StatusConflict {
		t.Fatalf("pair above cap = %d %s, want 409", res.Code, res.Body)
	}
	if len(res.Result().Cookies()) != 0 {
		t.Fatal("cookie must not be set when device limit is exceeded")
	}
}
