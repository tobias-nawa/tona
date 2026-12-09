// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestPairStoreSingleUseTTLAndCap(t *testing.T) {
	now := time.Date(2026, 12, 9, 10, 0, 0, 0, time.UTC)
	ps := NewPairStore()
	ps.now = func() time.Time { return now }

	tok, exp, err := ps.Create()
	if err != nil {
		t.Fatal(err)
	}
	if len(tok) != 64 || !exp.Equal(now.Add(pairTokenLife)) {
		t.Fatalf("Create = (%q, %v)", tok, exp)
	}
	if !ps.Redeem(tok) {
		t.Fatal("first Redeem returned false")
	}
	if ps.Redeem(tok) {
		t.Fatal("second Redeem succeeded; pairing token must be single-use")
	}

	// Expiry after 5m TTL.
	expTok, _, err := ps.Create()
	if err != nil {
		t.Fatal(err)
	}
	now = now.Add(pairTokenLife)
	if ps.Redeem(expTok) {
		t.Fatal("expired pairing token was accepted")
	}

	// Cap at maxPairTokens (16): creating 17 evicts the oldest.
	var first string
	for i := range maxPairTokens + 1 {
		now = now.Add(time.Second)
		tk, _, err := ps.Create()
		if err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			first = tk
		}
	}
	if ps.Redeem(first) {
		t.Fatal("oldest token beyond maxPairTokens was not evicted")
	}
	if ps.Redeem("not-a-hex-token") {
		t.Fatal("malformed token accepted")
	}
}

func TestParsePublicURL(t *testing.T) {
	okCases := []struct {
		in, wantOrigin, wantHost string
		wantHTTPS                bool
	}{
		{"https://tona.tail12345.ts.net", "https://tona.tail12345.ts.net", "tona.tail12345.ts.net", true},
		{"https://Tona.Example:443/", "https://tona.example", "tona.example", true},
		{"https://tona.example:8443", "https://tona.example:8443", "tona.example:8443", true},
		{"http://tona.local:80/", "http://tona.local", "tona.local", false},
	}
	for _, tc := range okCases {
		orig, host, isHTTPS, err := ParsePublicURL(tc.in)
		if err != nil || orig != tc.wantOrigin || host != tc.wantHost || isHTTPS != tc.wantHTTPS {
			t.Errorf("ParsePublicURL(%q) = (%q, %q, %v, %v), want (%q, %q, %v, nil)",
				tc.in, orig, host, isHTTPS, err, tc.wantOrigin, tc.wantHost, tc.wantHTTPS)
		}
	}
	bad := []string{
		"", "ftp://tona.example", "javascript:alert(1)", "https://*.example",
		"https://user:pass@tona.example", "https://tona.example/sub",
		"https://tona.example/?a=1", "https://tona.example/#frag",
	}
	for _, raw := range bad {
		if _, _, _, err := ParsePublicURL(raw); err == nil {
			t.Errorf("ParsePublicURL(%q) unexpectedly accepted", raw)
		}
	}
}

func TestGuardLANAndPublicURLAndSecureCookie(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	f.cfg.AllowedHosts = []string{"192.168.1.50", "workstation.local", "*.evil.example"}
	f.cfg.PublicURL = "https://tona.tail12345.ts.net"
	f.cfg.LANEnabled = true
	f.cfg.BaseURL = "https://tona.tail12345.ts.net"
	f.h = New(f.cfg)

	// Login over public HTTPS origin sets Secure cookie.
	loginReq := httptest.NewRequest(http.MethodPost, "https://tona.tail12345.ts.net/api/session",
		strings.NewReader(`{"token":"`+testToken+`"}`))
	loginReq.Host = "tona.tail12345.ts.net"
	loginReq.Header.Set("Origin", "https://tona.tail12345.ts.net")
	loginReq.Header.Set("Sec-Fetch-Site", "same-origin")
	loginReq.Header.Set("X-Tona-App", "1")
	loginReq.Header.Set("Content-Type", "application/json")
	res := f.do(t, loginReq)
	if res.Code != http.StatusNoContent {
		t.Fatalf("public URL login: %d %s", res.Code, res.Body)
	}
	var sessCookie *http.Cookie
	for _, c := range res.Result().Cookies() {
		if c.Name == "tona_app_"+testPort {
			sessCookie = c
		}
	}
	if sessCookie == nil || !sessCookie.Secure || !sessCookie.HttpOnly || sessCookie.SameSite != http.SameSiteStrictMode {
		t.Fatalf("cookie flags = %+v, want HttpOnly + Secure + SameSite=Strict", sessCookie)
	}

	// Explicit LAN IP is allowed; arbitrary other LAN IP and wildcard are refused.
	for _, tc := range []struct {
		host   string
		origin string
		want   int
	}{
		{"192.168.1.50:" + testPort, "http://192.168.1.50:" + testPort, http.StatusOK},
		{"workstation.local:" + testPort, "http://workstation.local:" + testPort, http.StatusOK},
		{"tona.tail12345.ts.net", "https://tona.tail12345.ts.net", http.StatusOK},
		{"192.168.1.99:" + testPort, "http://192.168.1.99:" + testPort, http.StatusForbidden},
		{"evil.example:" + testPort, "http://evil.example:" + testPort, http.StatusForbidden},
		{"*.evil.example:" + testPort, "http://*.evil.example:" + testPort, http.StatusForbidden},
		{"192.168.1.50:" + testPort, "https://attacker.example", http.StatusForbidden},
	} {
		req := httptest.NewRequest(http.MethodGet, "http://"+tc.host+"/api/devices/info", nil)
		req.Host = tc.host
		req.Header.Set("Origin", tc.origin)
		req.Header.Set("Sec-Fetch-Site", "same-origin")
		req.Header.Set("X-Tona-App", "1")
		req.AddCookie(sessCookie)
		if got := f.do(t, req); got.Code != tc.want {
			t.Errorf("host=%q origin=%q: code=%d, want %d", tc.host, tc.origin, got.Code, tc.want)
		}
	}
}

func newLANFixture(t *testing.T) *fixture {
	t.Helper()
	f := newFixture(t, "http://127.0.0.1:1", "")
	f.cfg.LANEnabled = true
	f.cfg.BaseURL = "http://192.168.1.50:" + testPort
	f.cfg.AllowedHosts = []string{"192.168.1.50"}
	f.h = New(f.cfg)
	f.login(t)
	return f
}

func lanAPIRequest(method, path, body string, cookie *http.Cookie) *http.Request {
	req := httptest.NewRequest(method, "http://192.168.1.50:"+testPort+path, strings.NewReader(body))
	req.Host = "192.168.1.50:" + testPort
	req.Header.Set("Origin", "http://192.168.1.50:"+testPort)
	req.Header.Set("Sec-Fetch-Site", "same-origin")
	req.Header.Set("X-Tona-App", "1")
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	if cookie != nil {
		req.AddCookie(cookie)
	}
	return req
}

func TestDevicesInfoAndPairCreate(t *testing.T) {
	f := newLANFixture(t)
	infoRes := f.do(t, f.api(http.MethodGet, "/api/devices/info", ""))
	if infoRes.Code != http.StatusOK {
		t.Fatalf("GET /api/devices/info: %d %s", infoRes.Code, infoRes.Body)
	}
	var info struct {
		LANEnabled     bool     `json:"lan_enabled"`
		HTTPS          bool     `json:"https"`
		BaseURL        string   `json:"base_url"`
		ActiveSessions int      `json:"active_sessions"`
		APIVersion     int      `json:"api_version"`
		MinClientAPI   int      `json:"min_client_api"`
		Capabilities   []string `json:"capabilities"`
	}
	if err := json.Unmarshal(infoRes.Body.Bytes(), &info); err != nil {
		t.Fatal(err)
	}
	if !info.LANEnabled || info.HTTPS || info.ActiveSessions != 1 {
		t.Fatalf("unexpected info: %+v", info)
	}
	if info.BaseURL != "http://192.168.1.50:"+testPort {
		t.Fatalf("base_url = %q", info.BaseURL)
	}
	assertDevicesAPICapabilities(t, info.APIVersion, info.MinClientAPI, info.Capabilities)

	pairRes := f.do(t, f.api(http.MethodPost, "/api/pair/create", `{}`))
	if pairRes.Code != http.StatusOK {
		t.Fatalf("POST /api/pair/create: %d %s", pairRes.Code, pairRes.Body)
	}
	var pair struct {
		URL              string   `json:"url"`
		ExpiresInSeconds int      `json:"expires_in_seconds"`
		QRSize           int      `json:"qr_size"`
		Modules          [][]bool `json:"modules"`
	}
	if err := json.Unmarshal(pairRes.Body.Bytes(), &pair); err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(pair.URL, "http://192.168.1.50:"+testPort+"/#token=") || strings.Contains(pair.URL, "?") {
		t.Fatalf("pair URL must use #token= fragment only: %q", pair.URL)
	}
	if pair.ExpiresInSeconds != 300 || pair.QRSize < 21 || len(pair.Modules) != pair.QRSize {
		t.Fatalf("unexpected QR payload: size=%d rows=%d exp=%d", pair.QRSize, len(pair.Modules), pair.ExpiresInSeconds)
	}
}

func assertDevicesAPICapabilities(t *testing.T, apiVer, minClient int, caps []string) {
	t.Helper()
	if apiVer != 1 || minClient != 1 {
		t.Fatalf("api_version=%d min_client_api=%d, want 1/1", apiVer, minClient)
	}
	for _, want := range []string{"sync_v1", "device_tokens_v1", "backup_v1"} {
		if !slices.Contains(caps, want) {
			t.Errorf("capabilities %v missing %q", caps, want)
		}
	}
}

func TestDevicesPairRedeemAndRevokeAll(t *testing.T) {
	f := newLANFixture(t)
	pairRes := f.do(t, f.api(http.MethodPost, "/api/pair/create", `{}`))
	var pair struct {
		URL string `json:"url"`
	}
	if err := json.Unmarshal(pairRes.Body.Bytes(), &pair); err != nil {
		t.Fatal(err)
	}
	pairTok := strings.SplitN(pair.URL, "#token=", 2)[1]

	phoneRes := f.do(t, lanAPIRequest(http.MethodPost, "/api/session", `{"token":"`+pairTok+`"}`, nil))
	if phoneRes.Code != http.StatusNoContent {
		t.Fatalf("first redeem: %d %s", phoneRes.Code, phoneRes.Body)
	}
	phoneCookie := phoneRes.Result().Cookies()[0]
	if again := f.do(t, lanAPIRequest(http.MethodPost, "/api/session", `{"token":"`+pairTok+`"}`, nil)); again.Code != http.StatusUnauthorized {
		t.Fatalf("second redeem: %d, want 401", again.Code)
	}

	var info struct {
		ActiveSessions int `json:"active_sessions"`
	}
	_ = json.Unmarshal(f.do(t, f.api(http.MethodGet, "/api/devices/info", "")).Body.Bytes(), &info)
	if info.ActiveSessions != 2 {
		t.Fatalf("active_sessions = %d, want 2", info.ActiveSessions)
	}

	if revRes := f.do(t, f.api(http.MethodPost, "/api/sessions/revoke-all", `{}`)); revRes.Code != http.StatusOK {
		t.Fatalf("revoke-all: %d %s", revRes.Code, revRes.Body)
	}
	if got := f.do(t, f.api(http.MethodGet, "/api/session", "")); got.Code != http.StatusUnauthorized {
		t.Errorf("desktop cookie still valid after revoke-all: %d", got.Code)
	}
	if got := f.do(t, lanAPIRequest(http.MethodGet, "/api/session", "", phoneCookie)); got.Code != http.StatusUnauthorized {
		t.Errorf("phone cookie still valid after revoke-all: %d", got.Code)
	}
}
