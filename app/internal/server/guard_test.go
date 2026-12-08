// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
	"strings"
	"testing"
)

func TestHostCheckStopsDNSRebinding(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	for _, host := range []string{"attacker.example:8667", "127.0.0.1:9999", "127.0.0.1", "0.0.0.0:8667", "[::1]:8667", ""} {
		for _, path := range []string{"/", "/js/main.js", "/api/chats"} {
			req := f.api(http.MethodGet, path, "")
			req.Host = host
			if res := f.do(t, req); res.Code != http.StatusForbidden {
				t.Errorf("Host %q %s: %d, want 403", host, path, res.Code)
			}
		}
	}
	req := f.api(http.MethodGet, "/api/chats", "")
	req.Host = "LOCALHOST:8667"
	if res := f.do(t, req); res.Code != http.StatusOK {
		t.Errorf("Host localhost:8667 in capitals: %d, want 200", res.Code)
	}
}

func TestOriginAndFetchMetadata(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	cases := []struct {
		name   string
		change func(*http.Request)
	}{
		{"other site", func(r *http.Request) { r.Header.Set("Origin", "https://attacker.example") }},
		{"other local port", func(r *http.Request) { r.Header.Set("Origin", "http://127.0.0.1:8662") }},
		{"null origin", func(r *http.Request) { r.Header.Set("Origin", "null") }},
		{"no origin on a write", func(r *http.Request) { r.Header.Del("Origin") }},
		{"same-site, other port", func(r *http.Request) { r.Header.Set("Sec-Fetch-Site", "same-site") }},
		{"cross-site", func(r *http.Request) { r.Header.Set("Sec-Fetch-Site", "cross-site") }},
		{"no app header", func(r *http.Request) { r.Header.Del("X-Tona-App") }},
	}
	for _, c := range cases {
		req := f.api(http.MethodPost, "/api/chats", `{"title":"x"}`)
		c.change(req)
		if res := f.do(t, req); res.Code != http.StatusForbidden {
			t.Errorf("%s: %d, want 403", c.name, res.Code)
		}
	}
	if n := len(f.store.List()); n != 0 {
		t.Errorf("%d chats created by refused requests", n)
	}
	if res := f.do(t, f.api(http.MethodPost, "/api/chats", `{"title":"x"}`)); res.Code != http.StatusCreated {
		t.Errorf("own page: %d %s", res.Code, res.Body)
	}
}

func TestStaticFilesRefuseCrossSiteLoads(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	req := f.api(http.MethodGet, "/js/main.js", "")
	req.Header.Set("Sec-Fetch-Site", "cross-site")
	req.Header.Set("Sec-Fetch-Mode", "no-cors")
	req.Header.Set("Sec-Fetch-Dest", "script")
	if res := f.do(t, req); res.Code != http.StatusForbidden {
		t.Errorf("cross-site script load: %d", res.Code)
	}
	nav := f.api(http.MethodGet, "/", "")
	nav.Header.Set("Sec-Fetch-Site", "cross-site")
	nav.Header.Set("Sec-Fetch-Mode", "navigate")
	nav.Header.Set("Sec-Fetch-Dest", "document")
	if res := f.do(t, nav); res.Code != http.StatusOK {
		t.Errorf("link from another site: %d", res.Code)
	}
	if res := f.do(t, f.api(http.MethodGet, "/js/", "")); res.Code != http.StatusNotFound {
		t.Errorf("folder listing: %d", res.Code)
	}
}

func TestSecurityHeadersOnEveryAnswer(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	refused := f.api(http.MethodGet, "/", "")
	refused.Host = "attacker.example:8667"
	for _, req := range []*http.Request{f.api(http.MethodGet, "/", ""), f.api(http.MethodGet, "/api/chats", ""), refused} {
		res := f.do(t, req)
		h := res.Header()
		csp := h.Get("Content-Security-Policy")
		for _, want := range []string{"default-src 'self'", "script-src 'self'", "img-src 'self'", "object-src 'none'",
			"frame-ancestors 'none'", "require-trusted-types-for 'script'"} {
			if !strings.Contains(csp, want) {
				t.Errorf("%s: CSP %q lacks %q", req.URL.Path, csp, want)
			}
		}
		if strings.Contains(csp, "unsafe-inline") || strings.Contains(csp, "unsafe-eval") || strings.Contains(csp, "http") {
			t.Errorf("CSP allows inline code or another origin: %q", csp)
		}
		for k, v := range map[string]string{"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
			"Referrer-Policy": "no-referrer", "Cache-Control": "no-store"} {
			if h.Get(k) != v {
				t.Errorf("%s: %s = %q, want %q", req.URL.Path, k, h.Get(k), v)
			}
		}
	}
}

func TestStaticAssetCacheControlHeaders(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	for _, p := range []string{"/app.css", "/js/main.js", "/fonts/a.ttf"} {
		res := f.do(t, f.api(http.MethodGet, p, ""))
		if res.Code != http.StatusOK || res.Header().Get("Cache-Control") != "public, max-age=3600" {
			t.Errorf("GET %s code=%d Cache-Control = %q, want 200 public, max-age=3600", p, res.Code, res.Header().Get("Cache-Control"))
		}
	}
	for _, p := range []string{"/", "/index.html", "/api/chats"} {
		res := f.do(t, f.api(http.MethodGet, p, ""))
		if got := res.Header().Get("Cache-Control"); got != "no-store" {
			t.Errorf("GET %s Cache-Control = %q, want no-store", p, got)
		}
	}
	refusedAsset := f.api(http.MethodGet, "/app.css", "")
	refusedAsset.Host = "attacker.example:8667"
	res := f.do(t, refusedAsset)
	if res.Code != http.StatusForbidden || res.Header().Get("Cache-Control") != "no-store" {
		t.Errorf("refused asset: code=%d cache-control=%q", res.Code, res.Header().Get("Cache-Control"))
	}
}

func TestTokenAndCookie(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	c := f.cookie
	if !c.HttpOnly || c.SameSite != http.SameSiteStrictMode || c.Path != "/" {
		t.Errorf("cookie flags: %+v", c)
	}
	if strings.Contains(c.Value, testToken) || len(c.Value) != 64 {
		t.Errorf("cookie carries the token or no 256-bit id: %q", c.Value)
	}
	bad := f.api(http.MethodPost, "/api/session", `{"token":"`+strings.Repeat("0", 64)+`"}`)
	if res := f.do(t, bad); res.Code != http.StatusUnauthorized || len(res.Result().Cookies()) != 0 {
		t.Errorf("wrong token: %d, cookies %v", res.Code, res.Result().Cookies())
	}
	anon := f.api(http.MethodGet, "/api/chats", "")
	anon.Header.Del("Cookie")
	if res := f.do(t, anon); res.Code != http.StatusUnauthorized {
		t.Errorf("no session: %d", res.Code)
	}
	forged := f.api(http.MethodGet, "/api/chats", "")
	forged.Header.Del("Cookie")
	forged.AddCookie(&http.Cookie{Name: c.Name, Value: testToken})
	if res := f.do(t, forged); res.Code != http.StatusUnauthorized {
		t.Errorf("token as cookie: %d", res.Code)
	}
	if res := f.do(t, f.api(http.MethodDelete, "/api/session", "")); res.Code != http.StatusNoContent {
		t.Errorf("sign out: %d", res.Code)
	}
	if res := f.do(t, f.api(http.MethodGet, "/api/chats", "")); res.Code != http.StatusUnauthorized {
		t.Errorf("after sign out: %d", res.Code)
	}
}

func TestJSONOnly(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	req := f.api(http.MethodPost, "/api/chats", `{"title":"x"}`)
	req.Header.Set("Content-Type", "text/plain")
	if res := f.do(t, req); res.Code != http.StatusUnsupportedMediaType {
		t.Errorf("text/plain body: %d", res.Code)
	}
	for _, body := range []string{`{"title":"x","extra":1}`, `{"title":"x"}{"title":"y"}`, `[1]`} {
		if res := f.do(t, f.api(http.MethodPost, "/api/chats", body)); res.Code != http.StatusBadRequest {
			t.Errorf("body %s: %d", body, res.Code)
		}
	}
}
