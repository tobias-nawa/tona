// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
	"strings"
)

// CSP of every response. No inline script or style, nothing from another origin, no images except the app's own,
// and Trusted Types so that no code path can turn a string into HTML.
const CSP = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; " +
	"connect-src 'self'; media-src 'self'; object-src 'none'; frame-src 'none'; worker-src 'none'; " +
	"base-uri 'none'; form-action 'none'; frame-ancestors 'none'; " +
	"require-trusted-types-for 'script'; trusted-types 'none'"

// apiHeader must be on every /api/ request. A cross-origin page cannot send it without a CORS preflight, which this
// server never answers.
const apiHeader = "X-Tona-App"

// guard holds what the checks compare against.
type guard struct {
	hosts   map[string]bool // Host header values that name this server
	origins map[string]bool // Origin values of its own pages
}

func newGuard(port string) *guard {
	g := &guard{hosts: map[string]bool{}, origins: map[string]bool{}}
	for _, h := range []string{"127.0.0.1", "localhost"} {
		g.hosts[h+":"+port] = true
		g.origins["http://"+h+":"+port] = true
	}
	return g
}

// headers sets the security headers on every response, before any check can answer.
func headers(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h := w.Header()
		h.Set("Content-Security-Policy", CSP)
		h.Set("X-Content-Type-Options", "nosniff")
		h.Set("X-Frame-Options", "DENY")
		h.Set("Referrer-Policy", "no-referrer")
		h.Set("Cross-Origin-Opener-Policy", "same-origin")
		h.Set("Cross-Origin-Resource-Policy", "same-origin")
		h.Set("Permissions-Policy", "camera=(), microphone=(self), geolocation=(), usb=(), serial=(), hid=()")
		h.Set("Cache-Control", cacheControl(r))
		next.ServeHTTP(w, r)
	})
}

// cacheControl keeps "/" and "/api/*" uncached while letting the browser cache immutable embedded assets.
func cacheControl(r *http.Request) string {
	if safeMethod(r.Method) && isCacheableAsset(r.URL.Path) {
		return "public, max-age=3600"
	}
	return "no-store"
}

func isCacheableAsset(path string) bool {
	if strings.HasPrefix(path, "/fonts/") || strings.HasPrefix(path, "/js/") {
		return !strings.HasSuffix(path, "/")
	}
	if strings.Count(path, "/") == 1 {
		return strings.HasSuffix(path, ".css") || strings.HasSuffix(path, ".svg")
	}
	return false
}

// check is the middleware in front of every route: the Host check stops DNS rebinding, the Origin and Fetch
// Metadata checks stop other sites, including other servers on 127.0.0.1, which count as same-site.
func (g *guard) check(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !g.hosts[strings.ToLower(r.Host)] {
			w.Header().Set("Cache-Control", "no-store")
			http.Error(w, "unknown host", http.StatusForbidden)
			return
		}
		api := strings.HasPrefix(r.URL.Path, "/api/")
		if reason := g.refuse(r, api); reason != "" {
			w.Header().Set("Cache-Control", "no-store")
			http.Error(w, reason, http.StatusForbidden)
			return
		}
		next.ServeHTTP(w, r)
	})
}

// refuse returns why a request from a browser is not from this app, or "".
func (g *guard) refuse(r *http.Request, api bool) string {
	if origin := r.Header.Get("Origin"); origin != "" && !g.origins[origin] {
		return "foreign origin"
	}
	if api {
		return refuseAPI(r)
	}
	return refusePage(r)
}

func refuseAPI(r *http.Request) string {
	if r.Header.Get(apiHeader) != "1" {
		return "missing " + apiHeader + " header"
	}
	if site := r.Header.Get("Sec-Fetch-Site"); site != "" && site != "same-origin" {
		return "cross-site request"
	}
	if r.Header.Get("Origin") == "" && !safeMethod(r.Method) {
		return "missing origin"
	}
	return ""
}

// refusePage: another site may link to the app (a navigation), but may not load its scripts or styles.
func refusePage(r *http.Request) string {
	site := r.Header.Get("Sec-Fetch-Site")
	navigation := r.Header.Get("Sec-Fetch-Mode") == "navigate" && r.Header.Get("Sec-Fetch-Dest") == "document"
	if site != "" && site != "same-origin" && site != "none" && !navigation {
		return "cross-site request"
	}
	if !safeMethod(r.Method) {
		return "method not allowed"
	}
	return ""
}

func safeMethod(m string) bool { return m == http.MethodGet || m == http.MethodHead }
