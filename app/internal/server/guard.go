// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"fmt"
	"net"
	"net/http"
	"net/url"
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

type guardConfig struct {
	port         string
	allowedHosts []string
	publicURL    string
	tls          bool
}

// ParsePublicURL validates a --public-url value and returns its normalized origin, Host header value, and HTTPS flag.
func ParsePublicURL(raw string) (origin, host string, isHTTPS bool, err error) {
	u, err := url.Parse(strings.TrimSpace(raw))
	if err != nil {
		return "", "", false, fmt.Errorf("--public-url %q: %w", raw, err)
	}
	scheme := strings.ToLower(u.Scheme)
	if scheme != "https" && scheme != "http" {
		return "", "", false, fmt.Errorf("--public-url %q: use https:// or http://", raw)
	}
	if u.Host == "" || u.Hostname() == "" || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return "", "", false, fmt.Errorf("--public-url %q: give only scheme and host (no user, query, or fragment)", raw)
	}
	if u.Path != "" && u.Path != "/" {
		return "", "", false, fmt.Errorf("--public-url %q: path prefixes are not supported", raw)
	}
	if !isSafeHostValue(u.Host) {
		return "", "", false, fmt.Errorf("--public-url %q: invalid host", raw)
	}
	host = normalizeHostPort(scheme, u.Hostname(), u.Port())
	return scheme + "://" + host, host, scheme == "https", nil
}

func normalizeHostPort(scheme, hostname, port string) string {
	h := strings.ToLower(hostname)
	if (scheme == "https" && port == "443") || (scheme == "http" && port == "80") {
		port = ""
	}
	if port != "" {
		return net.JoinHostPort(h, port)
	}
	if strings.Contains(h, ":") {
		return "[" + h + "]"
	}
	return h
}

func isSafeHostValue(h string) bool {
	if h == "" || strings.Contains(h, "*") {
		return false
	}
	for i := range len(h) {
		if h[i] <= 0x20 || h[i] == 0x7f || h[i] == '/' || h[i] == '\\' {
			return false
		}
	}
	return true
}

func newGuard(cfg guardConfig) *guard {
	g := &guard{hosts: map[string]bool{}, origins: map[string]bool{}}
	scheme := "http"
	if cfg.tls {
		scheme = "https"
	}
	addHost := func(h string) {
		clean := strings.TrimSpace(strings.ToLower(h))
		clean = strings.TrimPrefix(strings.TrimSuffix(clean, "]"), "[")
		if !isSafeHostValue(clean) {
			return
		}
		hp := net.JoinHostPort(clean, cfg.port)
		g.hosts[hp] = true
		g.origins[scheme+"://"+hp] = true
	}
	addHost("127.0.0.1")
	addHost("localhost")
	for _, h := range cfg.allowedHosts {
		addHost(h)
	}
	if cfg.publicURL != "" {
		if origin, host, _, err := ParsePublicURL(cfg.publicURL); err == nil {
			g.hosts[host] = true
			g.origins[origin] = true
		}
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
	if origin := r.Header.Get("Origin"); origin != "" && !g.origins[strings.ToLower(origin)] {
		return "foreign origin"
	}
	if api {
		return refuseAPI(r)
	}
	return refusePage(r)
}

func refuseAPI(r *http.Request) string {
	if r.Header.Get(apiHeader) != "1" && !isSameOriginDocImage(r) {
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

// isSameOriginDocImage lets the app's own <img> tags load document previews and rendered PDF pages under
// img-src 'self' without loosening CSP: browsers send SameSite=Strict cookies plus Fetch Metadata headers
// (Sec-Fetch-Site: same-origin, Sec-Fetch-Dest: image) that cross-site pages cannot forge.
func isSameOriginDocImage(r *http.Request) bool {
	if !safeMethod(r.Method) {
		return false
	}
	if r.Header.Get("Sec-Fetch-Site") != "same-origin" || r.Header.Get("Sec-Fetch-Dest") != "image" {
		return false
	}
	rest, ok := strings.CutPrefix(r.URL.Path, "/api/documents/")
	if !ok {
		return false
	}
	return isDocImageSubpath(strings.Split(rest, "/"))
}

func isDocImageSubpath(parts []string) bool {
	if len(parts) < 2 || parts[0] == "" {
		return false
	}
	switch len(parts) {
	case 2:
		return parts[1] == "preview"
	case 3:
		return parts[1] == "page" && parts[2] != ""
	case 4:
		return parts[1] == "versions" && parts[2] != "" && parts[3] == "preview"
	default:
		return false
	}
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
