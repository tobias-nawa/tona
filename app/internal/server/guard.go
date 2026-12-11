// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net"
	"net/http"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/httpx"
)

// CSP of every response. Re-exported from httpx so callers keep one canonical policy.
const CSP = httpx.CSP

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
	return httpx.ParsePublicURL(raw)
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
		if !httpx.IsSafeHostValue(clean) {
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
		if origin, host, _, err := httpx.ParsePublicURL(cfg.publicURL); err == nil {
			g.hosts[host] = true
			g.origins[origin] = true
		}
	}
	return g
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
		isAPI := strings.HasPrefix(r.URL.Path, "/api/")
		if reason := g.refuse(r, isAPI); reason != "" {
			w.Header().Set("Cache-Control", "no-store")
			http.Error(w, reason, http.StatusForbidden)
			return
		}
		next.ServeHTTP(w, r)
	})
}

// refuse returns why a request from a browser is not from this app, or "".
func (g *guard) refuse(r *http.Request, isAPI bool) string {
	if origin := r.Header.Get("Origin"); origin != "" && !g.origins[strings.ToLower(origin)] {
		return "foreign origin"
	}
	if isAPI {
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
	if r.Header.Get("Origin") == "" && !httpx.SafeMethod(r.Method) {
		return "missing origin"
	}
	return ""
}

// isSameOriginDocImage lets the app's own <img> tags load document previews and rendered PDF pages under
// img-src 'self' without loosening CSP: browsers send SameSite=Strict cookies plus Fetch Metadata headers
// (Sec-Fetch-Site: same-origin, Sec-Fetch-Dest: image) that cross-site pages cannot forge.
func isSameOriginDocImage(r *http.Request) bool {
	if !httpx.SafeMethod(r.Method) {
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
	if !httpx.SafeMethod(r.Method) {
		return "method not allowed"
	}
	return ""
}
