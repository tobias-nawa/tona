// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package httpx

import (
	"fmt"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// CSP is the strict Content-Security-Policy applied to every response:
// no inline script or style, same-origin resources only, and Trusted Types enforcement.
const CSP = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; " +
	"connect-src 'self'; media-src 'self'; object-src 'none'; frame-src 'none'; worker-src 'none'; " +
	"base-uri 'none'; form-action 'none'; frame-ancestors 'none'; " +
	"require-trusted-types-for 'script'; trusted-types 'none'"

// NewLocalServer wraps h in an http.Server configured with safe local timeouts.
// WriteTimeout is intentionally unset so streaming responses can run without truncation.
func NewLocalServer(h http.Handler) *http.Server {
	return &http.Server{
		Handler:           h,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       2 * time.Minute,
		MaxHeaderBytes:    32 << 10,
	}
}

// SecurityHeaders applies standard security and caching headers to every response before downstream checks run.
func SecurityHeaders(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h := w.Header()
		h.Set("Content-Security-Policy", CSP)
		h.Set("X-Content-Type-Options", "nosniff")
		h.Set("X-Frame-Options", "DENY")
		h.Set("Referrer-Policy", "no-referrer")
		h.Set("Cross-Origin-Opener-Policy", "same-origin")
		h.Set("Cross-Origin-Resource-Policy", "same-origin")
		h.Set("Permissions-Policy", "camera=(), microphone=(self), geolocation=(), usb=(), serial=(), hid=()")
		h.Set("Cache-Control", CacheControl(r))
		next.ServeHTTP(w, r)
	})
}

// SafeMethod reports whether an HTTP method is read-only (GET or HEAD).
func SafeMethod(method string) bool {
	return method == http.MethodGet || method == http.MethodHead
}

// CacheControl keeps "/" and "/api/*" uncached while letting browsers cache immutable embedded assets.
func CacheControl(r *http.Request) string {
	if SafeMethod(r.Method) && isCacheableAsset(r.URL.Path) {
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
	if !IsSafeHostValue(u.Host) {
		return "", "", false, fmt.Errorf("--public-url %q: invalid host", raw)
	}
	host = NormalizeHostPort(scheme, u.Hostname(), u.Port())
	return scheme + "://" + host, host, scheme == "https", nil
}

// NormalizeHostPort lowercases hostname, strips default scheme ports (80/443), and brackets IPv6 literals.
func NormalizeHostPort(scheme, hostname, port string) string {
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

// IsSafeHostValue rejects empty strings, wildcards, control characters, spaces, and path separators.
func IsSafeHostValue(h string) bool {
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

// CrossOriginProtection returns Go's standard cross-origin write guard with publicURL registered if valid.
func CrossOriginProtection(publicURL string) *http.CrossOriginProtection {
	cop := http.NewCrossOriginProtection()
	if publicURL != "" {
		if origin, _, _, err := ParsePublicURL(publicURL); err == nil {
			_ = cop.AddTrustedOrigin(origin)
		}
	}
	return cop
}
