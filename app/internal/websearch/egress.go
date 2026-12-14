// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package websearch runs user-approved web searches and page fetches from tona-app with egress and privacy guards.
package websearch

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"strings"
	"syscall"
	"time"
	"unicode"
)

const (
	// UserAgent identifies tona-app without leaking local system details.
	UserAgent = "tona-app/1.0"
	// maxRedirects caps redirect chains so every hop is re-checked and loops stop quickly.
	maxRedirects = 5
)

var (
	// ErrBlockedURL is returned when a URL uses a disallowed scheme, port, credentials, or syntax.
	ErrBlockedURL = errors.New("websearch: blocked URL")
	// ErrPrivateIP is returned when a destination resolves to a non-public IP address.
	ErrPrivateIP = errors.New("websearch: destination IP is not public")
	// ErrTooLarge is returned when a fetched response exceeds the configured byte cap.
	ErrTooLarge = errors.New("websearch: response exceeds size limit")
	// ErrTooManyRedirects is returned when a fetch exceeds maxRedirects hops.
	ErrTooManyRedirects = errors.New("websearch: too many redirects")
)

// nonPublicV4 lists reserved, documentation, CGNAT, and broadcast IPv4 ranges outside netip's built-in helpers.
var nonPublicV4 = mustPrefixes(
	"0.0.0.0/8",
	"100.64.0.0/10",
	"192.0.0.0/24",
	"192.0.2.0/24",
	"198.18.0.0/15",
	"198.51.100.0/24",
	"203.0.113.0/24",
	"240.0.0.0/4",
	"255.255.255.255/32",
)

// globalUnicastV6 is the IANA IPv6 Global Unicast allocation (RFC 4291).
var globalUnicastV6 = netip.MustParsePrefix("2000::/3")

// nonPublicV6 lists IANA non-globally-reachable and transition IPv6 ranges (RFC 6890, RFC 8190, RFC 9637).
var nonPublicV6 = mustPrefixes(
	"::ffff:0:0:0/96", // RFC 2765 IPv4-translated (SIIT)
	"64:ff9b::/96",    // RFC 6052 NAT64 well-known prefix
	"64:ff9b:1::/48",  // RFC 8215 NAT64 local-use prefix
	"100::/64",        // RFC 6666 discard-only
	"2001::/23",       // RFC 2928 IETF protocol assignments (Teredo, benchmarking, ORCHID, ORCHIDv2)
	"2001:db8::/32",   // RFC 3849 documentation
	"2002::/16",       // RFC 3056 6to4 (embeds IPv4 addresses)
	"3fff::/20",       // RFC 9637 documentation
	"fc00::/7",        // RFC 4193 unique local
	"fec0::/10",       // RFC 3879 site-local (deprecated)
)

func mustPrefixes(cidrs ...string) []netip.Prefix {
	out := make([]netip.Prefix, len(cidrs))
	for i, s := range cidrs {
		out[i] = netip.MustParsePrefix(s)
	}
	return out
}

// ValidateURL checks that raw is a clean http or https URL with no credentials, no control characters, and only
// standard web ports (80 for http, 443 for https). Fragments are removed so canonical URL matching is consistent.
func ValidateURL(raw string) (*url.URL, error) {
	return validateURL(raw, false)
}

func validateURL(raw string, allowLocal bool) (*url.URL, error) {
	s := strings.TrimSpace(raw)
	if s == "" || len(s) > 2048 || hasControlRune(s) {
		return nil, fmt.Errorf("%w: invalid URL", ErrBlockedURL)
	}
	u, err := url.Parse(s)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrBlockedURL, err)
	}
	u.Scheme = strings.ToLower(u.Scheme)
	if u.Scheme != "https" && u.Scheme != "http" {
		return nil, fmt.Errorf("%w: scheme %q not allowed", ErrBlockedURL, u.Scheme)
	}
	if u.User != nil {
		return nil, fmt.Errorf("%w: credentials not allowed", ErrBlockedURL)
	}
	if err := checkURLHost(u, allowLocal); err != nil {
		return nil, err
	}
	u.Fragment = ""
	return u, nil
}

func hasControlRune(s string) bool {
	for _, r := range s {
		if unicode.IsControl(r) {
			return true
		}
	}
	return false
}

func checkURLHost(u *url.URL, allowLocal bool) error {
	host := u.Hostname()
	if host == "" || strings.ContainsAny(host, " \t") {
		return fmt.Errorf("%w: missing host", ErrBlockedURL)
	}
	if allowLocal {
		return nil
	}
	if err := checkPort(u.Scheme, u.Port()); err != nil {
		return err
	}
	if ip, err := netip.ParseAddr(host); err == nil && !IsPublicIP(ip) {
		return fmt.Errorf("%w: %s", ErrPrivateIP, host)
	}
	if strings.EqualFold(host, "localhost") || strings.HasSuffix(strings.ToLower(host), ".localhost") {
		return fmt.Errorf("%w: localhost", ErrPrivateIP)
	}
	return nil
}

func checkPort(scheme, port string) error {
	if port == "" {
		return nil
	}
	if scheme == "https" && port == "443" {
		return nil
	}
	if scheme == "http" && port == "80" {
		return nil
	}
	return fmt.Errorf("%w: port %s not allowed for %s", ErrBlockedURL, port, scheme)
}

// IsPublicIP reports whether addr is a globally routable unicast IP address.
func IsPublicIP(addr netip.Addr) bool {
	ip := addr.Unmap()
	if !ip.IsValid() {
		return false
	}
	if ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast() ||
		ip.IsLinkLocalMulticast() || ip.IsMulticast() || ip.IsInterfaceLocalMulticast() ||
		ip.IsUnspecified() {
		return false
	}
	if ip.Is4() {
		for _, p := range nonPublicV4 {
			if p.Contains(ip) {
				return false
			}
		}
		return true
	}
	if !globalUnicastV6.Contains(ip) {
		return false
	}
	for _, p := range nonPublicV6 {
		if p.Contains(ip) {
			return false
		}
	}
	return true
}

// checkConnectAddr runs at socket connect time inside net.Dialer.Control to close DNS rebinding and SSRF windows.
func checkConnectAddr(_, address string, _ syscall.RawConn) error {
	ap, err := netip.ParseAddrPort(address)
	if err != nil {
		return fmt.Errorf("%w: %v", ErrPrivateIP, err)
	}
	if !IsPublicIP(ap.Addr()) {
		return fmt.Errorf("%w: %s", ErrPrivateIP, ap.Addr())
	}
	return nil
}

// NewSafeClient returns an HTTP client that checks every resolved IP at connect time, validates every redirect hop,
// sends no cookies, and enforces timeouts.
func NewSafeClient(timeout time.Duration) *http.Client {
	if timeout <= 0 {
		timeout = 20 * time.Second
	}
	dialer := &net.Dialer{
		Timeout:   10 * time.Second,
		KeepAlive: 30 * time.Second,
		Control:   checkConnectAddr,
	}
	transport := &http.Transport{
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			return dialer.DialContext(ctx, network, addr)
		},
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          8,
		IdleConnTimeout:       30 * time.Second,
		TLSHandshakeTimeout:   10 * time.Second,
		ResponseHeaderTimeout: 15 * time.Second,
		Proxy:                 nil, // direct egress checks apply to the actual destination IP
	}
	return &http.Client{
		Transport:     transport,
		Timeout:       timeout,
		Jar:           nil,
		CheckRedirect: safeRedirect(false),
	}
}

func safeRedirect(allowLocal bool) func(req *http.Request, via []*http.Request) error {
	return func(req *http.Request, via []*http.Request) error {
		if len(via) >= maxRedirects {
			return ErrTooManyRedirects
		}
		if _, err := validateURL(req.URL.String(), allowLocal); err != nil {
			return err
		}
		if len(via) > 0 && via[len(via)-1].URL.Scheme == "https" && req.URL.Scheme == "http" {
			return fmt.Errorf("%w: https downgrade to http", ErrBlockedURL)
		}
		req.Header.Del("Authorization")
		req.Header.Del("Cookie")
		req.Header.Set("User-Agent", UserAgent)
		req.Header.Set("Accept-Encoding", "identity")
		return nil
	}
}
