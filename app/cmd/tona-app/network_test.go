// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"bytes"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/mdns"
	"github.com/tobias-nawa/tona/app/internal/server"
)

func TestResolveNetPlanDefaultsAndLAN(t *testing.T) {
	fakeIPs := func() []string { return []string{"192.168.1.50", "10.0.0.5"} }
	fakeHost := func() (string, error) { return "workstation", nil }

	p, err := resolveNetPlan(options{port: "8667"}, fakeIPs, fakeHost)
	if err != nil {
		t.Fatal(err)
	}
	if p.listenAddr != "127.0.0.1:8667" || p.lanEnabled || p.tlsEnabled {
		t.Fatalf("default bind = %+v", p)
	}
	if p.baseURL != "http://127.0.0.1:8667" || len(p.allowedHosts) != 0 {
		t.Fatalf("default base/hosts = %+v", p)
	}

	p, err = resolveNetPlan(options{port: "8667", lan: true}, fakeIPs, fakeHost)
	if err != nil {
		t.Fatal(err)
	}
	if p.listenAddr != "0.0.0.0:8667" || !p.lanEnabled || p.baseURL != "http://192.168.1.50:8667" {
		t.Fatalf("--lan plan = %+v", p)
	}
	for _, want := range []string{"192.168.1.50", "10.0.0.5", "workstation", "workstation.local", "tona-workstation.local"} {
		if !slices.Contains(p.allowedHosts, want) {
			t.Errorf("--lan allowedHosts %v missing %q", p.allowedHosts, want)
		}
	}
}

func TestResolveNetPlanAllowedHostsMatchesMDNSTarget(t *testing.T) {
	fakeIPs := func() []string { return []string{"192.168.1.50"} }
	cases := []struct {
		name string
		opts options
		host string
	}{
		{"lan-dotted-host", options{port: "8667", lan: true}, "Studio-PC.home.arpa"},
		{"lan-spaced-host", options{port: "8667", lan: true}, "My MacBook Pro"},
		{"explicit-lan-ip", options{port: "8667", host: "192.168.1.50"}, "Studio-PC.home.arpa"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p, err := resolveNetPlan(tc.opts, fakeIPs, func() (string, error) { return tc.host, nil })
			if err != nil {
				t.Fatal(err)
			}
			wantMDNS := mdns.TargetHostname(tc.host)
			if !slices.Contains(p.allowedHosts, wantMDNS) {
				t.Fatalf("allowedHosts %v missing mDNS SRV target %q", p.allowedHosts, wantMDNS)
			}
			resp, err := mdns.NewResponder(mdns.Config{
				Host: p.mdnsRawHost,
				Port: 8667,
				IPs:  []net.IP{net.ParseIP("192.168.1.50")},
			})
			if err != nil {
				t.Fatal(err)
			}
			if got := strings.TrimSuffix(resp.HostFQDN(), "."); got != wantMDNS {
				t.Fatalf("responder HostFQDN = %q; want %q", got, wantMDNS)
			}
		})
	}
}

func TestResolveNetPlanHostAndPublicURL(t *testing.T) {
	fakeIPs := func() []string { return []string{"192.168.1.50"} }
	fakeHost := func() (string, error) { return "workstation", nil }

	p, err := resolveNetPlan(options{port: "8667", host: "192.168.1.50"}, fakeIPs, fakeHost)
	if err != nil {
		t.Fatal(err)
	}
	if p.listenAddr != "192.168.1.50:8667" || !p.lanEnabled || p.baseURL != "http://192.168.1.50:8667" || p.localURL != "http://192.168.1.50:8667" {
		t.Fatalf("--host plan = %+v", p)
	}

	p, err = resolveNetPlan(options{port: "8667", publicURL: "https://tona.tail12345.ts.net/"}, fakeIPs, fakeHost)
	if err != nil {
		t.Fatal(err)
	}
	if p.listenAddr != "127.0.0.1:8667" || p.lanEnabled {
		t.Fatalf("--public-url bind = %+v", p)
	}
	if p.publicOrigin != "https://tona.tail12345.ts.net" || p.baseURL != "https://tona.tail12345.ts.net" {
		t.Fatalf("--public-url origin/base = %+v", p)
	}
}

func TestResolveNetPlanHostLocalURL(t *testing.T) {
	fakeIPs := func() []string { return []string{"192.168.1.50"} }
	fakeHost := func() (string, error) { return "workstation", nil }

	cases := []struct {
		name         string
		opts         options
		wantNet      string
		wantAddr     string
		wantLocalURL string
		wantBaseURL  string
		wantLAN      bool
		wantHost     string
	}{
		{
			name: "ipv6-loopback", opts: options{port: "8667", host: "::1"},
			wantNet: "tcp6", wantAddr: "[::1]:8667", wantLocalURL: "http://[::1]:8667", wantBaseURL: "http://[::1]:8667",
			wantHost: "::1",
		},
		{
			name: "ipv4-alt-loopback", opts: options{port: "8667", host: "127.0.0.2"},
			wantNet: "tcp4", wantAddr: "127.0.0.2:8667", wantLocalURL: "http://127.0.0.2:8667", wantBaseURL: "http://127.0.0.2:8667",
			wantHost: "127.0.0.2",
		},
		{
			name: "explicit-lan-ip", opts: options{port: "8667", host: "192.168.1.50"},
			wantNet: "tcp4", wantAddr: "192.168.1.50:8667", wantLocalURL: "http://192.168.1.50:8667", wantBaseURL: "http://192.168.1.50:8667",
			wantLAN: true, wantHost: "192.168.1.50",
		},
		{
			name: "explicit-lan-ip-tls", opts: options{port: "8667", host: "192.168.1.50", tlsCert: "c.pem", tlsKey: "k.pem"},
			wantNet: "tcp4", wantAddr: "192.168.1.50:8667", wantLocalURL: "https://192.168.1.50:8667", wantBaseURL: "https://192.168.1.50:8667",
			wantLAN: true, wantHost: "192.168.1.50",
		},
		{
			name: "wildcard-ipv4", opts: options{port: "8667", host: "0.0.0.0"},
			wantNet: "tcp4", wantAddr: "0.0.0.0:8667", wantLocalURL: "http://127.0.0.1:8667", wantBaseURL: "http://192.168.1.50:8667",
			wantLAN: true,
		},
		{
			name: "wildcard-ipv6", opts: options{port: "8667", host: "::"},
			wantNet: "tcp", wantAddr: "[::]:8667", wantLocalURL: "http://127.0.0.1:8667", wantBaseURL: "http://192.168.1.50:8667",
			wantLAN: true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p, err := resolveNetPlan(tc.opts, fakeIPs, fakeHost)
			if err != nil {
				t.Fatal(err)
			}
			if p.listenNet != tc.wantNet || p.listenAddr != tc.wantAddr || p.localURL != tc.wantLocalURL || p.baseURL != tc.wantBaseURL || p.lanEnabled != tc.wantLAN {
				t.Fatalf("got %+v; want net=%s addr=%s localURL=%s baseURL=%s lan=%v",
					p, tc.wantNet, tc.wantAddr, tc.wantLocalURL, tc.wantBaseURL, tc.wantLAN)
			}
			if tc.wantHost != "" && !slices.Contains(p.allowedHosts, tc.wantHost) {
				t.Fatalf("allowedHosts %v missing %q", p.allowedHosts, tc.wantHost)
			}
		})
	}

	// Verify announceServer prints the bound host in the Sign in URL rather than 127.0.0.1.
	for _, host := range []string{"::1", "192.168.1.50"} {
		p, err := resolveNetPlan(options{port: "8667", host: host}, fakeIPs, fakeHost)
		if err != nil {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		announceServer(&buf, false, options{port: "8667", engineURL: "http://127.0.0.1:8662", printURL: true}, p, "tok123", server.NewPairStore())
		wantLine := "Sign in: " + p.localURL + "/#token=tok123"
		if !strings.Contains(buf.String(), wantLine) {
			t.Fatalf("--host %s announceServer output missing %q:\n%s", host, wantLine, buf.String())
		}
	}
}

func TestResolveNetPlanRejectsBadFlags(t *testing.T) {
	noIPs := func() []string { return nil }
	noHost := func() (string, error) { return "", nil }
	bad := []options{
		{port: "8667", tlsCert: "cert.pem"},
		{port: "8667", tlsKey: "key.pem"},
		{port: "8667", host: "*"},
		{port: "8667", host: "example.com"},
		{port: "8667", lan: true, host: "192.168.1.50"},
		{port: "8667", publicURL: "https://*.example"},
		{port: "8667", publicURL: "ftp://tona.example"},
	}
	for _, o := range bad {
		if _, err := resolveNetPlan(o, noIPs, noHost); err == nil {
			t.Errorf("resolveNetPlan(%+v) unexpectedly succeeded", o)
		}
	}
}

func TestAnnounceServerHeadlessPrintsPairingQR(t *testing.T) {
	pairs := server.NewPairStore()
	plan := netPlan{
		listenAddr: "0.0.0.0:8667",
		lanEnabled: true,
		baseURL:    "http://192.168.1.50:8667",
		localURL:   "http://127.0.0.1:8667",
	}
	var buf bytes.Buffer
	o := options{port: "8667", engineURL: "http://127.0.0.1:8662", serverOnly: true, lan: true}
	announceServer(&buf, true, o, plan, strings.Repeat("ab", 32), pairs)
	out := buf.String()
	if !strings.Contains(out, "Sign in: http://192.168.1.50:8667/#token=") {
		t.Fatalf("missing pairing URL in output:\n%s", out)
	}
	for _, ch := range []string{"▀", "▄", "█", " "} {
		if !strings.Contains(out, ch) {
			t.Errorf("missing QR half-block %q in output", ch)
		}
	}
	// Extract pairing token and confirm it redeems once from PairStore.
	for _, line := range strings.Split(out, "\n") {
		if strings.HasPrefix(line, "Sign in: ") {
			tok := strings.SplitN(line, "#token=", 2)[1]
			if !pairs.Redeem(tok) {
				t.Fatalf("printed pairing token failed Redeem")
			}
			if pairs.Redeem(tok) {
				t.Fatalf("printed pairing token redeemed twice")
			}
		}
	}
	// Non-tty without --print-url keeps token out of service logs.
	buf.Reset()
	announceServer(&buf, false, o, plan, strings.Repeat("ab", 32), pairs)
	if strings.Contains(buf.String(), "#token=") {
		t.Fatalf("service log leaked token:\n%s", buf.String())
	}
}

func TestListenAppNativeTLS(t *testing.T) {
	dir := t.TempDir()
	certPath, keyPath := writeSelfSignedCert(t, dir)
	plan := netPlan{listenNet: "tcp4", listenAddr: "127.0.0.1:0", tlsEnabled: true}
	ln, err := listenApp(plan, options{port: "0", tlsCert: certPath, tlsKey: keyPath})
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("ok"))
	})}
	go func() { _ = srv.Serve(ln) }()
	defer srv.Close()

	cl := &http.Client{Transport: &http.Transport{TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}} //nolint:gosec
	resp, err := cl.Get("https://" + ln.Addr().String() + "/")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK || resp.TLS == nil || resp.TLS.Version < tls.VersionTLS12 {
		t.Fatalf("TLS response status=%d tls=%+v", resp.StatusCode, resp.TLS)
	}
}

func writeSelfSignedCert(t *testing.T, dir string) (string, string) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		Subject:      pkix.Name{CommonName: "127.0.0.1"},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		IPAddresses:  []net.IP{net.ParseIP("127.0.0.1")},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatal(err)
	}
	certPath := filepath.Join(dir, "cert.pem")
	keyPath := filepath.Join(dir, "key.pem")
	if err := os.WriteFile(certPath, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o600); err != nil {
		t.Fatal(err)
	}
	keyDER, err := x509.MarshalECPrivateKey(key)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(keyPath, pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER}), 0o600); err != nil {
		t.Fatal(err)
	}
	return certPath, keyPath
}

// `tona app url` prints the link and nothing else by default: a script that captures its output and its errors must not
// find a note in either. The note on what the link opens comes with --verbose, on stdout.
func TestWriteURLNoteOnlyWithVerbose(t *testing.T) {
	o := options{port: "0", tokenFile: filepath.Join(t.TempDir(), "app-token")}
	var plain, verbose strings.Builder
	if err := writeURL(&plain, o); err != nil {
		t.Fatal(err)
	}
	o.verbose = true
	if err := writeURL(&verbose, o); err != nil {
		t.Fatal(err)
	}
	if strings.Count(plain.String(), "\n") != 1 || strings.Contains(plain.String(), "Note:") {
		t.Errorf("plain output = %q, want the link only", plain.String())
	}
	if !strings.HasPrefix(verbose.String(), plain.String()) || !strings.Contains(verbose.String(), "Note: this link holds") {
		t.Errorf("verbose output = %q, want the link, then the note", verbose.String())
	}
}
