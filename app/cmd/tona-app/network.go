// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"crypto/tls"
	"fmt"
	"io"
	"log"
	"net"
	"os"
	"sort"
	"strconv"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/mdns"
	"github.com/tobias-nawa/tona/app/internal/qr"
	"github.com/tobias-nawa/tona/app/internal/server"
)

type netPlan struct {
	listenNet    string
	listenAddr   string
	lanEnabled   bool
	tlsEnabled   bool
	publicOrigin string
	baseURL      string
	localURL     string
	allowedHosts []string
	mdnsRawHost  string
	mdnsBoundIP  string
}

func resolveNetPlan(o options, detectIPs func() []string, hostnameFn func() (string, error)) (netPlan, error) {
	if (o.tlsCert == "") != (o.tlsKey == "") {
		return netPlan{}, fmt.Errorf("give both --tls-cert and --tls-key together")
	}
	tlsOn := o.tlsCert != "" && o.tlsKey != ""
	scheme := "http"
	if tlsOn {
		scheme = "https"
	}
	var publicOrigin string
	if o.publicURL != "" {
		orig, _, _, err := server.ParsePublicURL(o.publicURL)
		if err != nil {
			return netPlan{}, err
		}
		publicOrigin = orig
	}
	plan := netPlan{
		listenNet:    "tcp4",
		listenAddr:   "127.0.0.1:" + o.port,
		tlsEnabled:   tlsOn,
		publicOrigin: publicOrigin,
		localURL:     scheme + "://127.0.0.1:" + o.port,
	}
	primaryLAN, err := applyBindPlan(&plan, o, scheme, detectIPs, hostnameFn)
	if err != nil {
		return netPlan{}, err
	}
	switch {
	case plan.publicOrigin != "":
		plan.baseURL = plan.publicOrigin
	case plan.lanEnabled && primaryLAN != "":
		plan.baseURL = scheme + "://" + net.JoinHostPort(primaryLAN, o.port)
	default:
		plan.baseURL = plan.localURL
	}
	return plan, nil
}

func applyBindPlan(plan *netPlan, o options, scheme string, detectIPs func() []string, hostnameFn func() (string, error)) (string, error) {
	if !o.lan && o.host == "" {
		return "", nil
	}
	if o.host == "" {
		plan.listenAddr = "0.0.0.0:" + o.port
		plan.lanEnabled = true
		return populateLANHosts(plan, detectIPs, hostnameFn), nil
	}
	ip := net.ParseIP(strings.TrimSpace(o.host))
	if ip == nil {
		return "", fmt.Errorf("--host %q: give an IP address such as 127.0.0.1 or 192.168.1.50", o.host)
	}
	if o.lan && !ip.IsUnspecified() {
		return "", fmt.Errorf("use either --lan or --host %s, not both", o.host)
	}
	if ip.To4() == nil {
		plan.listenNet = "tcp6"
		if ip.IsUnspecified() {
			// "tcp6" sets IPV6_V6ONLY, which would make every IPv4 URL, the QR link and the mDNS A records
			// unreachable. "tcp" on [::] is dual stack.
			plan.listenNet = "tcp"
			plan.allowedHosts = appendUniqueHost(plan.allowedHosts, "::1")
			for _, h := range detectLANIPv6() {
				plan.allowedHosts = appendUniqueHost(plan.allowedHosts, h)
			}
		}
	}
	plan.listenAddr = net.JoinHostPort(ip.String(), o.port)
	if ip.IsUnspecified() {
		plan.lanEnabled = true
		return populateLANHosts(plan, detectIPs, hostnameFn), nil
	}
	plan.localURL = scheme + "://" + net.JoinHostPort(ip.String(), o.port)
	if ip.IsLoopback() {
		if ip.String() != "127.0.0.1" {
			plan.allowedHosts = append(plan.allowedHosts, ip.String())
		}
		return "", nil
	}
	plan.lanEnabled = true
	plan.mdnsBoundIP = ip.String()
	plan.allowedHosts = appendUniqueHost(plan.allowedHosts, ip.String())
	addMDNSHost(plan, hostnameFn)
	return ip.String(), nil
}

func populateLANHosts(plan *netPlan, detectIPs func() []string, hostnameFn func() (string, error)) string {
	ips := detectIPs()
	for _, ip := range ips {
		plan.allowedHosts = appendUniqueHost(plan.allowedHosts, ip)
	}
	if hostnameFn != nil {
		if hn, err := hostnameFn(); err == nil {
			for _, h := range safeHostnames(hn) {
				plan.allowedHosts = appendUniqueHost(plan.allowedHosts, h)
			}
		}
	}
	addMDNSHost(plan, hostnameFn)
	if len(ips) > 0 {
		return ips[0]
	}
	return ""
}

func addMDNSHost(plan *netPlan, hostnameFn func() (string, error)) {
	var raw string
	if hostnameFn != nil {
		raw, _ = hostnameFn()
	}
	plan.mdnsRawHost = raw
	plan.allowedHosts = appendUniqueHost(plan.allowedHosts, mdns.TargetHostname(raw))
}

func appendUniqueHost(hosts []string, h string) []string {
	if h == "" {
		return hosts
	}
	for _, existing := range hosts {
		if strings.EqualFold(existing, h) {
			return hosts
		}
	}
	return append(hosts, h)
}

func safeHostnames(raw string) []string {
	name := strings.ToLower(strings.TrimSpace(raw))
	if name == "" || name == "localhost" || strings.ContainsAny(name, " \t\r\n*/\\") {
		return nil
	}
	out := []string{name}
	if !strings.Contains(name, ".") {
		out = append(out, name+".local")
	}
	return out
}

// detectLANIPs returns active private IPv4 addresses (RFC 1918, plus CGNAT/Tailscale fallback), primary route first.
func detectLANIPs() []string {
	primary := preferredOutboundIPv4()
	ifaces, err := net.Interfaces()
	if err != nil {
		if primary != "" {
			return []string{primary}
		}
		return nil
	}
	seen := map[string]bool{}
	var rfc1918, otherPrivate []string
	for _, iface := range ifaces {
		if iface.Flags&net.FlagUp == 0 || iface.Flags&net.FlagLoopback != 0 {
			continue
		}
		addrs, err := iface.Addrs()
		if err != nil {
			continue
		}
		for _, addr := range addrs {
			ip := ipv4Of(addr)
			if ip == nil {
				continue
			}
			s := ip.String()
			if seen[s] {
				continue
			}
			if isRFC1918(ip) {
				seen[s] = true
				rfc1918 = append(rfc1918, s)
			} else if isCGNAT(ip) {
				seen[s] = true
				otherPrivate = append(otherPrivate, s)
			}
		}
	}
	sort.Strings(rfc1918)
	sort.Strings(otherPrivate)
	return prioritizePrimaryIP(primary, rfc1918, otherPrivate)
}

func prioritizePrimaryIP(primary string, rfc1918, other []string) []string {
	var out []string
	if primary != "" {
		out = append(out, primary)
	}
	for _, s := range rfc1918 {
		if s != primary {
			out = append(out, s)
		}
	}
	for _, s := range other {
		if s != primary {
			out = append(out, s)
		}
	}
	return out
}

func preferredOutboundIPv4() string {
	// UDP dial to an RFC 5737 documentation address asks the OS routing table for the default source IP without
	// sending any packets on the wire.
	conn, err := net.Dial("udp4", "192.0.2.1:80")
	if err != nil {
		return ""
	}
	defer conn.Close()
	addr, ok := conn.LocalAddr().(*net.UDPAddr)
	if !ok || addr.IP == nil {
		return ""
	}
	ip := addr.IP.To4()
	if ip != nil && (isRFC1918(ip) || isCGNAT(ip)) {
		return ip.String()
	}
	return ""
}

func ipv4Of(a net.Addr) net.IP {
	switch v := a.(type) {
	case *net.IPNet:
		return v.IP.To4()
	case *net.IPAddr:
		return v.IP.To4()
	default:
		return nil
	}
}

func isRFC1918(ip net.IP) bool {
	return ip[0] == 10 || (ip[0] == 172 && ip[1] >= 16 && ip[1] <= 31) || (ip[0] == 192 && ip[1] == 168)
}

func isCGNAT(ip net.IP) bool {
	return ip[0] == 100 && ip[1] >= 64 && ip[1] <= 127
}

func signInURL(baseURL, token string) string {
	// The fragment never reaches a server or its logs; the page sends it once and removes it from the address bar
	return baseURL + "/#token=" + token
}

func showURL(o options) error {
	plan, err := resolveNetPlan(o, detectLANIPs, os.Hostname)
	if err != nil {
		return err
	}
	token, err := server.LoadToken(o.tokenFile, o.newToken)
	if err != nil {
		return err
	}
	link := signInURL(plan.baseURL, token)
	fmt.Println(link)
	if o.qr {
		if block := renderQR(link); block != "" {
			fmt.Print(block)
		}
	}
	fmt.Fprintln(os.Stderr, "Note: prints the reusable master access token (rotate with `tona app --new-token`). For single-use device pairing, open Settings -> Devices.")
	return nil
}

func applyNetConfig(cfg *server.Config, plan netPlan, pairs *server.PairStore) {
	cfg.AllowedHosts = plan.allowedHosts
	cfg.PublicURL = plan.publicOrigin
	cfg.LANEnabled = plan.lanEnabled
	cfg.TLS = plan.tlsEnabled
	cfg.BaseURL = plan.baseURL
	cfg.PairTokens = pairs
}

func openAppListener(o options) (netPlan, net.Listener, error) {
	plan, err := resolveNetPlan(o, detectLANIPs, os.Hostname)
	if err != nil {
		return netPlan{}, nil, err
	}
	ln, err := listenApp(plan, o)
	if err != nil {
		return netPlan{}, nil, err
	}
	return plan, ln, nil
}

func listenApp(plan netPlan, o options) (net.Listener, error) {
	ln, err := net.Listen(plan.listenNet, plan.listenAddr)
	if err != nil {
		return nil, fmt.Errorf("port %s is busy: another tona-app runs there, or start with --port (%w)", o.port, err)
	}
	if !plan.tlsEnabled {
		return ln, nil
	}
	cert, err := tls.LoadX509KeyPair(o.tlsCert, o.tlsKey)
	if err != nil {
		_ = ln.Close()
		return nil, fmt.Errorf("tls certificate: %w", err)
	}
	cfg := &tls.Config{MinVersion: tls.VersionTLS12, Certificates: []tls.Certificate{cert}}
	return tls.NewListener(ln, cfg), nil
}

func renderQR(link string) string {
	code, err := qr.Encode(link, qr.LevelM)
	if err != nil {
		code, err = qr.Encode(link, qr.LevelL)
	}
	if err != nil {
		return ""
	}
	return code.Terminal()
}

// announceServer prints the listening address, sign-in/pairing link, and optional Unicode QR code.
func announceServer(w io.Writer, tty bool, o options, plan netPlan, token string, pairs *server.PairStore) {
	if plan.lanEnabled || plan.publicOrigin != "" {
		fmt.Fprintf(w, "tona-app on %s (%s), engine %s\n", plan.listenAddr, plan.baseURL, o.engineURL)
	} else {
		fmt.Fprintf(w, "tona-app on %s, engine %s\n", plan.localURL, o.engineURL)
	}
	if o.serverOnly {
		announceHeadless(w, tty, o, plan, pairs)
		return
	}
	localLink := signInURL(plan.localURL, token)
	if o.printURL || tty {
		fmt.Fprintf(w, "Sign in: %s\n", localLink)
		if (plan.lanEnabled || plan.publicOrigin != "" || o.qr) && (tty || o.qr) {
			printPairingQR(w, "Phone / LAN", plan.baseURL, pairs)
		}
	} else {
		fmt.Fprintln(w, "Sign-in link: run `tona app url`")
	}
	if o.open {
		if err := openBrowser(localLink); err != nil {
			log.Printf("could not open the browser: %v", err)
		}
	}
}

func announceHeadless(w io.Writer, tty bool, o options, plan netPlan, pairs *server.PairStore) {
	if !o.printURL && !tty {
		fmt.Fprintln(w, "Sign-in link: run `tona app url --qr`")
		return
	}
	printPairingQR(w, "Sign in", plan.baseURL, pairs)
}

func printPairingQR(w io.Writer, label, baseURL string, pairs *server.PairStore) {
	tok, _, err := pairs.Create()
	if err != nil {
		return
	}
	link := signInURL(baseURL, tok)
	fmt.Fprintf(w, "%s: %s\n", label, link)
	if block := renderQR(link); block != "" {
		fmt.Fprint(w, block)
		fmt.Fprintln(w, "Single-use pairing link (expires in 5 min). For a new single-use pairing QR code, open Settings -> Devices.")
	}
}

func startMDNS(plan netPlan, ln net.Listener) func() {
	if !plan.lanEnabled || ln == nil {
		return func() {}
	}
	port := boundListenerPort(ln, plan.listenAddr)
	if port == 0 {
		return func() {}
	}
	ips := collectMDNSIPs(plan)
	if len(ips) == 0 {
		return func() {}
	}
	host := plan.mdnsRawHost
	if host == "" {
		host, _ = os.Hostname()
	}
	instance := "Tona"
	if short := strings.Split(strings.TrimSpace(host), ".")[0]; short != "" {
		instance = "Tona (" + short + ")"
	}
	txt := []string{"path=/", "version=1"}
	if plan.tlsEnabled {
		txt = append(txt, "tls=1")
	}
	srv, err := mdns.Start(mdns.Config{
		Instance: instance,
		Host:     host,
		Port:     port,
		IPs:      ips,
		TXT:      txt,
	})
	if err != nil {
		log.Printf("mDNS advertisement unavailable: %v", err)
		return func() {}
	}
	return func() { _ = srv.Close() }
}

func boundListenerPort(ln net.Listener, fallbackAddr string) uint16 {
	if ta, ok := ln.Addr().(*net.TCPAddr); ok && ta.Port > 0 && ta.Port <= 65535 {
		return uint16(ta.Port)
	}
	_, portStr, err := net.SplitHostPort(fallbackAddr)
	if err != nil {
		return 0
	}
	n, err := strconv.Atoi(portStr)
	if err != nil || n < 1 || n > 65535 {
		return 0
	}
	return uint16(n)
}

func collectMDNSIPs(plan netPlan) []net.IP {
	if plan.mdnsBoundIP != "" {
		if ip := net.ParseIP(strings.TrimSpace(plan.mdnsBoundIP)); ip != nil && !ip.IsLoopback() && !ip.IsUnspecified() {
			return []net.IP{ip}
		}
	}
	if ips := detectPhysicalLANIPs(); len(ips) > 0 {
		return ips
	}
	var fallback []net.IP
	for _, h := range plan.allowedHosts {
		if ip := net.ParseIP(strings.TrimSpace(h)); ip != nil && !ip.IsLoopback() && !ip.IsUnspecified() {
			fallback = append(fallback, ip)
		}
	}
	return fallback
}

// detectPhysicalLANIPs returns non-loopback IPv4 addresses on active physical LAN multicast interfaces,
// skipping container bridges and virtual tunnels (docker*, br-*, veth*, virbr*, podman*, utun*, wg*, tailscale*, awdl*, llw*, lo*).
func detectPhysicalLANIPs() []net.IP {
	ifaces, err := net.Interfaces()
	if err != nil {
		return nil
	}
	seen := map[string]bool{}
	var ips []net.IP
	for _, iface := range ifaces {
		if iface.Flags&net.FlagUp == 0 || iface.Flags&net.FlagLoopback != 0 || iface.Flags&net.FlagMulticast == 0 {
			continue
		}
		if mdns.IsVirtualInterface(iface.Name) {
			continue
		}
		addrs, err := iface.Addrs()
		if err != nil {
			continue
		}
		for _, addr := range addrs {
			ip := ipv4Of(addr)
			if ip == nil || ip.IsLoopback() || ip.IsUnspecified() || !isRFC1918(ip) {
				continue
			}
			s := ip.String()
			if !seen[s] {
				seen[s] = true
				ips = append(ips, ip)
			}
		}
	}
	return ips
}
