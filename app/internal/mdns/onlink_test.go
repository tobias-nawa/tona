// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package mdns

import (
	"net"
	"testing"
)

func TestSourceOnLink(t *testing.T) {
	_, lan, _ := net.ParseCIDR("192.168.1.50/24")
	_, cg, _ := net.ParseCIDR("100.64.3.2/24")
	nets := []*net.IPNet{lan, cg}
	cases := map[string]bool{
		"192.168.1.77": true,
		"192.168.2.77": false, // other subnet
		"8.8.8.8":      false, // public
		"100.64.9.9":   false, // CGNAT peer outside our /24
		"100.64.3.9":   true,
		"127.0.0.1":    true,
		"169.254.1.1":  true,
		"fe80::1":      true,
		"2001:db8::1":  false,
	}
	for s, want := range cases {
		if got := sourceOnLink(net.ParseIP(s), nets); got != want {
			t.Errorf("sourceOnLink(%s) = %v, want %v", s, got, want)
		}
	}
	if sourceOnLink(nil, nets) {
		t.Error("nil source accepted")
	}
	if sourceOnLink(net.ParseIP("192.168.1.77"), nil) {
		t.Error("no subnets must drop non-local sources")
	}
}
