// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package websearch

import (
	"net/netip"
	"testing"
)

func TestIsPublicIPv6SpecialPurposePrefixes(t *testing.T) {
	cases := []struct {
		name string
		ip   string
		want bool
	}{
		// RFC 6890 / RFC 8190 / RFC 9637 non-globally-reachable and transition IPv6 prefixes.
		{"unspecified", "::", false},
		{"loopback", "::1", false},
		{"ipv4_mapped_loopback", "::ffff:127.0.0.1", false},
		{"ipv4_mapped_private", "::ffff:10.0.0.1", false},
		{"ipv4_translated_siit_rfc2765", "::ffff:0:127.0.0.1", false},
		{"ipv4_translated_siit_public_embedded", "::ffff:0:1.1.1.1", false},
		{"ipv4_compatible_deprecated", "::127.0.0.1", false},
		{"nat64_well_known_rfc6052", "64:ff9b::127.0.0.1", false},
		{"nat64_local_use_rfc8215", "64:ff9b:1::1", false},
		{"discard_only_rfc6666", "100::1", false},
		{"teredo_rfc4380", "2001::1", false},
		{"ietf_protocol_assignments_rfc2928", "2001:1::1", false},
		{"benchmarking_rfc5180", "2001:2::1", false},
		{"orchid_rfc4843", "2001:10::1", false},
		{"orchid_v2_rfc7343", "2001:20::1", false},
		{"documentation_rfc3849", "2001:db8::1", false},
		{"six_to_four_loopback_rfc3056", "2002:7f00:0001::1", false},
		{"six_to_four_private_rfc3056", "2002:0a00:0001::1", false},
		{"documentation_rfc9637", "3fff::1", false},
		{"srv6_sid_rfc9602", "5f00::1", false},
		{"unallocated_outside_global_unicast", "4000::1", false},
		{"unique_local_fc00", "fc00::1", false},
		{"unique_local_fd00", "fd12:3456:789a::1", false},
		{"link_local", "fe80::1", false},
		{"site_local_deprecated_rfc3879", "fec0::1", false},
		{"multicast", "ff02::1", false},
		{"zoned_public_ipv6", "2606:4700:4700::1111%eth0", false},

		// Legitimate globally routable public IPv6 (and public IPv4-mapped) addresses.
		{"cloudflare_dns_v6", "2606:4700:4700::1111", true},
		{"google_dns_v6", "2001:4860:4860::8888", true},
		{"example_com_v6", "2606:2800:220:1:248:1893:25c8:1946", true},
		{"ripe_google_eu_v6", "2a00:1450:4001:828::200e", true},
		{"apnic_above_ietf_protocol_block", "2001:200::1", true},
		{"ipv4_mapped_public", "::ffff:1.1.1.1", true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ip := netip.MustParseAddr(tc.ip)
			if got := IsPublicIP(ip); got != tc.want {
				t.Errorf("IsPublicIP(%q) = %v, want %v", tc.ip, got, tc.want)
			}
		})
	}
}

func TestValidateURLRejectsNonPublicIPv6Literals(t *testing.T) {
	blocked := []string{
		"http://[64:ff9b:1::1]/",
		"http://[::ffff:0:127.0.0.1]/",
		"http://[fec0::1]/",
		"http://[2002:7f00:1::1]/",
		"http://[2001::1]/",
		"http://[2001:2::1]/",
		"http://[2001:10::1]/",
		"http://[2001:20::1]/",
		"http://[3fff::1]/",
	}
	for _, raw := range blocked {
		if _, err := ValidateURL(raw); err == nil {
			t.Errorf("ValidateURL(%q) unexpectedly succeeded", raw)
		}
	}
	for _, raw := range []string{
		"https://[2606:4700:4700::1111]/",
		"https://[2001:4860:4860::8888]/dns-query",
	} {
		if _, err := ValidateURL(raw); err != nil {
			t.Errorf("ValidateURL(%q) failed: %v", raw, err)
		}
	}
}
