// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package main

import "net"

// detectLANIPv6 lists global and unique-local IPv6 addresses of up, non-loopback interfaces so the host guard
// accepts http://[addr]:port when the app listens dual stack. Link-local addresses are skipped because they need
// a zone ID that browsers do not send in the Host header.
func detectLANIPv6() []string {
	ifaces, err := net.Interfaces()
	if err != nil {
		return nil
	}
	var out []string
	for _, iface := range ifaces {
		if iface.Flags&net.FlagUp == 0 || iface.Flags&net.FlagLoopback != 0 {
			continue
		}
		addrs, err := iface.Addrs()
		if err != nil {
			continue
		}
		for _, a := range addrs {
			if ipn, ok := a.(*net.IPNet); ok && isUsableIPv6(ipn.IP) {
				out = append(out, ipn.IP.String())
			}
		}
	}
	return out
}

func isUsableIPv6(ip net.IP) bool {
	return ip.To4() == nil && ip.To16() != nil && !ip.IsLinkLocalUnicast() && !ip.IsLoopback() && !ip.IsMulticast() && !ip.IsUnspecified()
}
