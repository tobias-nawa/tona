// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package mdns

import "net"

// joinedSubnets returns the IPv4 subnets of every interface that owns one of the joined addresses. With no
// joined address (fallback socket) it uses every up, non-loopback, multicast-capable interface.
func joinedSubnets(joined []net.IP) []*net.IPNet {
	ifaces, err := net.Interfaces()
	if err != nil {
		return nil
	}
	var out []*net.IPNet
	for _, iface := range ifaces {
		if iface.Flags&net.FlagUp == 0 || iface.Flags&net.FlagLoopback != 0 || iface.Flags&net.FlagMulticast == 0 {
			continue
		}
		addrs, err := iface.Addrs()
		if err != nil {
			continue
		}
		var nets []*net.IPNet
		owns := len(joined) == 0
		for _, a := range addrs {
			n, ok := a.(*net.IPNet)
			if !ok || n.IP.To4() == nil {
				continue
			}
			nets = append(nets, n)
			for _, j := range joined {
				if j.Equal(n.IP) {
					owns = true
				}
			}
		}
		if owns {
			out = append(out, nets...)
		}
	}
	return out
}

// sourceOnLink reports whether a query came from a host on a joined link. RFC 6762 section 11 says a responder
// must ignore packets whose source address is not on-link, which also stops spoofed queries from turning the
// legacy unicast reply path into a reflector toward off-link victims. Loopback is the local host, and
// link-local addresses are on-link by definition.
func sourceOnLink(ip net.IP, subnets []*net.IPNet) bool {
	if ip == nil {
		return false
	}
	if ip.IsLoopback() || ip.IsLinkLocalUnicast() {
		return true
	}
	for _, n := range subnets {
		if n.Contains(ip) {
			return true
		}
	}
	return false
}
