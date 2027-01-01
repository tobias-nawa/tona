// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

//go:build darwin

package mdns

import (
	"net"
	"syscall"
)

func setMulticastTTL(conn *net.UDPConn, ttl int) error {
	raw, err := conn.SyscallConn()
	if err != nil {
		return err
	}
	var sockErr error
	if err := raw.Control(func(fd uintptr) {
		sockErr = syscall.SetsockoptByte(int(fd), syscall.IPPROTO_IP, syscall.IP_MULTICAST_TTL, byte(ttl))
	}); err != nil {
		return err
	}
	return sockErr
}
