// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

//go:build windows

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
		sockErr = syscall.SetsockoptInt(syscall.Handle(fd), syscall.IPPROTO_IP, syscall.IP_MULTICAST_TTL, ttl)
	}); err != nil {
		return err
	}
	return sockErr
}

func joinMulticastIPv4(conn *net.UDPConn, groupIP, ifaceIP net.IP) error {
	g4, i4 := groupIP.To4(), ifaceIP.To4()
	if g4 == nil || i4 == nil {
		return nil
	}
	raw, err := conn.SyscallConn()
	if err != nil {
		return err
	}
	var mreq syscall.IPMreq
	copy(mreq.Multiaddr[:], g4)
	copy(mreq.Interface[:], i4)
	var sockErr error
	if err := raw.Control(func(fd uintptr) {
		sockErr = syscall.SetsockoptIPMreq(syscall.Handle(fd), syscall.IPPROTO_IP, syscall.IP_ADD_MEMBERSHIP, &mreq)
	}); err != nil {
		return err
	}
	return sockErr
}

func setMulticastInterfaceIPv4(conn *net.UDPConn, ifaceIP net.IP) error {
	i4 := ifaceIP.To4()
	if i4 == nil {
		return nil
	}
	raw, err := conn.SyscallConn()
	if err != nil {
		return err
	}
	var addr [4]byte
	copy(addr[:], i4)
	var sockErr error
	if err := raw.Control(func(fd uintptr) {
		sockErr = syscall.SetsockoptInet4Addr(syscall.Handle(fd), syscall.IPPROTO_IP, syscall.IP_MULTICAST_IF, addr)
	}); err != nil {
		return err
	}
	return sockErr
}
