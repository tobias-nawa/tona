// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package mdns

import (
	"errors"
	"net"
	"sync"
	"time"
)

const (
	maxMDNSPacketBytes = 4096
	repeatAnnounceWait = 250 * time.Millisecond
)

// Server runs a multicast UDP listener on 224.0.0.251:5353 serving a Responder.
type Server struct {
	resp      *Responder
	conn      *net.UDPConn
	mcastAddr *net.UDPAddr

	closeOnce sync.Once
	closedCh  chan struct{}
	wg        sync.WaitGroup
}

// Start opens the IPv4 mDNS multicast socket, sends an unsolicited announcement,
// and begins answering _tona._tcp.local. queries until Close is called.
func Start(cfg Config) (*Server, error) {
	resp, err := NewResponder(cfg)
	if err != nil {
		return nil, err
	}
	mcastAddr := &net.UDPAddr{IP: net.ParseIP(MulticastIPv4), Port: MulticastPort}
	conn, err := listenMulticast(mcastAddr)
	if err != nil {
		return nil, err
	}
	return startWithConn(resp, conn, mcastAddr), nil
}

func listenMulticast(mcastAddr *net.UDPAddr) (*net.UDPConn, error) {
	if conn, err := net.ListenMulticastUDP("udp4", nil, mcastAddr); err == nil {
		return conn, nil
	}
	ifaces, err := net.Interfaces()
	if err != nil {
		return nil, err
	}
	var lastErr error
	for i := range ifaces {
		iface := &ifaces[i]
		if iface.Flags&net.FlagUp == 0 || iface.Flags&net.FlagLoopback != 0 || iface.Flags&net.FlagMulticast == 0 {
			continue
		}
		conn, err := net.ListenMulticastUDP("udp4", iface, mcastAddr)
		if err == nil {
			return conn, nil
		}
		lastErr = err
	}
	if lastErr == nil {
		lastErr = errors.New("mdns: no multicast-capable interface available")
	}
	return nil, lastErr
}

func startWithConn(resp *Responder, conn *net.UDPConn, mcastAddr *net.UDPAddr) *Server {
	s := &Server{
		resp:      resp,
		conn:      conn,
		mcastAddr: mcastAddr,
		closedCh:  make(chan struct{}),
	}
	s.sendAnnounce()
	s.wg.Add(2)
	go s.repeatAnnounce()
	go s.serveLoop()
	return s
}

func (s *Server) sendAnnounce() {
	_, _ = s.conn.WriteToUDP(s.resp.AnnouncePacket(), s.mcastAddr)
}

func (s *Server) repeatAnnounce() {
	defer s.wg.Done()
	timer := time.NewTimer(repeatAnnounceWait)
	defer timer.Stop()
	select {
	case <-s.closedCh:
		return
	case <-timer.C:
		s.sendAnnounce()
	}
}

func (s *Server) serveLoop() {
	defer s.wg.Done()
	buf := make([]byte, maxMDNSPacketBytes)
	for {
		n, src, err := s.conn.ReadFromUDP(buf)
		if err != nil {
			select {
			case <-s.closedCh:
				return
			default:
				if ne, ok := err.(net.Error); ok && ne.Timeout() {
					continue
				}
				return
			}
		}
		reply, unicast, ok := s.resp.BuildReply(buf[:n])
		if !ok {
			continue
		}
		dst := s.mcastAddr
		if unicast || (src != nil && src.Port != MulticastPort) {
			dst = src
		}
		if dst != nil {
			_, _ = s.conn.WriteToUDP(reply, dst)
		}
	}
}

// Close sends a TTL=0 goodbye announcement, closes the UDP socket, and waits for background goroutines to stop.
func (s *Server) Close() error {
	if s == nil {
		return nil
	}
	var closeErr error
	s.closeOnce.Do(func() {
		close(s.closedCh)
		_, _ = s.conn.WriteToUDP(s.resp.GoodbyePacket(), s.mcastAddr)
		closeErr = s.conn.Close()
		s.wg.Wait()
	})
	return closeErr
}
