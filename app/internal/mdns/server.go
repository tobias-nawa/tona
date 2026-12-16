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
	// RFC 6762 section 11 requires IP TTL = 255 on mDNS multicast packets.
	multicastTTL = 255
)

// Server runs a multicast UDP listener on 224.0.0.251:5353 serving a Responder.
type Server struct {
	resp      *Responder
	conn      *net.UDPConn
	mcastAddr *net.UDPAddr
	ifaceIPs  []net.IP
	subnets   []*net.IPNet

	writeMu   sync.Mutex
	closeOnce sync.Once
	closedCh  chan struct{}
	wg        sync.WaitGroup
}

// Start opens the IPv4 mDNS multicast socket, joins all active physical LAN multicast interfaces,
// sets IP_MULTICAST_TTL = 255, sends an unsolicited announcement, and answers _tona._tcp.local. queries until Close.
func Start(cfg Config) (*Server, error) {
	resp, err := NewResponder(cfg)
	if err != nil {
		return nil, err
	}
	mcastAddr := &net.UDPAddr{IP: net.ParseIP(MulticastIPv4), Port: MulticastPort}
	conn, ifaceIPs, err := listenMulticast(mcastAddr)
	if err != nil {
		return nil, err
	}
	return startWithConnAndIfaces(resp, conn, mcastAddr, ifaceIPs), nil
}

type multicastIface struct {
	iface net.Interface
	ipv4  net.IP
}

func activePhysicalMulticastIfaces() ([]multicastIface, error) {
	ifaces, err := net.Interfaces()
	if err != nil {
		return nil, err
	}
	var out []multicastIface
	for _, iface := range ifaces {
		if iface.Flags&net.FlagUp == 0 || iface.Flags&net.FlagLoopback != 0 || iface.Flags&net.FlagMulticast == 0 {
			continue
		}
		if IsVirtualInterface(iface.Name) {
			continue
		}
		ip := firstInterfaceIPv4(iface)
		if ip == nil {
			continue
		}
		out = append(out, multicastIface{iface: iface, ipv4: ip})
	}
	return out, nil
}

func firstInterfaceIPv4(iface net.Interface) net.IP {
	addrs, err := iface.Addrs()
	if err != nil {
		return nil
	}
	for _, a := range addrs {
		var ip net.IP
		switch v := a.(type) {
		case *net.IPNet:
			ip = v.IP.To4()
		case *net.IPAddr:
			ip = v.IP.To4()
		}
		if ip != nil && !ip.IsLoopback() && !ip.IsUnspecified() {
			return ip
		}
	}
	return nil
}

func listenMulticast(mcastAddr *net.UDPAddr) (*net.UDPConn, []net.IP, error) {
	active, err := activePhysicalMulticastIfaces()
	if err != nil {
		return nil, nil, err
	}
	var (
		conn     *net.UDPConn
		ifaceIPs []net.IP
		lastErr  error
	)
	for i := range active {
		if conn == nil {
			c, lErr := net.ListenMulticastUDP("udp4", &active[i].iface, mcastAddr)
			if lErr != nil {
				lastErr = lErr
				continue
			}
			conn = c
			ifaceIPs = append(ifaceIPs, active[i].ipv4)
			continue
		}
		if jErr := joinMulticastIPv4(conn, mcastAddr.IP, active[i].ipv4); jErr == nil {
			ifaceIPs = append(ifaceIPs, active[i].ipv4)
		}
	}
	if conn == nil {
		if c, lErr := net.ListenMulticastUDP("udp4", nil, mcastAddr); lErr == nil {
			conn = c
		} else {
			if lastErr == nil {
				lastErr = lErr
			}
			if lastErr == nil {
				lastErr = errors.New("mdns: no multicast-capable interface available")
			}
			return nil, nil, lastErr
		}
	}
	_ = setMulticastTTL(conn, multicastTTL)
	return conn, ifaceIPs, nil
}

func startWithConn(resp *Responder, conn *net.UDPConn, mcastAddr *net.UDPAddr) *Server {
	return startWithConnAndIfaces(resp, conn, mcastAddr, nil)
}

func startWithConnAndIfaces(resp *Responder, conn *net.UDPConn, mcastAddr *net.UDPAddr, ifaceIPs []net.IP) *Server {
	s := &Server{
		resp:      resp,
		conn:      conn,
		mcastAddr: mcastAddr,
		ifaceIPs:  ifaceIPs,
		subnets:   joinedSubnets(ifaceIPs),
		closedCh:  make(chan struct{}),
	}
	s.sendAnnounce()
	s.wg.Add(2)
	go s.repeatAnnounce()
	go s.serveLoop()
	return s
}

func (s *Server) sendMulticast(pkt []byte) {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	if len(s.ifaceIPs) == 0 {
		_, _ = s.conn.WriteToUDP(pkt, s.mcastAddr)
		return
	}
	for _, ip := range s.ifaceIPs {
		_ = setMulticastInterfaceIPv4(s.conn, ip)
		_, _ = s.conn.WriteToUDP(pkt, s.mcastAddr)
	}
}

func (s *Server) sendAnnounce() {
	s.sendMulticast(s.resp.AnnouncePacket())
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
		if src != nil && !sourceOnLink(src.IP, s.subnets) {
			continue
		}
		srcPort := MulticastPort
		if src != nil {
			srcPort = src.Port
		}
		reply, unicast, ok := s.resp.BuildReplyForSource(buf[:n], srcPort)
		if !ok {
			continue
		}
		if unicast && src != nil {
			s.writeMu.Lock()
			_, _ = s.conn.WriteToUDP(reply, src)
			s.writeMu.Unlock()
			continue
		}
		s.sendMulticast(reply)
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
		s.sendMulticast(s.resp.GoodbyePacket())
		closeErr = s.conn.Close()
		s.wg.Wait()
	})
	return closeErr
}
