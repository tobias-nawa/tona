// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package mdns

import (
	"encoding/binary"
	"net"
	"strings"
	"testing"
	"time"
)

func buildTestQuery(id uint16, qname string, qtype, qclass uint16) []byte {
	buf := make([]byte, 12)
	binary.BigEndian.PutUint16(buf[0:2], id)
	binary.BigEndian.PutUint16(buf[4:6], 1)
	buf = append(buf, encodeName(qname)...)
	var tail [4]byte
	binary.BigEndian.PutUint16(tail[0:2], qtype)
	binary.BigEndian.PutUint16(tail[2:4], qclass)
	return append(buf, tail[:]...)
}

type decodedRR struct {
	name  string
	typ   uint16
	class uint16
	ttl   uint32
	rdata []byte
}

func decodeResponseRecords(t *testing.T, pkt []byte) (PacketHeader, []decodedRR, []decodedRR) {
	t.Helper()
	if len(pkt) < 12 {
		t.Fatalf("short response packet: %d bytes", len(pkt))
	}
	hdr := PacketHeader{
		ID:      binary.BigEndian.Uint16(pkt[0:2]),
		Flags:   binary.BigEndian.Uint16(pkt[2:4]),
		QDCount: binary.BigEndian.Uint16(pkt[4:6]),
		ANCount: binary.BigEndian.Uint16(pkt[6:8]),
		NSCount: binary.BigEndian.Uint16(pkt[8:10]),
		ARCount: binary.BigEndian.Uint16(pkt[10:12]),
	}
	off := 12
	for range hdr.QDCount {
		_, next, err := decodeName(pkt, off)
		if err != nil {
			t.Fatalf("decode question name at %d: %v", off, err)
		}
		if next+4 > len(pkt) {
			t.Fatalf("truncated question at %d", next)
		}
		off = next + 4
	}
	readOne := func() decodedRR {
		name, next, err := decodeName(pkt, off)
		if err != nil {
			t.Fatalf("decode RR name at %d: %v", off, err)
		}
		if next+10 > len(pkt) {
			t.Fatalf("truncated RR header at %d", next)
		}
		typ := binary.BigEndian.Uint16(pkt[next : next+2])
		cls := binary.BigEndian.Uint16(pkt[next+2 : next+4])
		ttl := binary.BigEndian.Uint32(pkt[next+4 : next+8])
		rdlen := int(binary.BigEndian.Uint16(pkt[next+8 : next+10]))
		off = next + 10
		if off+rdlen > len(pkt) {
			t.Fatalf("truncated RR rdata at %d (len %d)", off, rdlen)
		}
		rdata := append([]byte(nil), pkt[off:off+rdlen]...)
		off += rdlen
		return decodedRR{name: name, typ: typ, class: cls, ttl: ttl, rdata: rdata}
	}
	answers := make([]decodedRR, 0, hdr.ANCount)
	for range hdr.ANCount {
		answers = append(answers, readOne())
	}
	additionals := make([]decodedRR, 0, hdr.ARCount)
	for range hdr.ARCount {
		additionals = append(additionals, readOne())
	}
	return hdr, answers, additionals
}

func assertPTRAdditionals(t *testing.T, add []decodedRR, wantHost string, wantPort uint16, wantV4, wantV6 string) {
	t.Helper()
	seenTypes := map[uint16]bool{}
	for _, rr := range add {
		seenTypes[rr.typ] = true
		switch rr.typ {
		case TypeSRV:
			if port := binary.BigEndian.Uint16(rr.rdata[4:6]); port != wantPort {
				t.Fatalf("SRV port = %d, want %d", port, wantPort)
			}
			if srvHost, _, err := decodeName(rr.rdata, 6); err != nil || srvHost != wantHost {
				t.Fatalf("SRV host = %q (err=%v), want %s", srvHost, err, wantHost)
			}
		case TypeA:
			if !net.IP(rr.rdata).Equal(net.ParseIP(wantV4)) {
				t.Fatalf("unexpected A record IP %v", net.IP(rr.rdata))
			}
		case TypeAAAA:
			if !net.IP(rr.rdata).Equal(net.ParseIP(wantV6)) {
				t.Fatalf("unexpected AAAA record IP %v", net.IP(rr.rdata))
			}
		}
	}
	for _, want := range []uint16{TypeSRV, TypeTXT, TypeA, TypeAAAA} {
		if !seenTypes[want] {
			t.Errorf("PTR additionals missing record type %d", want)
		}
	}
}

func TestResponderAnswersPTRSRVTXTAndAddresses(t *testing.T) {
	resp, err := NewResponder(Config{
		Instance: "Tona (studio)",
		Host:     "Studio-PC.lan",
		Port:     9443,
		IPs: []net.IP{
			net.ParseIP("127.0.0.1"),
			net.ParseIP("192.168.1.42"),
			net.ParseIP("fd00::42"),
		},
		TXT: []string{"path=/", "version=1"},
	})
	if err != nil {
		t.Fatalf("NewResponder: %v", err)
	}
	if resp.HostFQDN() != "tona-studio-pc.local." {
		t.Fatalf("HostFQDN = %q, want tona-studio-pc.local.", resp.HostFQDN())
	}

	reply, unicast, ok := resp.BuildReply(buildTestQuery(0, ServiceType, TypePTR, ClassIN))
	if !ok || unicast {
		t.Fatalf("PTR reply = (ok=%v, unicast=%v); want (true, false)", ok, unicast)
	}
	hdr, ans, add := decodeResponseRecords(t, reply)
	if hdr.Flags != flagResponseAA || len(ans) != 1 || ans[0].typ != TypePTR {
		t.Fatalf("unexpected PTR header/answers: hdr=%+v ans=%+v", hdr, ans)
	}
	if target, _, err := decodeName(ans[0].rdata, 0); err != nil || target != resp.InstanceFQDN() {
		t.Fatalf("PTR target = %q (err=%v), want %q", target, err, resp.InstanceFQDN())
	}
	assertPTRAdditionals(t, add, "tona-studio-pc.local.", 9443, "192.168.1.42", "fd00::42")
	assertTXTUnicastReply(t, resp)
	if _, _, ok := resp.BuildReply(buildTestQuery(0, "_http._tcp.local.", TypePTR, ClassIN)); ok {
		t.Fatal("unrelated _http._tcp query should not be answered")
	}
}

func assertTXTUnicastReply(t *testing.T, resp *Responder) {
	t.Helper()
	txtReply, isQU, ok := resp.BuildReply(buildTestQuery(0x1234, resp.InstanceFQDN(), TypeTXT, ClassIN|ClassUnicastBit))
	if !ok || !isQU {
		t.Fatalf("TXT QU reply = (ok=%v, unicast=%v); want (true, true)", ok, isQU)
	}
	thdr, tans, _ := decodeResponseRecords(t, txtReply)
	if thdr.ID != 0x1234 || len(tans) != 1 || tans[0].typ != TypeTXT {
		t.Fatalf("unexpected TXT response: hdr=%+v ans=%+v", thdr, tans)
	}
	if !strings.Contains(string(tans[0].rdata), "path=/") || !strings.Contains(string(tans[0].rdata), "version=1") {
		t.Fatalf("TXT rdata missing expected keys: %q", string(tans[0].rdata))
	}
}

func TestResponderAnnounceAndGoodbyeTTL(t *testing.T) {
	resp, err := NewResponder(Config{
		Instance: "Tona",
		Host:     "tona-box",
		Port:     8667,
		IPs:      []net.IP{net.ParseIP("10.0.0.5")},
	})
	if err != nil {
		t.Fatal(err)
	}
	_, ann, _ := decodeResponseRecords(t, resp.AnnouncePacket())
	if len(ann) < 4 {
		t.Fatalf("expected >=4 announce records, got %d", len(ann))
	}
	for _, rr := range ann {
		if rr.ttl == 0 {
			t.Errorf("announce RR type %d has TTL=0", rr.typ)
		}
	}
	_, bye, _ := decodeResponseRecords(t, resp.GoodbyePacket())
	if len(bye) != len(ann) {
		t.Fatalf("goodbye record count = %d, want %d", len(bye), len(ann))
	}
	for _, rr := range bye {
		if rr.ttl != 0 {
			t.Errorf("goodbye RR type %d has TTL=%d, want 0", rr.typ, rr.ttl)
		}
	}
}

func TestParseQueryRejectsCompressionLoopsAndResponses(t *testing.T) {
	// Compression pointer pointing to itself at offset 12.
	loop := []byte{0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0xc0, 0x0c, 0, 12, 0, 1}
	if _, _, err := ParseQuery(loop); err == nil {
		t.Fatal("expected error for DNS compression loop")
	}
	// Response packet (QR=1) must yield 0 questions.
	respPkt := BuildResponse(0, nil, nil)
	_, qs, err := ParseQuery(respPkt)
	if err != nil || len(qs) != 0 {
		t.Fatalf("response packet parsed as query: qs=%v err=%v", qs, err)
	}
}

func waitForPacketMatching(t *testing.T, peer *net.UDPConn, match func(PacketHeader, []decodedRR) bool, desc string) {
	t.Helper()
	buf := make([]byte, 4096)
	for range 4 {
		_ = peer.SetReadDeadline(time.Now().Add(2 * time.Second))
		n, _, err := peer.ReadFromUDP(buf)
		if err != nil {
			t.Fatalf("read %s: %v", desc, err)
		}
		hdr, ans, _ := decodeResponseRecords(t, buf[:n])
		if match(hdr, ans) {
			return
		}
	}
	t.Fatalf("did not receive %s", desc)
}

func TestServerLoopbackAnnounceQueryAndGoodbye(t *testing.T) {
	resp, err := NewResponder(Config{
		Instance: "Tona",
		Host:     "demo",
		Port:     8667,
		IPs:      []net.IP{net.ParseIP("192.168.50.10")},
	})
	if err != nil {
		t.Fatal(err)
	}
	peer, err := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1), Port: 0})
	if err != nil {
		t.Fatal(err)
	}
	defer peer.Close()
	srvConn, err := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1), Port: 0})
	if err != nil {
		t.Fatal(err)
	}

	peerAddr := peer.LocalAddr().(*net.UDPAddr)
	srvAddr := srvConn.LocalAddr().(*net.UDPAddr)
	srv := startWithConn(resp, srvConn, peerAddr)

	waitForPacketMatching(t, peer, func(_ PacketHeader, ans []decodedRR) bool {
		return len(ans) > 0 && ans[0].ttl > 0
	}, "startup announce")

	if _, err := peer.WriteToUDP(buildTestQuery(0x77, ServiceType, TypePTR, ClassIN|ClassUnicastBit), srvAddr); err != nil {
		t.Fatal(err)
	}
	waitForPacketMatching(t, peer, func(hdr PacketHeader, ans []decodedRR) bool {
		return hdr.ID == 0x77 && len(ans) == 1 && ans[0].typ == TypePTR
	}, "PTR reply with echoed ID 0x77")

	if err := srv.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	waitForPacketMatching(t, peer, func(_ PacketHeader, ans []decodedRR) bool {
		return len(ans) > 0 && ans[0].ttl == 0
	}, "TTL=0 goodbye packet")
}

func TestTargetHostnameTonaScopedAndGoodbyeSafety(t *testing.T) {
	cases := []struct {
		raw  string
		want string
	}{
		{"Studio-PC.lan", "tona-studio-pc.local"},
		{"workstation", "tona-workstation.local"},
		{"My MacBook Pro", "tona-mymacbookpro.local"},
		{"", "tona.local"},
	}
	for _, tc := range cases {
		if got := TargetHostname(tc.raw); got != tc.want {
			t.Errorf("TargetHostname(%q) = %q; want %q", tc.raw, got, tc.want)
		}
	}

	resp, err := NewResponder(Config{
		Instance: "Tona",
		Host:     "workstation",
		Port:     8667,
		IPs:      []net.IP{net.ParseIP("192.168.1.10")},
	})
	if err != nil {
		t.Fatal(err)
	}
	_, bye, _ := decodeResponseRecords(t, resp.GoodbyePacket())
	for _, rr := range bye {
		if strings.EqualFold(rr.name, "workstation.local.") {
			t.Fatalf("GoodbyePacket emitted OS hostname record %+v", rr)
		}
	}
}

func TestIsVirtualInterface(t *testing.T) {
	virtual := []string{
		"docker0", "br-1234abcd", "veth99aa", "virbr0", "podman0",
		"utun3", "wg0", "tailscale0", "awdl0", "llw0", "lo", "lo0",
	}
	for _, name := range virtual {
		if !IsVirtualInterface(name) {
			t.Errorf("IsVirtualInterface(%q) = false; want true", name)
		}
	}
	physical := []string{"eth0", "en0", "wlan0", "enp3s0", "wlp2s0", "Local Area Connection", "Wi-Fi"}
	for _, name := range physical {
		if IsVirtualInterface(name) {
			t.Errorf("IsVirtualInterface(%q) = true; want false", name)
		}
	}
}

func TestLegacyUnicastReplyRFC6762(t *testing.T) {
	resp, err := NewResponder(Config{
		Instance: "Tona (lab)",
		Host:     "lab",
		Port:     8667,
		IPs:      []net.IP{net.ParseIP("192.168.1.25")},
	})
	if err != nil {
		t.Fatal(err)
	}
	// Legacy unicast query: srcPort != 5353 and QU bit == 0.
	q := buildTestQuery(0x42ab, ServiceType, TypePTR, ClassIN)
	reply, unicast, ok := resp.BuildReplyForSource(q, 51234)
	if !ok || !unicast {
		t.Fatalf("legacy unicast reply = (ok=%v, unicast=%v); want (true, true)", ok, unicast)
	}
	hdr, ans, add := decodeResponseRecords(t, reply)
	if hdr.ID != 0x42ab {
		t.Fatalf("legacy unicast ID = 0x%x; want 0x42ab", hdr.ID)
	}
	if hdr.QDCount != 1 {
		t.Fatalf("legacy unicast QDCount = %d; want 1", hdr.QDCount)
	}
	for _, rr := range append(ans, add...) {
		if rr.class&ClassUnicastBit != 0 {
			t.Errorf("legacy unicast RR type %d kept cache-flush bit: class=0x%x", rr.typ, rr.class)
		}
	}
}

func buildCompressedAmplificationQuery(id uint16, extraCount int, includeLargeNoise bool) []byte {
	totalQ := 1 + extraCount
	if includeLargeNoise {
		totalQ++
	}
	buf := make([]byte, 12)
	binary.BigEndian.PutUint16(buf[0:2], id)
	binary.BigEndian.PutUint16(buf[4:6], uint16(totalQ))

	// Question 1: matching _tona._tcp.local. PTR.
	matchOff := len(buf)
	buf = append(buf, encodeName(ServiceType)...)
	buf = binary.BigEndian.AppendUint16(buf, TypePTR)
	buf = binary.BigEndian.AppendUint16(buf, ClassIN)

	ptrTarget := matchOff
	if includeLargeNoise {
		// Question 2: ~200-byte unrelated domain name.
		ptrTarget = len(buf)
		lbl := strings.Repeat("a", 50)
		noiseName := lbl + "." + lbl + "." + lbl + "." + lbl + ".local."
		buf = append(buf, encodeName(noiseName)...)
		buf = binary.BigEndian.AppendUint16(buf, TypeA)
		buf = binary.BigEndian.AppendUint16(buf, ClassIN)
	}

	// Append extraCount questions referencing ptrTarget via 2-byte DNS compression pointers.
	for range extraCount {
		buf = binary.BigEndian.AppendUint16(buf, 0xc000|uint16(ptrTarget))
		buf = binary.BigEndian.AppendUint16(buf, TypePTR)
		buf = binary.BigEndian.AppendUint16(buf, ClassIN)
	}
	return buf
}

func assertBoundedLegacyReply(t *testing.T, resp *Responder, pkt []byte, maxBytes int) {
	t.Helper()
	reply, unicast, ok := resp.BuildReplyForSource(pkt, 51234)
	if !ok || !unicast {
		t.Fatalf("BuildReplyForSource = (ok=%v, unicast=%v); want (true, true)", ok, unicast)
	}
	hdr, ans, _ := decodeResponseRecords(t, reply)
	if hdr.QDCount != 1 || len(ans) != 1 {
		t.Fatalf("legacy unicast reply QDCount=%d ANCount=%d; want 1, 1", hdr.QDCount, len(ans))
	}
	if len(reply) > maxBytes {
		t.Fatalf("legacy unicast reply size = %d bytes; want <= %d", len(reply), maxBytes)
	}
}

func TestParseQueryCapsQuestionsAndLegacyUnicastPreventsAmplification(t *testing.T) {
	resp, err := NewResponder(Config{
		Instance: "Tona (lab)",
		Host:     "lab",
		Port:     8667,
		IPs:      []net.IP{net.ParseIP("192.168.1.25")},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Case 1: 1 matching question + 1 large 200-byte unrelated name + 55 compressed pointers to the large name.
	pktNoise := buildCompressedAmplificationQuery(0x55aa, 55, true)
	_, qsNoise, err := ParseQuery(pktNoise)
	if err != nil {
		t.Fatalf("ParseQuery(noise) err = %v", err)
	}
	if len(qsNoise) > maxQueryQuestions {
		t.Fatalf("ParseQuery(noise) returned %d questions; want <= %d", len(qsNoise), maxQueryQuestions)
	}
	totalBytes := 0
	for _, q := range qsNoise {
		totalBytes += len(q.Name)
	}
	if totalBytes > maxQueryNameBytes {
		t.Fatalf("ParseQuery(noise) decoded %d name bytes; want <= %d", totalBytes, maxQueryNameBytes)
	}
	assertBoundedLegacyReply(t, resp, pktNoise, 512)

	// Case 2: 56 compressed duplicate matching _tona._tcp.local. questions.
	pktDup := buildCompressedAmplificationQuery(0x66bb, 55, false)
	_, qsDup, err := ParseQuery(pktDup)
	if err != nil {
		t.Fatalf("ParseQuery(dup) err = %v", err)
	}
	if len(qsDup) != maxQueryQuestions {
		t.Fatalf("ParseQuery(dup) returned %d questions; want %d", len(qsDup), maxQueryQuestions)
	}
	assertBoundedLegacyReply(t, resp, pktDup, 512)
}
