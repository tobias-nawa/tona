// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package mdns

import (
	"encoding/binary"
	"errors"
	"fmt"
	"net"
	"strings"
)

// ParseQuery decodes a DNS query packet header and question section (ignoring response packets).
func ParseQuery(pkt []byte) (PacketHeader, []Question, error) {
	if len(pkt) < 12 {
		return PacketHeader{}, nil, errors.New("mdns: short packet")
	}
	hdr := PacketHeader{
		ID:      binary.BigEndian.Uint16(pkt[0:2]),
		Flags:   binary.BigEndian.Uint16(pkt[2:4]),
		QDCount: binary.BigEndian.Uint16(pkt[4:6]),
		ANCount: binary.BigEndian.Uint16(pkt[6:8]),
		NSCount: binary.BigEndian.Uint16(pkt[8:10]),
		ARCount: binary.BigEndian.Uint16(pkt[10:12]),
	}
	// QR bit must be 0 (query) and opcode must be 0 (standard query).
	if hdr.Flags&0x8000 != 0 || (hdr.Flags>>11)&0x0f != 0 {
		return hdr, nil, nil
	}
	off := 12
	limit := min(int(hdr.QDCount), maxQueryQuestions)
	questions := make([]Question, 0, limit)
	totalNameBytes := 0
	for range limit {
		name, nextOff, err := decodeName(pkt, off)
		if err != nil {
			return hdr, nil, err
		}
		if nextOff+4 > len(pkt) {
			return hdr, nil, errors.New("mdns: truncated question")
		}
		totalNameBytes += len(name)
		if totalNameBytes > maxQueryNameBytes {
			break
		}
		qtype := binary.BigEndian.Uint16(pkt[nextOff : nextOff+2])
		rawClass := binary.BigEndian.Uint16(pkt[nextOff+2 : nextOff+4])
		questions = append(questions, Question{
			Name:    name,
			Type:    qtype,
			Class:   rawClass & 0x7fff,
			Unicast: rawClass&ClassUnicastBit != 0,
		})
		off = nextOff + 4
	}
	return hdr, questions, nil
}

// BuildResponse encodes an authoritative DNS response packet with the given answers and additionals.
func BuildResponse(id uint16, answers, additionals []ResourceRecord) []byte {
	return buildBoundedResponse(id, nil, answers, additionals, 0)
}

// BuildResponseWithQuestions encodes an authoritative DNS response packet including optional questions
// (used for RFC 6762 section 6.7 legacy unicast replies), bounded to maxLegacyUnicastBytes when questions are echoed.
func BuildResponseWithQuestions(id uint16, questions []Question, answers, additionals []ResourceRecord) []byte {
	maxBytes := 0
	if len(questions) > 0 {
		maxBytes = maxLegacyUnicastBytes
	}
	return buildBoundedResponse(id, questions, answers, additionals, maxBytes)
}

func buildBoundedResponse(id uint16, questions []Question, answers, additionals []ResourceRecord, maxBytes int) []byte {
	buf := make([]byte, 12, 256)
	var qdCount, anCount, arCount uint16
	qBudget := maxBytes / 2
	for _, q := range questions {
		encoded := encodeQuestion(q)
		if qBudget > 0 && len(buf)+len(encoded) > qBudget {
			break
		}
		buf = append(buf, encoded...)
		qdCount++
	}
	buf, anCount = appendRecordsBounded(buf, answers, maxBytes)
	buf, arCount = appendRecordsBounded(buf, additionals, maxBytes)
	binary.BigEndian.PutUint16(buf[0:2], id)
	binary.BigEndian.PutUint16(buf[2:4], flagResponseAA)
	binary.BigEndian.PutUint16(buf[4:6], qdCount)
	binary.BigEndian.PutUint16(buf[6:8], anCount)
	binary.BigEndian.PutUint16(buf[10:12], arCount)
	return buf
}

func encodeQuestion(q Question) []byte {
	out := encodeName(q.Name)
	var qmeta [4]byte
	binary.BigEndian.PutUint16(qmeta[0:2], q.Type)
	binary.BigEndian.PutUint16(qmeta[2:4], q.Class&0x7fff)
	return append(out, qmeta[:]...)
}

func appendRecordsBounded(buf []byte, recs []ResourceRecord, maxBytes int) ([]byte, uint16) {
	var count uint16
	for _, rr := range recs {
		encoded := appendRecord(nil, rr)
		if maxBytes > 0 && len(buf)+len(encoded) > maxBytes {
			break
		}
		buf = append(buf, encoded...)
		count++
	}
	return buf, count
}

func dedupQuestions(in []Question) []Question {
	seen := make(map[string]bool, len(in))
	out := make([]Question, 0, len(in))
	for _, q := range in {
		k := fmt.Sprintf("%s|%d|%d", strings.ToLower(q.Name), q.Type, q.Class)
		if !seen[k] {
			seen[k] = true
			out = append(out, q)
		}
	}
	return out
}

func appendRecord(buf []byte, rr ResourceRecord) []byte {
	buf = append(buf, encodeName(rr.Name)...)
	var meta [10]byte
	binary.BigEndian.PutUint16(meta[0:2], rr.Type)
	binary.BigEndian.PutUint16(meta[2:4], rr.Class)
	binary.BigEndian.PutUint32(meta[4:8], rr.TTL)
	binary.BigEndian.PutUint16(meta[8:10], uint16(len(rr.RData)))
	buf = append(buf, meta[:]...)
	return append(buf, rr.RData...)
}

func encodeName(fqdn string) []byte {
	trimmed := strings.Trim(fqdn, ".")
	if trimmed == "" {
		return []byte{0}
	}
	labels := strings.Split(trimmed, ".")
	out := make([]byte, 0, len(trimmed)+2)
	for _, lbl := range labels {
		if len(lbl) == 0 {
			continue
		}
		if len(lbl) > maxLabelBytes {
			lbl = lbl[:maxLabelBytes]
		}
		out = append(out, byte(len(lbl)))
		out = append(out, lbl...)
	}
	return append(out, 0)
}

func decodeName(pkt []byte, start int) (string, int, error) {
	if start >= len(pkt) {
		return "", 0, errors.New("mdns: offset out of bounds")
	}
	var labels []string
	off := start
	nextOff := -1
	total := 0
	for jumps := 0; jumps <= maxNameJumps; {
		if off >= len(pkt) {
			return "", 0, errors.New("mdns: truncated name")
		}
		l := int(pkt[off])
		if l == 0 {
			if nextOff < 0 {
				nextOff = off + 1
			}
			if len(labels) == 0 {
				return ".", nextOff, nil
			}
			return strings.Join(labels, ".") + ".", nextOff, nil
		}
		if l&0xc0 == 0xc0 {
			if off+1 >= len(pkt) {
				return "", 0, errors.New("mdns: truncated pointer")
			}
			ptr := int(binary.BigEndian.Uint16(pkt[off:off+2]) & 0x3fff)
			if ptr >= len(pkt) {
				return "", 0, errors.New("mdns: invalid pointer")
			}
			if nextOff < 0 {
				nextOff = off + 2
			}
			off = ptr
			jumps++
			continue
		}
		if l&0xc0 != 0 || off+1+l > len(pkt) {
			return "", 0, errors.New("mdns: invalid label length")
		}
		total += l + 1
		if total > maxNameBytes {
			return "", 0, errors.New("mdns: name too long")
		}
		labels = append(labels, string(pkt[off+1:off+1+l]))
		off += 1 + l
	}
	return "", 0, errors.New("mdns: compression loop")
}

func dedupRecords(in []ResourceRecord) []ResourceRecord {
	seen := make(map[string]bool, len(in))
	out := make([]ResourceRecord, 0, len(in))
	for _, rr := range in {
		k := recordKey(rr)
		if !seen[k] {
			seen[k] = true
			out = append(out, rr)
		}
	}
	return out
}

func dedupAdditionals(answers, additionals []ResourceRecord) []ResourceRecord {
	seen := make(map[string]bool, len(answers)+len(additionals))
	for _, rr := range answers {
		seen[recordKey(rr)] = true
	}
	out := make([]ResourceRecord, 0, len(additionals))
	for _, rr := range additionals {
		k := recordKey(rr)
		if !seen[k] {
			seen[k] = true
			out = append(out, rr)
		}
	}
	return out
}

func recordKey(rr ResourceRecord) string {
	return fmt.Sprintf("%s|%d|%x", strings.ToLower(rr.Name), rr.Type, rr.RData)
}

func canonicalFQDN(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return ""
	}
	if !strings.HasSuffix(s, ".") {
		s += "."
	}
	return s
}

func sanitizeLabel(raw, fallback string) string {
	s := strings.TrimSpace(raw)
	s = strings.ReplaceAll(s, ".", "-")
	var b strings.Builder
	for _, r := range s {
		if r < 0x20 || r == 0x7f {
			continue
		}
		if b.Len()+len(string(r)) > maxLabelBytes {
			break
		}
		b.WriteRune(r)
	}
	out := strings.TrimSpace(b.String())
	if out == "" {
		return fallback
	}
	return out
}

func sanitizeHostLabel(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	s = strings.TrimSuffix(s, ".")
	s = strings.TrimSuffix(s, ".local")
	if dot := strings.IndexByte(s, '.'); dot > 0 {
		s = s[:dot]
	}
	var b strings.Builder
	for i := 0; i < len(s) && b.Len() < maxLabelBytes; i++ {
		c := s[i]
		if (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' {
			b.WriteByte(c)
		}
	}
	return strings.Trim(b.String(), "-")
}

// TargetHostname returns the Tona-scoped mDNS host target without trailing dot
// (for example "tona-workstation.local") so Tona never claims or flushes the OS hostname record.
func TargetHostname(raw string) string {
	label := sanitizeHostLabel(raw)
	if label == "" {
		return "tona.local"
	}
	const prefix = "tona-"
	if len(prefix)+len(label) > maxLabelBytes {
		label = strings.TrimRight(label[:maxLabelBytes-len(prefix)], "-")
	}
	if label == "" {
		return "tona.local"
	}
	return prefix + label + ".local"
}

// TargetHostFQDN returns the Tona-scoped mDNS host target with trailing dot
// (for example "tona-workstation.local.").
func TargetHostFQDN(raw string) string {
	return TargetHostname(raw) + "."
}

var virtualInterfacePrefixes = []string{
	"docker", "br-", "veth", "virbr", "podman",
	"utun", "wg", "tailscale", "awdl", "llw",
}

// IsVirtualInterface reports whether ifaceName identifies a virtual, container, tunnel,
// or loopback interface that should be excluded from LAN mDNS multicast and IP advertisements.
func IsVirtualInterface(ifaceName string) bool {
	lower := strings.ToLower(strings.TrimSpace(ifaceName))
	if lower == "" {
		return true
	}
	if isLoopbackIfaceName(lower) {
		return true
	}
	for _, p := range virtualInterfacePrefixes {
		if strings.HasPrefix(lower, p) {
			return true
		}
	}
	return false
}

func isLoopbackIfaceName(lower string) bool {
	if lower == "lo" {
		return true
	}
	if !strings.HasPrefix(lower, "lo") {
		return false
	}
	for i := 2; i < len(lower); i++ {
		if lower[i] < '0' || lower[i] > '9' {
			return false
		}
	}
	return true
}

func filterLANIPs(in []net.IP) (v4 []net.IP, v6 []net.IP) {
	seen := map[string]bool{}
	for _, ip := range in {
		if ip == nil || ip.IsLoopback() || ip.IsUnspecified() || ip.IsMulticast() {
			continue
		}
		if ip4 := ip.To4(); ip4 != nil {
			key := ip4.String()
			if !seen[key] {
				seen[key] = true
				v4 = append(v4, ip4)
			}
			continue
		}
		if ip16 := ip.To16(); ip16 != nil {
			key := ip16.String()
			if !seen[key] {
				seen[key] = true
				v6 = append(v6, ip16)
			}
		}
	}
	return v4, v6
}
