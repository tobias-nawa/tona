// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

// Package mdns implements a lean, zero-dependency RFC 6762/6763 multicast DNS responder
// advertising _tona._tcp.local. on LAN interfaces for iOS Bonjour and Android NSD auto-discovery.
package mdns

import (
	"encoding/binary"
	"errors"
	"net"
	"strings"
)

// Standard mDNS / DNS-SD wire constants (RFC 1035, RFC 6762, RFC 6763).
const (
	MulticastIPv4     = "224.0.0.251"
	MulticastPort     = 5353
	ServiceType       = "_tona._tcp.local."
	MetaServiceType   = "_services._dns-sd._udp.local."
	DefaultHostTTL    = uint32(120)
	DefaultServiceTTL = uint32(4500)

	TypeA    = uint16(1)
	TypePTR  = uint16(12)
	TypeTXT  = uint16(16)
	TypeAAAA = uint16(28)
	TypeSRV  = uint16(33)
	TypeANY  = uint16(255)

	ClassIN         = uint16(1)
	ClassCacheFlush = uint16(0x8001)
	ClassUnicastBit = uint16(0x8000)

	flagResponseAA        = uint16(0x8400)
	maxNameJumps          = 16
	maxNameBytes          = 255
	maxLabelBytes         = 63
	maxQueryQuestions     = 16
	maxQueryNameBytes     = 1024
	maxLegacyUnicastBytes = 1472 // Ethernet MTU (1500) - IPv4 (20) - UDP (8) per RFC 6762 section 6.7
)

// Config describes the DNS-SD service advertised by the mDNS responder.
type Config struct {
	Instance string   // single DNS label, e.g. "Tona" or "Tona (workstation)"
	Service  string   // defaults to "_tona._tcp.local."
	Host     string   // e.g. "workstation.local."
	Port     uint16   // bound TCP port
	IPs      []net.IP // non-loopback LAN IPv4/IPv6 addresses
	TXT      []string // TXT key=value pairs, e.g. "path=/", "version=1"
}

// Question is one decoded DNS query question.
type Question struct {
	Name    string
	Type    uint16
	Class   uint16
	Unicast bool
}

// ResourceRecord is one DNS answer or additional record to serialize.
type ResourceRecord struct {
	Name  string
	Type  uint16
	Class uint16
	TTL   uint32
	RData []byte
}

// PacketHeader holds the 12-byte DNS message header.
type PacketHeader struct {
	ID      uint16
	Flags   uint16
	QDCount uint16
	ANCount uint16
	NSCount uint16
	ARCount uint16
}

// Responder matches incoming mDNS queries and builds RFC 6762/6763 wire responses.
type Responder struct {
	instanceFQDN string
	serviceFQDN  string
	hostFQDN     string
	port         uint16
	ipv4s        []net.IP
	ipv6s        []net.IP
	txt          []string
}

// NewResponder validates and normalizes cfg into a packet Responder.
func NewResponder(cfg Config) (*Responder, error) {
	if cfg.Port == 0 {
		return nil, errors.New("mdns: port must be non-zero")
	}
	service := canonicalFQDN(cfg.Service)
	if service == "" {
		service = ServiceType
	}
	instLabel := sanitizeLabel(cfg.Instance, "Tona")
	hostFQDN := TargetHostFQDN(cfg.Host)
	ipv4s, ipv6s := filterLANIPs(cfg.IPs)
	if len(ipv4s) == 0 && len(ipv6s) == 0 {
		return nil, errors.New("mdns: at least one non-loopback IP is required")
	}
	txt := cfg.TXT
	if len(txt) == 0 {
		txt = []string{"path=/", "version=1"}
	}
	return &Responder{
		instanceFQDN: instLabel + "." + service,
		serviceFQDN:  service,
		hostFQDN:     hostFQDN,
		port:         cfg.Port,
		ipv4s:        ipv4s,
		ipv6s:        ipv6s,
		txt:          append([]string(nil), txt...),
	}, nil
}

// InstanceFQDN returns the full DNS-SD instance name (for example "Tona._tona._tcp.local.").
func (r *Responder) InstanceFQDN() string { return r.instanceFQDN }

// HostFQDN returns the Tona-scoped advertised mDNS target host name (for example "tona-workstation.local.").
func (r *Responder) HostFQDN() string { return r.hostFQDN }

// AnnouncePacket builds an unsolicited RFC 6762 announcement with normal TTLs.
func (r *Responder) AnnouncePacket() []byte {
	return BuildResponse(0, r.allRecords(false), nil)
}

// GoodbyePacket builds an unsolicited RFC 6762 goodbye announcement with TTL=0.
// Only Tona service records and the Tona-scoped host target are withdrawn, never the OS hostname.
func (r *Responder) GoodbyePacket() []byte {
	return BuildResponse(0, r.allRecords(true), nil)
}

// BuildReply inspects an incoming DNS query packet from standard mDNS port 5353 and returns a matching response.
// ok is false when pkt is not a standard query or asks for unrelated names/types.
func (r *Responder) BuildReply(pkt []byte) (reply []byte, unicast bool, ok bool) {
	return r.BuildReplyForSource(pkt, MulticastPort)
}

// BuildReplyForSource inspects an incoming DNS query from srcPort and returns a matching mDNS response.
// Queries from a non-5353 source port without the QU bit receive an RFC 6762 section 6.7 legacy unicast reply:
// echoed query ID, question section included, and cache-flush bits cleared.
func (r *Responder) BuildReplyForSource(pkt []byte, srcPort int) (reply []byte, unicast bool, ok bool) {
	hdr, questions, err := ParseQuery(pkt)
	if err != nil || len(questions) == 0 {
		return nil, false, false
	}
	var matchedQuestions []Question
	var answers, additionals []ResourceRecord
	wantUnicast := false
	for _, q := range questions {
		if q.Class != ClassIN && q.Class != TypeANY {
			continue
		}
		ans, add := r.matchQuestion(q)
		if len(ans) > 0 {
			matchedQuestions = append(matchedQuestions, q)
			answers = append(answers, ans...)
			additionals = append(additionals, add...)
			if q.Unicast {
				wantUnicast = true
			}
		}
	}
	if len(answers) == 0 {
		return nil, false, false
	}
	answers = dedupRecords(answers)
	additionals = dedupAdditionals(answers, additionals)
	legacyUnicast := srcPort != 0 && srcPort != MulticastPort && !wantUnicast
	if legacyUnicast {
		matchedQuestions = dedupQuestions(matchedQuestions)
		clearCacheFlush(answers)
		clearCacheFlush(additionals)
		return BuildResponseWithQuestions(hdr.ID, matchedQuestions, answers, additionals), true, true
	}
	respID := uint16(0)
	if wantUnicast {
		respID = hdr.ID
	}
	return BuildResponse(respID, answers, additionals), wantUnicast, true
}

func clearCacheFlush(recs []ResourceRecord) {
	for i := range recs {
		recs[i].Class &^= ClassUnicastBit
	}
}

func (r *Responder) matchQuestion(q Question) (answers, additionals []ResourceRecord) {
	name := strings.ToLower(q.Name)
	switch {
	case name == MetaServiceType && (q.Type == TypePTR || q.Type == TypeANY):
		return []ResourceRecord{r.metaPTRRecord(DefaultServiceTTL)}, nil
	case name == strings.ToLower(r.serviceFQDN) && (q.Type == TypePTR || q.Type == TypeANY):
		ans := []ResourceRecord{r.ptrRecord(DefaultServiceTTL)}
		add := append([]ResourceRecord{r.srvRecord(DefaultHostTTL), r.txtRecord(DefaultServiceTTL)}, r.addrRecords(DefaultHostTTL)...)
		return ans, add
	case name == strings.ToLower(r.instanceFQDN):
		return r.matchInstanceQuestion(q.Type)
	case name == strings.ToLower(r.hostFQDN):
		return r.matchHostQuestion(q.Type), nil
	default:
		return nil, nil
	}
}

func (r *Responder) matchInstanceQuestion(qtype uint16) (answers, additionals []ResourceRecord) {
	switch qtype {
	case TypeSRV:
		return []ResourceRecord{r.srvRecord(DefaultHostTTL)}, r.addrRecords(DefaultHostTTL)
	case TypeTXT:
		return []ResourceRecord{r.txtRecord(DefaultServiceTTL)}, nil
	case TypeANY:
		return []ResourceRecord{r.srvRecord(DefaultHostTTL), r.txtRecord(DefaultServiceTTL)}, r.addrRecords(DefaultHostTTL)
	default:
		return nil, nil
	}
}

func (r *Responder) matchHostQuestion(qtype uint16) []ResourceRecord {
	switch qtype {
	case TypeA:
		return r.aRecords(DefaultHostTTL)
	case TypeAAAA:
		return r.aaaaRecords(DefaultHostTTL)
	case TypeANY:
		return r.addrRecords(DefaultHostTTL)
	default:
		return nil
	}
}

func (r *Responder) allRecords(goodbye bool) []ResourceRecord {
	srvTTL, svcTTL := DefaultHostTTL, DefaultServiceTTL
	if goodbye {
		srvTTL, svcTTL = 0, 0
	}
	recs := []ResourceRecord{
		r.ptrRecord(svcTTL),
		r.srvRecord(srvTTL),
		r.txtRecord(svcTTL),
	}
	return append(recs, r.addrRecords(srvTTL)...)
}

func (r *Responder) metaPTRRecord(ttl uint32) ResourceRecord {
	return ResourceRecord{
		Name:  MetaServiceType,
		Type:  TypePTR,
		Class: ClassIN,
		TTL:   ttl,
		RData: encodeName(r.serviceFQDN),
	}
}

func (r *Responder) ptrRecord(ttl uint32) ResourceRecord {
	return ResourceRecord{
		Name:  r.serviceFQDN,
		Type:  TypePTR,
		Class: ClassIN,
		TTL:   ttl,
		RData: encodeName(r.instanceFQDN),
	}
}

func (r *Responder) srvRecord(ttl uint32) ResourceRecord {
	target := encodeName(r.hostFQDN)
	rdata := make([]byte, 6+len(target))
	binary.BigEndian.PutUint16(rdata[4:6], r.port)
	copy(rdata[6:], target)
	return ResourceRecord{
		Name:  r.instanceFQDN,
		Type:  TypeSRV,
		Class: ClassCacheFlush,
		TTL:   ttl,
		RData: rdata,
	}
}

func (r *Responder) txtRecord(ttl uint32) ResourceRecord {
	var rdata []byte
	for _, kv := range r.txt {
		if len(kv) > 255 {
			kv = kv[:255]
		}
		rdata = append(rdata, byte(len(kv)))
		rdata = append(rdata, kv...)
	}
	if len(rdata) == 0 {
		rdata = []byte{0}
	}
	return ResourceRecord{
		Name:  r.instanceFQDN,
		Type:  TypeTXT,
		Class: ClassCacheFlush,
		TTL:   ttl,
		RData: rdata,
	}
}

func (r *Responder) addrRecords(ttl uint32) []ResourceRecord {
	return append(r.aRecords(ttl), r.aaaaRecords(ttl)...)
}

func (r *Responder) aRecords(ttl uint32) []ResourceRecord {
	out := make([]ResourceRecord, 0, len(r.ipv4s))
	for _, ip := range r.ipv4s {
		out = append(out, ResourceRecord{
			Name:  r.hostFQDN,
			Type:  TypeA,
			Class: ClassCacheFlush,
			TTL:   ttl,
			RData: append([]byte(nil), ip...),
		})
	}
	return out
}

func (r *Responder) aaaaRecords(ttl uint32) []ResourceRecord {
	out := make([]ResourceRecord, 0, len(r.ipv6s))
	for _, ip := range r.ipv6s {
		out = append(out, ResourceRecord{
			Name:  r.hostFQDN,
			Type:  TypeAAAA,
			Class: ClassCacheFlush,
			TTL:   ttl,
			RData: append([]byte(nil), ip...),
		})
	}
	return out
}
