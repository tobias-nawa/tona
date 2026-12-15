// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package notes

import (
	"strings"
	"sync"
)

const (
	hangulSBase  = 0xAC00
	hangulLBase  = 0x1100
	hangulVBase  = 0x1161
	hangulTBase  = 0x11A7
	hangulLCount = 19
	hangulVCount = 21
	hangulTCount = 28
	hangulNCount = hangulVCount * hangulTCount
	hangulSCount = hangulLCount * hangulNCount
	nfcExclBit   = 0x80000000
)

type nfcMaps struct {
	ccc     map[rune]uint8
	decomp1 map[rune]rune
	decomp2 map[rune][2]rune
	comp    map[uint64]rune
}

var (
	nfcOnce sync.Once
	nfcData nfcMaps
)

func getNFCMaps() *nfcMaps {
	nfcOnce.Do(buildNFCMaps)
	return &nfcData
}

func buildNFCMaps() {
	m := nfcMaps{
		ccc:     make(map[rune]uint8, 1024),
		decomp1: make(map[rune]rune, len(nfcDecomp1)/2),
		decomp2: make(map[rune][2]rune, len(nfcDecomp2)/3),
		comp:    make(map[uint64]rune, len(nfcDecomp2)/3),
	}
	for i := 0; i+2 < len(nfcCCC); i += 3 {
		for cp := nfcCCC[i]; cp <= nfcCCC[i+1]; cp++ {
			m.ccc[rune(cp)] = uint8(nfcCCC[i+2])
		}
	}
	for i := 0; i+1 < len(nfcDecomp1); i += 2 {
		m.decomp1[rune(nfcDecomp1[i])] = rune(nfcDecomp1[i+1])
	}
	for i := 0; i+2 < len(nfcDecomp2); i += 3 {
		raw := nfcDecomp2[i]
		cp := rune(raw &^ nfcExclBit)
		a, b := rune(nfcDecomp2[i+1]), rune(nfcDecomp2[i+2])
		m.decomp2[cp] = [2]rune{a, b}
		if raw&nfcExclBit == 0 {
			m.comp[compKey(a, b)] = cp
		}
	}
	nfcData = m
}

func compKey(a, b rune) uint64 {
	return (uint64(uint32(a)) << 32) | uint64(uint32(b))
}

func isASCII(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] >= 0x80 {
			return false
		}
	}
	return true
}

// NormalizeNFC returns the Unicode Normalization Form C (UAX #15) of s.
// Pure ASCII strings are returned unchanged without allocating.
func NormalizeNFC(s string) string {
	if isASCII(s) {
		return s
	}
	m := getNFCMaps()
	buf := make([]rune, 0, len(s))
	for _, r := range s {
		appendDecomposed(&buf, r, m)
	}
	orderCombining(buf, m)
	buf = composeCanonical(buf, m)
	return string(buf)
}

func appendDecomposed(buf *[]rune, r rune, m *nfcMaps) {
	if r >= hangulSBase && r < hangulSBase+hangulSCount {
		sIdx := r - hangulSBase
		*buf = append(*buf, hangulLBase+sIdx/hangulNCount, hangulVBase+(sIdx%hangulNCount)/hangulTCount)
		if t := sIdx % hangulTCount; t != 0 {
			*buf = append(*buf, hangulTBase+t)
		}
		return
	}
	if target, ok := m.decomp1[r]; ok {
		appendDecomposed(buf, target, m)
		return
	}
	if pair, ok := m.decomp2[r]; ok {
		appendDecomposed(buf, pair[0], m)
		appendDecomposed(buf, pair[1], m)
		return
	}
	*buf = append(*buf, r)
}

func orderCombining(buf []rune, m *nfcMaps) {
	for i := 1; i < len(buf); i++ {
		c := m.ccc[buf[i]]
		if c == 0 {
			continue
		}
		r := buf[i]
		j := i - 1
		for j >= 0 && m.ccc[buf[j]] > c {
			buf[j+1] = buf[j]
			j--
		}
		buf[j+1] = r
	}
}

func composeCanonical(buf []rune, m *nfcMaps) []rune {
	outLen := 0
	starterIdx := -1
	var lastCCC uint8
	for _, ch := range buf {
		ccc := m.ccc[ch]
		if starterIdx >= 0 && (lastCCC < ccc || lastCCC == 0) {
			if composed, ok := composePair(buf[starterIdx], ch, m); ok {
				buf[starterIdx] = composed
				continue
			}
		}
		if ccc == 0 {
			starterIdx = outLen
			lastCCC = 0
		} else {
			lastCCC = ccc
		}
		buf[outLen] = ch
		outLen++
	}
	return buf[:outLen]
}

func composePair(a, b rune, m *nfcMaps) (rune, bool) {
	if a >= hangulLBase && a < hangulLBase+hangulLCount && b >= hangulVBase && b < hangulVBase+hangulVCount {
		lIdx := a - hangulLBase
		vIdx := b - hangulVBase
		return hangulSBase + (lIdx*hangulVCount+vIdx)*hangulTCount, true
	}
	if a >= hangulSBase && a < hangulSBase+hangulSCount && (a-hangulSBase)%hangulTCount == 0 {
		if b > hangulTBase && b < hangulTBase+hangulTCount {
			return a + (b - hangulTBase), true
		}
	}
	c, ok := m.comp[compKey(a, b)]
	return c, ok
}

// NamesEqual reports whether two page names collide on disk: equal after NFC normalization and without case.
func NamesEqual(a, b string) bool { return equalFoldNFC(a, b) }

func equalFoldNFC(a, b string) bool {
	return strings.EqualFold(NormalizeNFC(a), NormalizeNFC(b))
}
