// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package qr encodes short URLs into ISO/IEC 18004 QR Codes (Byte mode, versions 1-10, EC levels L and M)
// using only the Go standard library.
package qr

// Level selects the ISO/IEC 18004 error-correction level.
type Level int

const (
	// LevelL recovers up to 7% codewords (format indicator 01).
	LevelL Level = iota
	// LevelM recovers up to 15% codewords (format indicator 00).
	LevelM
)

// formatBits returns the 2-bit EC level indicator per ISO/IEC 18004 Table 12.
func (l Level) formatBits() uint16 {
	if l == LevelM {
		return 0b00
	}
	return 0b01
}

type versionSpec struct {
	version   int
	ecPerBlk  int
	g1Blocks  int
	g1Data    int
	g2Blocks  int
	g2Data    int
	alignCols []int
}

func (v versionSpec) size() int { return 17 + 4*v.version }

func (v versionSpec) dataCodewords() int {
	return v.g1Blocks*v.g1Data + v.g2Blocks*v.g2Data
}

func (v versionSpec) countBits() int {
	if v.version >= 10 {
		return 16
	}
	return 8
}

// maxBytes is the maximum Byte-mode payload length for this version and EC level.
func (v versionSpec) maxBytes() int {
	// 4-bit mode + countBits (8 or 16) + 4-bit terminator = 16 or 24 bits (2 or 3 bytes).
	headerBytes := (4 + v.countBits() + 4) / 8
	return v.dataCodewords() - headerBytes
}

// ISO/IEC 18004 Table 9 and Annex E (alignment pattern centers) for Versions 1-10.
var specsL = [10]versionSpec{
	{1, 7, 1, 19, 0, 0, nil},
	{2, 10, 1, 34, 0, 0, []int{6, 18}},
	{3, 15, 1, 55, 0, 0, []int{6, 22}},
	{4, 20, 1, 80, 0, 0, []int{6, 26}},
	{5, 26, 1, 108, 0, 0, []int{6, 30}},
	{6, 18, 2, 68, 0, 0, []int{6, 34}},
	{7, 20, 2, 78, 0, 0, []int{6, 22, 38}},
	{8, 24, 2, 97, 0, 0, []int{6, 24, 42}},
	{9, 30, 2, 116, 0, 0, []int{6, 26, 46}},
	{10, 18, 2, 68, 2, 69, []int{6, 28, 50}},
}

var specsM = [10]versionSpec{
	{1, 10, 1, 16, 0, 0, nil},
	{2, 16, 1, 28, 0, 0, []int{6, 18}},
	{3, 26, 1, 44, 0, 0, []int{6, 22}},
	{4, 18, 2, 32, 0, 0, []int{6, 26}},
	{5, 24, 2, 43, 0, 0, []int{6, 30}},
	{6, 16, 4, 27, 0, 0, []int{6, 34}},
	{7, 18, 4, 31, 0, 0, []int{6, 22, 38}},
	{8, 22, 2, 38, 2, 39, []int{6, 24, 42}},
	{9, 22, 3, 36, 2, 37, []int{6, 26, 46}},
	{10, 26, 4, 43, 1, 44, []int{6, 28, 50}},
}

func selectSpec(n int, level Level) (versionSpec, bool) {
	table := &specsL
	if level == LevelM {
		table = &specsM
	}
	for _, s := range table {
		if n <= s.maxBytes() {
			return s, true
		}
	}
	return versionSpec{}, false
}

// GF(256) arithmetic with QR primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D).
var (
	gfExp [512]byte
	gfLog [256]byte
)

func init() {
	x := 1
	for i := range 255 {
		gfExp[i] = byte(x)
		gfLog[x] = byte(i)
		x <<= 1
		if x&0x100 != 0 {
			x ^= 0x11d
		}
	}
	for i := 255; i < 512; i++ {
		gfExp[i] = gfExp[i-255]
	}
}

func gfMul(a, b byte) byte {
	if a == 0 || b == 0 {
		return 0
	}
	return gfExp[int(gfLog[a])+int(gfLog[b])]
}

// rsGenerator returns the monic degree-n generator polynomial (omitting the leading 1).
func rsGenerator(degree int) []byte {
	gen := make([]byte, degree)
	gen[degree-1] = 1
	root := byte(1)
	for range degree {
		for j := range degree {
			gen[j] = gfMul(gen[j], root)
			if j+1 < degree {
				gen[j] ^= gen[j+1]
			}
		}
		root = gfMul(root, 2)
	}
	return gen
}

// rsRemainder computes the Reed-Solomon error-correction bytes for data using gen.
func rsRemainder(data, gen []byte) []byte {
	rem := make([]byte, len(gen))
	for _, b := range data {
		factor := b ^ rem[0]
		copy(rem, rem[1:])
		rem[len(rem)-1] = 0
		for i, coef := range gen {
			rem[i] ^= gfMul(coef, factor)
		}
	}
	return rem
}

// formatInfo computes the 15-bit BCH(15,5) format word XORed with 0x5412 (ISO/IEC 18004 Annex C).
func formatInfo(level Level, mask int) uint16 {
	data := (level.formatBits() << 3) | uint16(mask&0x7)
	rem := data << 10
	for i := 14; i >= 10; i-- {
		if rem&(1<<i) != 0 {
			rem ^= 0x537 << (i - 10)
		}
	}
	return ((data << 10) | rem) ^ 0x5412
}

// versionInfo computes the 18-bit BCH(18,6) version word for versions >= 7 (ISO/IEC 18004 Annex D).
func versionInfo(version int) uint32 {
	rem := uint32(version) << 12
	for i := 17; i >= 12; i-- {
		if rem&(1<<i) != 0 {
			rem ^= 0x1f25 << (i - 12)
		}
	}
	return (uint32(version) << 12) | rem
}
