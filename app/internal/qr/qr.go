// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package qr

import (
	"errors"
	"fmt"
	"strings"
)

// ErrTooLong is returned when the input exceeds Version 10 capacity at the requested EC level.
var ErrTooLong = errors.New("qr: input too long for versions 1-10")

// Code is an encoded QR Code matrix where Modules[row][col] is true for dark modules.
type Code struct {
	Version int
	Size    int
	Modules [][]bool
}

// Encode encodes data in ISO/IEC 18004 Byte mode at the requested error-correction level (L or M).
func Encode(data string, level Level) (*Code, error) {
	spec, ok := selectSpec(len(data), level)
	if !ok {
		return nil, ErrTooLong
	}
	codewords := buildCodewords([]byte(data), spec)
	m := newMatrix(spec.size())
	m.drawFunctionPatterns(spec)
	m.placeData(codewords)
	bestMask := m.pickBestMask(level)
	m.applyMask(bestMask)
	m.drawFormat(level, bestMask)
	return &Code{Version: spec.version, Size: spec.size(), Modules: m.mods}, nil
}

// Terminal renders a compact UTF-8 half-block QR string with a 2-module quiet zone.
// Light modules use full/half blocks and dark modules use space so dark terminals display dark-on-light directly,
// matching qrencode -t UTF8; modern phone cameras scan both polarities cleanly.
func (c *Code) Terminal() string {
	const border = 2
	total := c.Size + 2*border
	isLight := func(r, col int) bool {
		mr, mc := r-border, col-border
		if mr < 0 || mr >= c.Size || mc < 0 || mc >= c.Size {
			return true
		}
		return !c.Modules[mr][mc]
	}
	var b strings.Builder
	for r := 0; r < total; r += 2 {
		for col := range total {
			top := isLight(r, col)
			bot := r+1 >= total || isLight(r+1, col)
			b.WriteRune(halfBlock(top, bot))
		}
		b.WriteByte('\n')
	}
	return b.String()
}

func halfBlock(top, bot bool) rune {
	switch {
	case top && bot:
		return '█'
	case top && !bot:
		return '▀'
	case !top && bot:
		return '▄'
	default:
		return ' '
	}
}

// SVGPath returns an SVG path data string covering all dark modules in unit coordinates (0..Size).
func (c *Code) SVGPath() string {
	var b strings.Builder
	for r, row := range c.Modules {
		col := 0
		for col < len(row) {
			if !row[col] {
				col++
				continue
			}
			start := col
			for col < len(row) && row[col] {
				col++
			}
			fmt.Fprintf(&b, "M%d %dh%dv1h-%dz", start, r, col-start, col-start)
		}
	}
	return b.String()
}

// buildCodewords builds the Byte-mode bit stream, splits into RS blocks, and interleaves data + EC codewords.
func buildCodewords(raw []byte, spec versionSpec) []byte {
	data := makeDataCodewords(raw, spec)
	gen := rsGenerator(spec.ecPerBlk)
	totalBlocks := spec.g1Blocks + spec.g2Blocks
	dataBlocks := make([][]byte, 0, totalBlocks)
	ecBlocks := make([][]byte, 0, totalBlocks)
	off := 0
	appendGroup := func(count, size int) {
		for range count {
			blk := data[off : off+size]
			off += size
			dataBlocks = append(dataBlocks, blk)
			ecBlocks = append(ecBlocks, rsRemainder(blk, gen))
		}
	}
	appendGroup(spec.g1Blocks, spec.g1Data)
	appendGroup(spec.g2Blocks, spec.g2Data)
	return interleave(dataBlocks, ecBlocks)
}

func makeDataCodewords(raw []byte, spec versionSpec) []byte {
	capBytes := spec.dataCodewords()
	bits := make([]byte, 0, capBytes*8)
	appendBits := func(val, width int) {
		for i := width - 1; i >= 0; i-- {
			bits = append(bits, byte((val>>i)&1))
		}
	}
	appendBits(0b0100, 4) // Byte mode indicator
	appendBits(len(raw), spec.countBits())
	for _, b := range raw {
		appendBits(int(b), 8)
	}
	// Up to 4 terminator zero bits, then zero-pad to byte boundary.
	for range 4 {
		if len(bits) >= capBytes*8 {
			break
		}
		bits = append(bits, 0)
	}
	for len(bits)%8 != 0 {
		bits = append(bits, 0)
	}
	out := make([]byte, 0, capBytes)
	for i := 0; i < len(bits); i += 8 {
		var v byte
		for j := range 8 {
			v = (v << 1) | bits[i+j]
		}
		out = append(out, v)
	}
	pad := [2]byte{0xec, 0x11}
	for i := 0; len(out) < capBytes; i++ {
		out = append(out, pad[i&1])
	}
	return out
}

func interleave(dataBlocks, ecBlocks [][]byte) []byte {
	maxData := 0
	for _, b := range dataBlocks {
		if len(b) > maxData {
			maxData = len(b)
		}
	}
	out := make([]byte, 0, len(dataBlocks)*(maxData+len(ecBlocks[0])))
	for i := range maxData {
		for _, b := range dataBlocks {
			if i < len(b) {
				out = append(out, b[i])
			}
		}
	}
	for i := range len(ecBlocks[0]) {
		for _, b := range ecBlocks {
			out = append(out, b[i])
		}
	}
	return out
}

type matrix struct {
	size   int
	mods   [][]bool
	isFunc [][]bool
}

func newMatrix(size int) *matrix {
	mods := make([][]bool, size)
	fn := make([][]bool, size)
	for r := range size {
		mods[r] = make([]bool, size)
		fn[r] = make([]bool, size)
	}
	return &matrix{size: size, mods: mods, isFunc: fn}
}

func (m *matrix) setFunc(r, c int, dark bool) {
	if r >= 0 && r < m.size && c >= 0 && c < m.size {
		m.mods[r][c] = dark
		m.isFunc[r][c] = true
	}
}

func (m *matrix) drawFunctionPatterns(spec versionSpec) {
	// Timing patterns first so finder separators overwrite corners cleanly.
	for i := range m.size {
		m.setFunc(6, i, i%2 == 0)
		m.setFunc(i, 6, i%2 == 0)
	}
	m.drawFinder(3, 3)
	m.drawFinder(3, m.size-4)
	m.drawFinder(m.size-4, 3)
	m.drawAlignments(spec.alignCols)
	// Reserve format info cells and set the fixed dark module at (size-8, 8).
	m.drawFormat(LevelL, 0)
	m.setFunc(m.size-8, 8, true)
	if spec.version >= 7 {
		m.drawVersion(spec.version)
	}
}

func (m *matrix) drawFinder(cr, cc int) {
	for dr := -4; dr <= 4; dr++ {
		for dc := -4; dc <= 4; dc++ {
			dist := max(absInt(dr), absInt(dc))
			dark := dist != 2 && dist != 4
			m.setFunc(cr+dr, cc+dc, dark)
		}
	}
}

func (m *matrix) drawAlignments(pos []int) {
	for _, r := range pos {
		for _, c := range pos {
			if m.overlapsFinder(r, c) {
				continue
			}
			for dr := -2; dr <= 2; dr++ {
				for dc := -2; dc <= 2; dc++ {
					m.setFunc(r+dr, c+dc, max(absInt(dr), absInt(dc)) != 1)
				}
			}
		}
	}
}

func (m *matrix) overlapsFinder(r, c int) bool {
	return (r < 9 && c < 9) || (r < 9 && c > m.size-9) || (r > m.size-9 && c < 9)
}

func (m *matrix) drawFormat(level Level, mask int) {
	bits := formatInfo(level, mask)
	bit := func(i int) bool { return (bits>>i)&1 != 0 }
	// Top-left horizontal & vertical strips (ISO/IEC 18004 Figure 25).
	for i := range 6 {
		m.setFunc(8, i, bit(14-i))
	}
	m.setFunc(8, 7, bit(8))
	m.setFunc(8, 8, bit(7))
	m.setFunc(7, 8, bit(6))
	for i := range 6 {
		m.setFunc(5-i, 8, bit(5-i))
	}
	// Bottom-left vertical (bits 14..8) and top-right horizontal (bits 7..0).
	for i := range 7 {
		m.setFunc(m.size-1-i, 8, bit(14-i))
	}
	for i := range 8 {
		m.setFunc(8, m.size-8+i, bit(7-i))
	}
}

func (m *matrix) drawVersion(version int) {
	bits := versionInfo(version)
	for i := range 18 {
		dark := (bits>>i)&1 != 0
		a := m.size - 11 + i%3
		b := i / 3
		m.setFunc(a, b, dark)
		m.setFunc(b, a, dark)
	}
}

func (m *matrix) placeData(codewords []byte) {
	bitIdx := 0
	totalBits := len(codewords) * 8
	upward := true
	for right := m.size - 1; right >= 1; right -= 2 {
		if right == 6 {
			right = 5
		}
		for step := range m.size {
			r := step
			if upward {
				r = m.size - 1 - step
			}
			for dx := range 2 {
				c := right - dx
				if m.isFunc[r][c] {
					continue
				}
				if bitIdx < totalBits {
					m.mods[r][c] = (codewords[bitIdx>>3]>>(7-(bitIdx&7)))&1 != 0
					bitIdx++
				}
			}
		}
		upward = !upward
	}
}

func (m *matrix) applyMask(mask int) {
	for r := range m.size {
		for c := range m.size {
			if !m.isFunc[r][c] && maskBit(mask, r, c) {
				m.mods[r][c] = !m.mods[r][c]
			}
		}
	}
}

func maskBit(mask, r, c int) bool {
	switch mask {
	case 0:
		return (r+c)%2 == 0
	case 1:
		return r%2 == 0
	case 2:
		return c%3 == 0
	case 3:
		return (r+c)%3 == 0
	case 4:
		return (r/2+c/3)%2 == 0
	case 5:
		return (r*c)%2+(r*c)%3 == 0
	case 6:
		return ((r*c)%2+(r*c)%3)%2 == 0
	default:
		return ((r+c)%2+(r*c)%3)%2 == 0
	}
}

func (m *matrix) pickBestMask(level Level) int {
	bestMask := 0
	bestScore := int(^uint(0) >> 1)
	for mask := range 8 {
		m.applyMask(mask)
		m.drawFormat(level, mask)
		score := m.penalty()
		m.applyMask(mask) // XOR is self-inverse
		if score < bestScore {
			bestScore = score
			bestMask = mask
		}
	}
	return bestMask
}

// penalty scores the masked matrix per ISO/IEC 18004 Section 7.8.3.1 (rules N1..N4).
func (m *matrix) penalty() int {
	return m.penaltyLines() + m.penaltyBlocks() + m.penaltyBalance()
}

func (m *matrix) penaltyLines() int {
	score := 0
	for i := range m.size {
		score += linePenalty(m.size, func(j int) bool { return m.mods[i][j] })
		score += linePenalty(m.size, func(j int) bool { return m.mods[j][i] })
	}
	return score
}

func linePenalty(n int, at func(int) bool) int {
	score := 0
	runColor := false
	runLen := 0
	var window uint16
	for i := range n {
		cur := at(i)
		if i > 0 && cur == runColor {
			runLen++
			if runLen == 5 {
				score += 3
			} else if runLen > 5 {
				score++
			}
		} else {
			runColor = cur
			runLen = 1
		}
		window = ((window << 1) & 0x7ff)
		if cur {
			window |= 1
		}
		// Finder-like 11-module patterns: 10111010000 (0x5d0) and 00001011101 (0x05d).
		if i >= 10 && (window == 0x5d0 || window == 0x05d) {
			score += 40
		}
	}
	return score
}

func (m *matrix) penaltyBlocks() int {
	score := 0
	for r := range m.size - 1 {
		for c := range m.size - 1 {
			v := m.mods[r][c]
			if v == m.mods[r][c+1] && v == m.mods[r+1][c] && v == m.mods[r+1][c+1] {
				score += 3
			}
		}
	}
	return score
}

func (m *matrix) penaltyBalance() int {
	dark := 0
	for r := range m.size {
		for c := range m.size {
			if m.mods[r][c] {
				dark++
			}
		}
	}
	total := m.size * m.size
	k := absInt(dark*20-total*10) / total
	return k * 10
}

func absInt(x int) int {
	if x < 0 {
		return -x
	}
	return x
}
