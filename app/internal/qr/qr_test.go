// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package qr

import (
	"strings"
	"testing"
	"unicode/utf8"
)

func TestBCHVectors(t *testing.T) {
	// ISO/IEC 18004 Annex C format info vectors (EC level + mask -> 15-bit masked word).
	if got := formatInfo(LevelL, 0); got != 0x77c4 {
		t.Errorf("formatInfo(L, 0) = %#x, want 0x77c4", got)
	}
	if got := formatInfo(LevelM, 0); got != 0x5412 {
		t.Errorf("formatInfo(M, 0) = %#x, want 0x5412", got)
	}
	if got := formatInfo(LevelM, 5); got != 0x40ce {
		t.Errorf("formatInfo(M, 5) = %#x, want 0x40ce", got)
	}
	// ISO/IEC 18004 Annex D version info vectors for versions 7-10.
	wantVer := map[int]uint32{7: 0x07c94, 8: 0x085bc, 9: 0x09a99, 10: 0x0a4d3}
	for v, want := range wantVer {
		if got := versionInfo(v); got != want {
			t.Errorf("versionInfo(%d) = %#x, want %#x", v, got, want)
		}
	}
}

func TestEncodeRoundTripAllVersions(t *testing.T) {
	samples := []struct {
		level Level
		data  string
		wantV int
	}{
		{LevelM, "", 1},
		{LevelM, "hello", 1},
		{LevelL, strings.Repeat("a", 17), 1},
		{LevelM, strings.Repeat("b", 26), 2},
		{LevelM, strings.Repeat("c", 42), 3},
		{LevelM, strings.Repeat("d", 62), 4},
		{LevelM, strings.Repeat("e", 84), 5},
		{LevelM, "http://192.168.1.50:8667/#token=" + strings.Repeat("ab", 32), 6},
		{LevelM, "https://workstation.tail12345.ts.net/#token=" + strings.Repeat("cd", 32), 7},
		{LevelM, strings.Repeat("f", 152), 8},
		{LevelM, strings.Repeat("g", 180), 9},
		{LevelM, strings.Repeat("h", 213), 10},
		{LevelL, strings.Repeat("i", 271), 10},
	}
	for _, tc := range samples {
		code, err := Encode(tc.data, tc.level)
		if err != nil {
			t.Fatalf("Encode(len=%d, level=%d): %v", len(tc.data), tc.level, err)
		}
		if code.Version != tc.wantV || code.Size != 17+4*tc.wantV {
			t.Fatalf("got version=%d size=%d, want version=%d", code.Version, code.Size, tc.wantV)
		}
		decoded := verifyAndDecode(t, code, tc.level)
		if decoded != tc.data {
			t.Errorf("v%d decoded len=%d != input len=%d", tc.wantV, len(decoded), len(tc.data))
		}
	}
	if _, err := Encode(strings.Repeat("z", 272), LevelL); err != ErrTooLong {
		t.Errorf("oversized input: got %v, want ErrTooLong", err)
	}
}

func TestTerminalAndSVGOutput(t *testing.T) {
	url := "http://192.168.1.50:8667/#token=" + strings.Repeat("01", 32)
	code, err := Encode(url, LevelM)
	if err != nil {
		t.Fatal(err)
	}
	term := code.Terminal()
	lines := strings.Split(strings.TrimSuffix(term, "\n"), "\n")
	if len(lines) == 0 {
		t.Fatal("empty terminal QR")
	}
	wantCols := code.Size + 4
	for i, line := range lines {
		if utf8.RuneCountInString(line) != wantCols {
			t.Fatalf("line %d width=%d, want %d", i, utf8.RuneCountInString(line), wantCols)
		}
	}
	for _, ch := range []string{"▀", "▄", "█", " "} {
		if !strings.Contains(term, ch) {
			t.Errorf("terminal QR missing half-block char %q", ch)
		}
	}
	// Top border line is pure quiet zone (all full blocks).
	if lines[0] != strings.Repeat("█", wantCols) {
		t.Errorf("top quiet zone = %q", lines[0])
	}
	path := code.SVGPath()
	if !strings.HasPrefix(path, "M0 0h7v1h-7z") {
		t.Errorf("SVGPath does not start with top-left finder bar: %q", path[:min(30, len(path))])
	}
}

// verifyAndDecode checks structure, format/version info, RS syndromes, and decodes the Byte-mode payload.
func verifyAndDecode(t *testing.T, code *Code, wantLevel Level) string {
	t.Helper()
	n := code.Size
	if !code.Modules[n-8][8] {
		t.Fatalf("v%d: fixed dark module at (%d,8) is light", code.Version, n-8)
	}
	fmtA, fmtB := readFormatCopies(code.Modules)
	if fmtA != fmtB {
		t.Fatalf("v%d: format copies disagree: %#x vs %#x", code.Version, fmtA, fmtB)
	}
	rawFmt := fmtA ^ 0x5412
	gotEC := (rawFmt >> 13) & 0x3
	mask := int((rawFmt >> 10) & 0x7)
	if gotEC != wantLevel.formatBits() {
		t.Fatalf("v%d: format EC bits = %b, want %b", code.Version, gotEC, wantLevel.formatBits())
	}
	if fmtA != formatInfo(wantLevel, mask) {
		t.Fatalf("v%d: format BCH mismatch: got %#x", code.Version, fmtA)
	}
	if code.Version >= 7 {
		verifyVersionBits(t, code)
	}
	spec := specsL[code.Version-1]
	if wantLevel == LevelM {
		spec = specsM[code.Version-1]
	}
	rawBytes := extractCodewords(code, spec, mask)
	dataBytes := deinterleaveAndCheckRS(t, rawBytes, spec)
	return decodeByteMode(t, dataBytes, spec)
}

func readFormatCopies(mods [][]bool) (uint16, uint16) {
	n := len(mods)
	var a, b uint16
	bit := func(v bool, shift int) uint16 {
		if v {
			return 1 << shift
		}
		return 0
	}
	for i := range 6 {
		a |= bit(mods[8][i], 14-i)
	}
	a |= bit(mods[8][7], 8) | bit(mods[8][8], 7) | bit(mods[7][8], 6)
	for i := range 6 {
		a |= bit(mods[5-i][8], 5-i)
	}
	for i := range 7 {
		b |= bit(mods[n-1-i][8], 14-i)
	}
	for i := range 8 {
		b |= bit(mods[8][n-8+i], 7-i)
	}
	return a, b
}

func verifyVersionBits(t *testing.T, code *Code) {
	t.Helper()
	want := versionInfo(code.Version)
	var bl, tr uint32
	for i := range 18 {
		a := code.Size - 11 + i%3
		b := i / 3
		if code.Modules[a][b] {
			bl |= 1 << i
		}
		if code.Modules[b][a] {
			tr |= 1 << i
		}
	}
	if bl != want || tr != want {
		t.Fatalf("v%d: version bits bl=%#x tr=%#x, want %#x", code.Version, bl, tr, want)
	}
}

func extractCodewords(code *Code, spec versionSpec, mask int) []byte {
	ref := newMatrix(code.Size)
	ref.drawFunctionPatterns(spec)
	totalBytes := spec.dataCodewords() + (spec.g1Blocks+spec.g2Blocks)*spec.ecPerBlk
	out := make([]byte, totalBytes)
	bitIdx := 0
	upward := true
	for right := code.Size - 1; right >= 1; right -= 2 {
		if right == 6 {
			right = 5
		}
		for step := range code.Size {
			r := step
			if upward {
				r = code.Size - 1 - step
			}
			for dx := range 2 {
				c := right - dx
				if ref.isFunc[r][c] || bitIdx >= totalBytes*8 {
					continue
				}
				v := code.Modules[r][c]
				if maskBit(mask, r, c) {
					v = !v
				}
				if v {
					out[bitIdx>>3] |= 1 << (7 - (bitIdx & 7))
				}
				bitIdx++
			}
		}
		upward = !upward
	}
	return out
}

func deinterleaveAndCheckRS(t *testing.T, raw []byte, spec versionSpec) []byte {
	t.Helper()
	totalBlocks := spec.g1Blocks + spec.g2Blocks
	dataBlocks := make([][]byte, totalBlocks)
	for i := range spec.g1Blocks {
		dataBlocks[i] = make([]byte, spec.g1Data)
	}
	for i := range spec.g2Blocks {
		dataBlocks[spec.g1Blocks+i] = make([]byte, spec.g2Data)
	}
	ecBlocks := make([][]byte, totalBlocks)
	for i := range totalBlocks {
		ecBlocks[i] = make([]byte, spec.ecPerBlk)
	}
	maxData := max(spec.g1Data, spec.g2Data)
	pos := 0
	for col := range maxData {
		for _, blk := range dataBlocks {
			if col < len(blk) {
				blk[col] = raw[pos]
				pos++
			}
		}
	}
	for col := range spec.ecPerBlk {
		for _, blk := range ecBlocks {
			blk[col] = raw[pos]
			pos++
		}
	}
	var out []byte
	for b := range totalBlocks {
		checkSyndromes(t, dataBlocks[b], ecBlocks[b])
		out = append(out, dataBlocks[b]...)
	}
	return out
}

func checkSyndromes(t *testing.T, data, ec []byte) {
	t.Helper()
	cw := append(append([]byte(nil), data...), ec...)
	for i := range len(ec) {
		root := gfExp[i]
		acc := byte(0)
		for _, c := range cw {
			acc = gfMul(acc, root) ^ c
		}
		if acc != 0 {
			t.Fatalf("RS syndrome %d = %d, want 0", i, acc)
		}
	}
}

func decodeByteMode(t *testing.T, data []byte, spec versionSpec) string {
	t.Helper()
	bitPos := 0
	readBits := func(w int) int {
		v := 0
		for range w {
			b := (data[bitPos>>3] >> (7 - (bitPos & 7))) & 1
			v = (v << 1) | int(b)
			bitPos++
		}
		return v
	}
	if mode := readBits(4); mode != 0b0100 {
		t.Fatalf("mode = %#b, want 0b0100", mode)
	}
	n := readBits(spec.countBits())
	out := make([]byte, n)
	for i := range n {
		out[i] = byte(readBits(8))
	}
	return string(out)
}
