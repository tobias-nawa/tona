// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

// Package sync implements base-62 fractional indexing and offline-first delta sync protocol types.
package sync

import (
	"math/big"
	"strings"
)

// Alphabet lists the 62 ASCII-sorted digits (0-9, A-Z, a-z) used for lexicographical fractional keys.
const Alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

const (
	base       = len(Alphabet) // 62
	midDigit   = base / 2      // 31 ('V')
	maxKeyLen  = 4096
	zeroDigit  = '0'
	maxCharVal = base - 1 // 61 ('z')
)

// Valid reports whether key is a non-empty canonical base-62 fractional index (no trailing '0').
func Valid(key string) bool {
	if len(key) == 0 || len(key) > maxKeyLen {
		return false
	}
	if key[len(key)-1] == zeroDigit {
		return false
	}
	for i := 0; i < len(key); i++ {
		if digitValue(key[i]) < 0 {
			return false
		}
	}
	return true
}

// Between returns the deterministic lexicographical midpoint strictly between prev and next.
// Pass "" for prev to insert before next, "" for next to insert after prev, or both "" for the initial midpoint.
// Returns "" if either non-empty bound is invalid, if prev >= next, or if the midpoint would exceed maxKeyLen.
func Between(prev, next string) string {
	if prev != "" && !Valid(prev) {
		return ""
	}
	if next != "" && !Valid(next) {
		return ""
	}
	if prev != "" && next != "" && prev >= next {
		return ""
	}
	var out strings.Builder
	unbounded := next == ""
	for i := 0; i < maxKeyLen; i++ {
		a := digitAt(prev, i)
		b := base
		if !unbounded {
			b = digitAt(next, i)
		}
		if a == b {
			out.WriteByte(Alphabet[a])
			continue
		}
		if b-a > 1 {
			mid := (a + b) / 2
			out.WriteByte(Alphabet[mid])
			return out.String()
		}
		// Adjacent digits (b == a+1): emit a and subdivide the tail strictly above prev[i+1:].
		out.WriteByte(Alphabet[a])
		unbounded = true
	}
	return ""
}

// Initial returns n evenly spaced, strictly ascending fractional keys.
func Initial(n int) []string {
	if n <= 0 {
		return []string{}
	}
	if n == 1 {
		return []string{string(Alphabet[midDigit])}
	}
	width := 1
	space := big.NewInt(int64(base))
	limit := big.NewInt(int64(n + 1))
	baseBig := big.NewInt(int64(base))
	for space.Cmp(limit) <= 0 {
		width++
		space.Mul(space, baseBig)
	}
	denom := big.NewInt(int64(n + 1))
	out := make([]string, n)
	val := new(big.Int)
	for i := 0; i < n; i++ {
		val.SetInt64(int64(i + 1))
		val.Mul(val, space)
		val.Div(val, denom)
		out[i] = encodeFixedTrimmed(val, width)
	}
	return out
}

func encodeFixedTrimmed(v *big.Int, width int) string {
	buf := make([]byte, width)
	tmp := new(big.Int).Set(v)
	rem := new(big.Int)
	baseBig := big.NewInt(int64(base))
	for i := width - 1; i >= 0; i-- {
		tmp.QuoRem(tmp, baseBig, rem)
		buf[i] = Alphabet[rem.Int64()]
	}
	end := width
	for end > 0 && buf[end-1] == zeroDigit {
		end--
	}
	return string(buf[:end])
}

func digitAt(s string, i int) int {
	if i >= len(s) {
		return 0
	}
	return digitValue(s[i])
}

func digitValue(c byte) int {
	switch {
	case c >= '0' && c <= '9':
		return int(c - '0')
	case c >= 'A' && c <= 'Z':
		return int(c-'A') + 10
	case c >= 'a' && c <= 'z':
		return int(c-'a') + 36
	default:
		return -1
	}
}
