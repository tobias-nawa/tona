// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"encoding/binary"
	"strings"
	"unicode/utf16"
	"unicode/utf8"
)

const textSniffBytes = 8192

var win1252Table = [32]rune{
	0x20AC, 0x0081, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021,
	0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0x008D, 0x017D, 0x008F,
	0x0090, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
	0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x009D, 0x017E, 0x0178,
}

func decodeWin1252Byte(b byte) rune {
	if b >= 0x80 && b <= 0x9F {
		return win1252Table[b-0x80]
	}
	return rune(b)
}

func decodeWin1252Bytes(data []byte) string {
	var sb strings.Builder
	sb.Grow(len(data))
	for _, b := range data {
		sb.WriteRune(decodeWin1252Byte(b))
	}
	return sb.String()
}

// HasUTF16BOM reports whether data starts with a UTF-16 LE or UTF-16 BE byte-order mark.
func HasUTF16BOM(data []byte) bool {
	if len(data) < 2 {
		return false
	}
	return (data[0] == 0xFF && data[1] == 0xFE) || (data[0] == 0xFE && data[1] == 0xFF)
}

func decodeUTF16(data []byte, order binary.ByteOrder) string {
	n := len(data) / 2
	u16 := make([]uint16, n)
	for i := 0; i < n; i++ {
		u16[i] = order.Uint16(data[i*2 : i*2+2])
	}
	return string(utf16.Decode(u16))
}

// DecodeTextBytes decodes UTF-8 (stripping any UTF-8 BOM), UTF-16 LE/BE with BOM, or Windows-1252 / ISO-8859-1
// legacy text bytes into valid UTF-8 without external dependencies.
func DecodeTextBytes(data []byte) string {
	if len(data) == 0 {
		return ""
	}
	if len(data) >= 2 && data[0] == 0xFF && data[1] == 0xFE {
		return decodeUTF16(data[2:], binary.LittleEndian)
	}
	if len(data) >= 2 && data[0] == 0xFE && data[1] == 0xFF {
		return decodeUTF16(data[2:], binary.BigEndian)
	}
	clean := bytes.TrimPrefix(data, []byte{0xEF, 0xBB, 0xBF})
	if utf8.Valid(clean) {
		return string(clean)
	}
	return decodeWin1252Bytes(clean)
}

// LooksLikeText sniffs up to the first 8 KiB of data to distinguish plain text and source code from binary files.
func LooksLikeText(data []byte) bool {
	if len(data) == 0 {
		return false
	}
	if HasUTF16BOM(data) {
		return len(data) >= 4
	}
	sample := data
	if len(sample) > textSniffBytes {
		sample = sample[:textSniffBytes]
	}
	ctrl := 0
	for _, b := range sample {
		if b == 0 {
			return false
		}
		if b < 0x20 && b != '\t' && b != '\n' && b != '\r' && b != '\f' && b != '\v' {
			ctrl++
		} else if b == 0x7F {
			ctrl++
		}
	}
	if len(sample) < 50 {
		return ctrl == 0
	}
	return ctrl*50 <= len(sample)
}
