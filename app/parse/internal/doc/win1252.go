// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package doc

import "strings"

// win1252High maps bytes 0x80 to 0x9F of Windows-1252. The other bytes equal their Unicode code point. The five
// bytes Windows leaves undefined map to the C1 control of the same value, as WHATWG does.
var win1252High = [32]rune{
	0x20AC, 0x0081, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021,
	0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0x008D, 0x017D, 0x008F,
	0x0090, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
	0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x009D, 0x017E, 0x0178,
}

// Win1252Rune decodes one Windows-1252 byte. Legacy RTF and CSV files use this code page, not ISO 8859-1.
func Win1252Rune(b byte) rune {
	if b >= 0x80 && b <= 0x9F {
		return win1252High[b-0x80]
	}
	return rune(b)
}

// Win1252String decodes Windows-1252 bytes to UTF-8.
func Win1252String(data []byte) string {
	var sb strings.Builder
	sb.Grow(len(data) + len(data)/4)
	for _, b := range data {
		sb.WriteRune(Win1252Rune(b))
	}
	return sb.String()
}
