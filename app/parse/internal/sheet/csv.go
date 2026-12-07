// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sheet

import (
	"bytes"
	"encoding/csv"
	"errors"
	"io"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

// ParseCSV reads delimiter-separated text: a UTF-8 byte order mark is dropped, the delimiter (comma, semicolon, tab
// or pipe) is taken from the first line, and text that is not UTF-8 is read as Latin-1 with a warning.
func ParseCSV(data []byte) (*doc.Result, error) {
	res := &doc.Result{Kind: "csv"}
	data = bytes.TrimPrefix(data, []byte("\xef\xbb\xbf"))
	if bytes.IndexByte(data, 0) >= 0 {
		return nil, errors.New("not a text file: it contains NUL bytes")
	}
	if !utf8.Valid(data) {
		res.Warnings = append(res.Warnings, "not UTF-8: read as Latin-1")
		data = latin1(data)
	}
	r := csv.NewReader(bytes.NewReader(data))
	r.Comma = delimiter(data)
	r.FieldsPerRecord = -1
	r.LazyQuotes = true
	b := &builder{budget: &doc.Budget{}}
	for {
		rec, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			res.Warnings = append(res.Warnings, err.Error())
			break
		}
		if err := b.add(rec, 1); err != nil {
			res.Truncated = true
			res.Warnings = append(res.Warnings, err.Error())
			break
		}
	}
	res.Truncated = res.Truncated || b.clipped
	res.Sheets = []doc.Sheet{{Name: "", Rows: b.rows}}
	return res, nil
}

func latin1(data []byte) []byte {
	out := make([]byte, 0, len(data)+len(data)/4)
	for _, c := range data {
		out = utf8.AppendRune(out, rune(c))
	}
	return out
}

// delimiter picks the separator that is most frequent in the first line outside quotes.
func delimiter(data []byte) rune {
	counts := map[byte]int{}
	inQuote := false
	for _, c := range data {
		if c == '\n' && !inQuote {
			break
		}
		if c == '"' {
			inQuote = !inQuote
		}
		if !inQuote {
			counts[c]++
		}
	}
	best, bestN := ',', 0
	for _, d := range []byte{',', ';', '\t', '|'} {
		if counts[d] > bestN {
			best, bestN = rune(d), counts[d]
		}
	}
	return best
}
