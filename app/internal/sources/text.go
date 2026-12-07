// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sources

import (
	"path/filepath"
	"strings"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/charts"
)

// textOf returns the Markdown text version of plain text files (.md, .markdown, .txt) and parsed spreadsheets
// (.xlsx, .xlsm, .csv, .tsv) so tables appear in Sources and are searchable.
func textOf(name string, data []byte) (string, bool) {
	if charts.IsSpreadsheet(name) {
		wb, err := charts.ParseWorkbook(name, data)
		if err != nil {
			return "", false
		}
		md := wb.Markdown(500)
		if md == "" {
			return "", false
		}
		return clipUTF8(md, maxTextBytes), true
	}
	switch strings.ToLower(filepath.Ext(name)) {
	case ".md", ".markdown", ".txt":
	default:
		return "", false
	}
	if !utf8.Valid(data) || strings.ContainsRune(string(data), 0) {
		return "", false
	}
	return clipUTF8(string(data), maxTextBytes), true
}

func clipUTF8(s string, limit int) string {
	if len(s) <= limit {
		return s
	}
	b := []byte(s)[:limit]
	for !utf8.Valid(b) {
		b = b[:len(b)-1]
	}
	return string(b)
}

var mediaTypes = map[string][2]string{
	".png": {"image", "image/png"}, ".jpg": {"image", "image/jpeg"}, ".jpeg": {"image", "image/jpeg"},
	".gif": {"image", "image/gif"}, ".webp": {"image", "image/webp"},
	".mp3": {"audio", "audio/mpeg"}, ".wav": {"audio", "audio/wav"}, ".ogg": {"audio", "audio/ogg"},
	".oga": {"audio", "audio/ogg"}, ".opus": {"audio", "audio/ogg"}, ".m4a": {"audio", "audio/mp4"},
	".aac": {"audio", "audio/aac"}, ".flac": {"audio", "audio/flac"},
}

// MediaType says whether a file name is an image or audio the page may show or play, and its content type. The list
// is short on purpose: no SVG (it can carry script), nothing else.
func MediaType(name string) (kind, mime string) {
	m := mediaTypes[strings.ToLower(filepath.Ext(name))]
	return m[0], m[1]
}
