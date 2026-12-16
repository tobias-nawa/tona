// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"context"
	"testing"
)

// FuzzExtract covers the in-process readers that run when tona-parse is absent or answers
// ErrNoSandbox. Any input may fail, none may panic. `go test` runs the seeds, so every format
// listed here gets a no-panic check on each run.
func FuzzExtract(f *testing.F) {
	seeds := map[string]string{
		"a.rtf":  `{\rtf1 hello \bin9223372036854775807 x}`,
		"b.rtf":  `{\rtf1 \bin4294967295 {\*\x y} \u-10179?\uc99 z}`,
		"a.eml":  "From: a@b.c\r\nSubject: s\r\nContent-Type: multipart/mixed; boundary=\"x\"\r\n\r\n--x\r\nContent-Type: text/plain\r\n\r\nhi\r\n--x--\r\n",
		"a.html": "<html><body><p>hi<script>x</script></p><table><tr><td>1</td></tr></table></body></html>",
		"a.svg":  `<svg xmlns="http://www.w3.org/2000/svg" width="99999999" height="1"><text>x</text></svg>`,
		"a.gif":  "GIF89a\x01\x00\x01\x00\x00\x00\x00;",
		"a.bmp":  "BM\x00\x00\x00\x00\x00\x00\x00\x00\x36\x00\x00\x00",
		"a.tiff": "II*\x00\x08\x00\x00\x00\x00\x00",
		"a.docx": "PK\x03\x04",
		"a.pptx": "PK\x03\x04",
		"a.odt":  "PK\x03\x04",
		"a.epub": "PK\x03\x04",
	}
	for name, body := range seeds {
		f.Add(name, []byte(body))
	}
	exts := []string{".rtf", ".eml", ".html", ".svg", ".gif", ".bmp", ".tiff", ".docx", ".pptx", ".odt", ".odp", ".epub"}
	f.Fuzz(func(t *testing.T, name string, data []byte) {
		_, _ = Extract(context.Background(), name, data)
		for _, e := range exts {
			_, _ = Extract(context.Background(), "f"+e, data)
		}
	})
}
