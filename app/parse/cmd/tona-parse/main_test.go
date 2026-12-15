// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"bytes"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

func TestWriteJSONDisablesHTMLEscaping(t *testing.T) {
	var out, errOut bytes.Buffer
	res := &doc.Result{
		Kind:  "docx",
		Pages: []doc.Page{{N: 1, Text: "<html> & > <tag>"}},
	}
	if code := writeJSON(res, &out, &errOut); code != 0 {
		t.Fatalf("writeJSON returned %d, stderr=%q", code, errOut.String())
	}
	got := out.String()
	if !strings.Contains(got, "<html> & > <tag>") {
		t.Fatalf("writeJSON unexpectedly escaped HTML characters: %q", got)
	}
	if strings.Contains(got, `\u003c`) || strings.Contains(got, `\u003e`) || strings.Contains(got, `\u0026`) {
		t.Fatalf("writeJSON emitted HTML unicode escapes: %q", got)
	}
}
