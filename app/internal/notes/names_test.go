// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"strings"
	"testing"
)

func TestCleanName(t *testing.T) {
	good := []string{"Plan", "Meeting notes (2026)", "a.b", "\u00dcber uns", "日本語", "x_y-z", "it's, fine", "e\u0301"}
	bad := []string{
		"", " a", "a ", "a  b", ".hidden", "a.", "..", "a/b", `a\b`, "a:b", "a*b", "a?b", `a"b`, "a<b", "a|b", "a~b", "a\x00b",
		"a\nb", "a\tb", "a\u200bb", "a\u202eb", "x.md", "X.MD", "CON", "con", "Nul.txt", "COM1", "lpt9.x", "AUX ", "a%b", "a#b", "a[b]",
		strings.Repeat("x", MaxNameRunes+1), "\xff",
	}
	for _, n := range good {
		if _, err := CleanName(n); err != nil {
			t.Errorf("CleanName(%q) refused: %v", n, err)
		}
	}
	for _, n := range bad {
		if _, err := CleanName(n); err == nil {
			t.Errorf("CleanName(%q) accepted", n)
		}
	}
	if _, err := CleanName(strings.Repeat("x", MaxNameRunes)); err != nil {
		t.Errorf("name of the maximum length refused: %v", err)
	}
	if _, err := CleanName("COM10"); err != nil {
		t.Errorf("COM10 is no device name: %v", err)
	}
}

func TestParsePath(t *testing.T) {
	if segs, err := ParsePath("A/B c/D"); err != nil || len(segs) != 3 || segs[1] != "B c" {
		t.Errorf("good path: %v %v", segs, err)
	}
	if segs, err := ParsePath(""); err != nil || segs != nil {
		t.Errorf("top level: %v %v", segs, err)
	}
	for _, p := range []string{"/A", "A/", "A//B", "../A", "A/../B", "./A", "A/.", "/etc/passwd", `A\B`, "C:/x", "A/.tona-history",
		strings.Repeat("a/", MaxDepth) + "a", strings.Repeat("a", maxPathBytes+1)} {
		if _, err := ParsePath(p); err == nil {
			t.Errorf("ParsePath(%q) accepted", p)
		}
	}
	if _, err := ParsePage(""); err == nil {
		t.Error("ParsePage accepted the top level")
	}
}

func TestCleanText(t *testing.T) {
	if CleanText("ok\r\n\ttext \u00e4\u00f6") != nil {
		t.Error("plain text refused")
	}
	if CleanText("a\x00b") == nil || CleanText("\xff\xfe") == nil {
		t.Error("NUL or invalid UTF-8 accepted")
	}
	if CleanText(strings.Repeat("x", MaxNoteBytes+1)) != ErrTooLarge || CleanText(strings.Repeat("x", MaxNoteBytes)) != nil {
		t.Error("size limit")
	}
}
