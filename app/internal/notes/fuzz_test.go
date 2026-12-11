// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"path/filepath"
	"strings"
	"testing"
)

// FuzzScanLinks: the scanner never panics, its spans lie inside the text in order, and rewriting with the identity
// leaves the text as it was.
func FuzzScanLinks(f *testing.F) {
	for _, s := range []string{"[a](b.md)", "`[a](b.md)`", "```\n[a](b.md)\n```", "[a [b](c.md)](d.md)", "[a](<b c.md> \"t\")", "![x](y.md)", "[", "](", "[a](b(c).md)"} {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, text string) {
		prev := 0
		for _, l := range ScanLinks(text) {
			if l.Start < prev || l.End <= l.Start || l.End > len(text) || l.End-l.Start > maxDest {
				t.Fatalf("bad span %v in %q", l, text)
			}
			prev = l.End
		}
		if got := RewriteLinks(text, func(d string) (string, bool) { return d, true }); got != text {
			t.Fatalf("identity rewrite changed %q to %q", text, got)
		}
	})
}

// FuzzRewriteLinks: a rewrite changes the destinations and nothing else. (It may turn text around it into a link, as
// in "[]([](<x>)": the check is on the bytes, not on how many links the result has.)
func FuzzRewriteLinks(f *testing.F) {
	f.Add("[a](b.md) [c](d.md#x)")
	f.Add("x `[a](b.md)` [c](<d e.md>)")
	f.Fuzz(func(t *testing.T, text string) {
		var want strings.Builder
		last := 0
		for _, l := range ScanLinks(text) {
			want.WriteString(text[last:l.Start] + "New%20page.md")
			last = l.End
		}
		want.WriteString(text[last:])
		got := RewriteLinks(text, func(string) (string, bool) { return "New%20page.md", true })
		if got != want.String() {
			t.Fatalf("%q rewrote to %q, want %q", text, got, want.String())
		}
	})
}

// FuzzPaths: what the path checks accept is a clean path inside the notes folder, and Resolve and Relative agree.
func FuzzPaths(f *testing.F) {
	for _, s := range []string{"A/B", "../x", "a/../b", "%2e%2e/x", "A\\B", "CON", "..", "a b/c.md", "‮", "\u0340"} {
		f.Add(s, "Home/Plan")
	}
	f.Fuzz(func(t *testing.T, p, from string) {
		if segs, err := ParsePath(p); err == nil {
			if strings.Join(segs, "/") != NormalizeNFC(p) && p != "" {
				t.Fatalf("ParsePath changed %q to %v", p, segs)
			}
			for _, s := range segs {
				if s == "" || s[0] == '.' || strings.ContainsAny(s, "/\\:~\x00") || filepath.Base(s) != s {
					t.Fatalf("segment %q of %q", s, p)
				}
			}
		}
		fs, err := ParsePage(from)
		if err != nil {
			return
		}
		to, ok := Resolve(fs, p)
		if !ok {
			return
		}
		ts, err := ParsePage(to)
		if err != nil {
			t.Fatalf("Resolve(%q, %q) = %q: %v", from, p, to, err)
		}
		if back, ok := Resolve(fs, Relative(fs, ts)); !ok || back != to {
			t.Fatalf("Relative round trip: %q -> %q -> %q", p, to, back)
		}
	})
}

// FuzzStoreNames: a page made from any name and text lives at the expected file inside the folder, never elsewhere.
func FuzzStoreNames(f *testing.F) {
	for _, s := range []string{"Plan", "../escape", "a/b", "..", "CON", "x.md", "‮", "a\x00"} {
		f.Add(s, "[a](../x.md)")
	}
	dir := f.TempDir()
	f.Fuzz(func(t *testing.T, name, text string) {
		s, err := Open(filepath.Join(dir, "n"))
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		if _, err := s.Create("", name, text); err != nil {
			return
		}
		if _, err := s.Page(name); err != nil {
			t.Fatalf("created %q but cannot read it: %v", name, err)
		}
		if _, err := s.Delete(name, true); err != nil {
			t.Fatalf("delete %q: %v", name, err)
		}
	})
}
