// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"reflect"
	"strings"
	"testing"
)

func dests(text string) []string {
	var out []string
	for _, l := range ScanLinks(text) {
		out = append(out, text[l.Start:l.End])
	}
	return out
}

func TestScanLinks(t *testing.T) {
	cases := []struct {
		text string
		want []string
	}{
		{"[a](b.md)", []string{"b.md"}},
		{"see [a](b.md) and [c](../d/e%20f.md#x)", []string{"b.md", "../d/e%20f.md#x"}},
		{`[a](b.md "Title") [c](<d e.md>) [f](g.md 'x')`, []string{"b.md", "d e.md", "g.md"}},
		{"![img](pic.md)", []string{"pic.md"}},
		{"[`code` label](x.md)", []string{"x.md"}},
		{"`[a](b.md)`", nil},
		{"``a ` [a](b.md) ``", nil},
		{"```\n[a](b.md)\n```\n[c](d.md)", []string{"d.md"}},
		{"~~~\n[a](b.md)\n~~~", nil},
		{"```\nunclosed [a](b.md)", nil},
		{"\\[a](b.md)", nil},
		{"[a [b](c.md) d](e.md)", []string{"c.md"}},
		{"[a\\]b](c.md)", []string{"c.md"}},
		{"[a](b(1).md)", []string{"b(1).md"}},
		{"[a]( b.md )", []string{"b.md"}},
		{"[a]()", nil},
		{"[a](b.md", nil},
		{"[a] (b.md)", nil},
		{"[a](b c.md)", nil},
		{"`x\n\n[a](b.md)`", []string{"b.md"}},
		{"[a](https://example.org/x)", []string{"https://example.org/x"}},
	}
	for _, c := range cases {
		if got := dests(c.text); !reflect.DeepEqual(got, c.want) {
			t.Errorf("ScanLinks(%q) = %q, want %q", c.text, got, c.want)
		}
	}
}

func TestScanLinksBounds(t *testing.T) {
	long := "[a](" + strings.Repeat("x", maxDest+10) + ")"
	if len(ScanLinks(long)) != 0 {
		t.Error("overlong destination accepted")
	}
	if len(ScanLinks("["+strings.Repeat("a", maxLinkText+10)+"](b.md)")) != 0 {
		t.Error("overlong link text accepted")
	}
	// Many unclosed openers must not take quadratic time.
	ScanLinks(strings.Repeat("[", 200000))
	ScanLinks(strings.Repeat("`a``b```c", 30000))
}

func TestRewriteLinks(t *testing.T) {
	text := "x [a](old.md) y `[a](old.md)` [b](keep.md)"
	got := RewriteLinks(text, func(d string) (string, bool) { return "new%20page.md", d == "old.md" })
	if got != "x [a](new%20page.md) y `[a](old.md)` [b](keep.md)" {
		t.Errorf("rewritten: %q", got)
	}
	if RewriteLinks(text, func(string) (string, bool) { return "", false }) != text {
		t.Error("no change must return the text")
	}
}

func TestResolveAndRelative(t *testing.T) {
	from := []string{"Projects", "Plan"}
	cases := []struct {
		dest string
		want string
		ok   bool
	}{
		{"Other.md", "Projects/Other", true},
		{"Plan/Step%201.md#top", "Projects/Plan/Step 1", true},
		{"../Home.md", "Home", true},
		{"./x.md?y=1", "Projects/x", true},
		{"../../Home.md", "", false},
		{"../../../etc/passwd.md", "", false},
		{"/etc/x.md", "", false},
		{"https://example.org/a.md", "", false},
		{"javascript:alert(1)", "", false},
		{"C:/x.md", "", false},
		{`..\x.md`, "", false},
		{"a%2F..%2F..%2Fb.md", "", false},
		{"Projects/%2e%2e/x.md", "Projects/x", true},
		{"x.txt", "", false},
		{"x", "", false},
		{"%zz.md", "", false},
		{"CON.md", "", false},
		{"a%00b.md", "", false},
		{".tona-history/x.md", "", false},
	}
	for _, c := range cases {
		got, ok := Resolve(from, c.dest)
		if ok != c.ok || got != c.want {
			t.Errorf("Resolve(%q) = %q %v, want %q %v", c.dest, got, ok, c.want, c.ok)
		}
	}
	pairs := [][2][]string{
		{{"A"}, {"B"}}, {{"A", "B"}, {"A", "C"}}, {{"A", "B"}, {"C"}}, {{"A"}, {"A", "B", "C d"}}, {{"A", "B", "C"}, {"A", "X"}},
		{{"A"}, {"it's (1)"}},
	}
	for _, p := range pairs {
		rel := Relative(p[0], p[1])
		if got, ok := Resolve(p[0], rel); !ok || got != strings.Join(p[1], "/") {
			t.Errorf("Relative(%v, %v) = %q resolves to %q", p[0], p[1], rel, got)
		}
	}
}

func TestRefs(t *testing.T) {
	got := Refs([]string{"A", "B"}, "[x](C.md) [y](C.md#h) [z](../D.md) [w](https://e.org) `[v](E.md)`")
	if !reflect.DeepEqual(got, []string{"A/C", "D"}) {
		t.Errorf("Refs = %v", got)
	}
}

func TestAppendSourceLink(t *testing.T) {
	id1 := strings.Repeat("a", 32)
	id2 := strings.Repeat("b", 32)

	// Invalid IDs are rejected without modifying text.
	for _, bad := range []string{"", "short", strings.Repeat("A", 32), "../etc/passwd", id1 + "0"} {
		if got, ok := AppendSourceLink("Hello", "x.pdf", bad); ok || got != "Hello" {
			t.Errorf("AppendSourceLink(%q) = (%q, %v), want unchanged", bad, got, ok)
		}
	}

	// First attachment creates an Attachments section.
	t1, ok := AppendSourceLink("# Summary\n\nKey facts.", "invoice [Q1].pdf", id1)
	if !ok {
		t.Fatal("expected changed=true")
	}
	want1 := "# Summary\n\nKey facts.\n\n## Attachments\n\n- [invoice (Q1).pdf](/api/sources/" + id1 + "/original)\n"
	if t1 != want1 {
		t.Fatalf("first attach:\ngot:  %q\nwant: %q", t1, want1)
	}

	// Duplicate attachment is idempotent.
	if tDup, ok := AppendSourceLink(t1, "invoice [Q1].pdf", id1); ok || tDup != t1 {
		t.Fatalf("duplicate attach should be no-op: ok=%v got=%q", ok, tDup)
	}

	// Second attachment appends cleanly under the existing Attachments section.
	t2, ok := AppendSourceLink(t1, "receipt.png", id2)
	if !ok || strings.Count(t2, "## Attachments") != 1 || !strings.Contains(t2, "- [receipt.png](/api/sources/"+id2+"/original)") {
		t.Fatalf("second attach failed: ok=%v text=%q", ok, t2)
	}

	// Note link resolver ignores /api/sources/.../original.
	if refs := Refs([]string{"Summary"}, t2); len(refs) != 0 {
		t.Errorf("source links must not resolve as note refs: %v", refs)
	}
}
