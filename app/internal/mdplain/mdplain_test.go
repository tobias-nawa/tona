// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package mdplain

import "testing"

func TestStrip(t *testing.T) {
	cases := []struct{ in, want string }{
		{"# Title\nbody", "Title\nbody"},
		{"## A **bold** and *soft* and _slanted_ word", "A bold and soft and slanted word"},
		{"Use `go test` and __this__", "Use go test and this"},
		{"- [ ] open\n- [x] done\n1. first\n2) second", "open\ndone\nfirst\nsecond"},
		{"> quoted **text**", "quoted text"},
		{"See [the plan](https://example.com/a_b) and ![chart](x.png)", "See the plan and chart"},
		{"<https://example.com>", "https://example.com"},
		{"```go\nfmt.Println(1)\n```", "\nfmt.Println(1)\n"},
		{"| a | b |\n|---|---|\n| 1 | 2 |", "  a   b  \n\n  1   2  "},
		{"keep snake_case_name and 2*3*4 and a_b", "keep snake_case_name and 2*3*4 and a_b"},
		{"~~gone~~ stays", "gone stays"},
		{"plain words", "plain words"},
	}
	for _, c := range cases {
		if got := Strip(c.in); got != c.want {
			t.Errorf("Strip(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}
