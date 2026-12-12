// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"strings"
	"testing"
	"unicode/utf8"
)

func TestClipSnippetUnicodeCaseAndBoundaries(t *testing.T) {
	cases := []struct {
		name    string
		text    string
		term    string
		wantSub string
		maxLen  int
	}{
		{
			name:    "turkish_dotted_I_shrink_case_map",
			text:    strings.Repeat("İ", 180) + " invoice",
			term:    "invoice",
			wantSub: "invoice",
			maxLen:  180,
		},
		{
			name:    "latin_A_stroke_expanding_case_map",
			text:    strings.Repeat("Ⱥ", 180) + " invoice",
			term:    "invoice",
			wantSub: "invoice",
			maxLen:  180,
		},
		{
			name:    "cjk_straddling_40_and_180_boundaries",
			text:    strings.Repeat("漢", 25) + " invoice " + strings.Repeat("字", 80),
			term:    "invoice",
			wantSub: "invoice",
			maxLen:  180,
		},
		{
			name:    "umlaut_straddling_40_and_180_boundaries",
			text:    strings.Repeat("\u00fc", 30) + "x invoice " + strings.Repeat("\u00e4", 120),
			term:    "invoice",
			wantSub: "invoice",
			maxLen:  180,
		},
		{
			name:    "missing_term_cjk_end_boundary",
			text:    "a" + strings.Repeat("漢", 70),
			term:    "notpresent",
			wantSub: "漢",
			maxLen:  180,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := clipSnippet(tc.text, tc.term)
			if !utf8.ValidString(got) {
				t.Fatalf("invalid UTF-8 snippet: %q", got)
			}
			if len(got) > tc.maxLen {
				t.Fatalf("snippet length %d exceeds %d", len(got), tc.maxLen)
			}
			if !strings.Contains(got, tc.wantSub) {
				t.Fatalf("snippet %q does not contain %q", got, tc.wantSub)
			}
		})
	}
}
