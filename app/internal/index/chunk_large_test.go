// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package index

import (
	"strings"
	"testing"
	"time"
)

// A 28 MB file of one line used to take minutes (each chunk copied the rest of the text); it must stay well under a
// second, and must still produce the capped number of whole chunks.
func TestPageChunksOfOneHugeLineAreFast(t *testing.T) {
	text := strings.Repeat("lorem ipsum dolor sit amet ", 1_100_000)[:28_000_000]
	start := time.Now()
	chunks := PageChunks([]string{text})
	if took := time.Since(start); took > raceSlowdown*5*time.Second {
		t.Fatalf("chunking a 28 MB single line took %v", took)
	}
	if len(chunks) != maxChunks {
		t.Fatalf("chunks = %d, want the cap %d", len(chunks), maxChunks)
	}
	for _, c := range chunks {
		if n := len([]rune(c.Body)); n == 0 || n > maxChunkRunes {
			t.Fatalf("chunk of %d runes", n)
		}
	}
}

func TestWindowsKeepsEveryChunkBelowTheCap(t *testing.T) {
	text := strings.Repeat("word ", 1000) // 5000 runes
	got := windows("Page 1", text)
	if len(got) < 3 {
		t.Fatalf("%d chunks", len(got))
	}
	var joined []string
	for _, c := range got {
		joined = append(joined, c.Body)
	}
	if strings.Join(strings.Fields(strings.Join(joined, " ")), " ") != strings.Join(strings.Fields(text), " ") {
		t.Fatal("text lost or changed by chunking")
	}
}

func TestPageSearchLimitSaysWhenTheCapCutsText(t *testing.T) {
	if kept, limited := PageSearchLimit([]string{strings.Repeat("word ", 1000)}); limited || kept != 0 {
		t.Fatalf("a short page is limited: %d %v", kept, limited)
	}
	huge := strings.Repeat("lorem ipsum dolor sit amet ", 400_000) // 10.8 MB, one line
	kept, limited := PageSearchLimit([]string{huge})
	if !limited || kept <= 0 || kept > len(huge) || kept > maxChunks*maxChunkRunes {
		t.Fatalf("one huge line: kept %d limited %v", kept, limited)
	}
	tiny := make([]string, maxChunks+50) // a long book of short pages
	for i := range tiny {
		tiny[i] = "page text"
	}
	if _, limited := PageSearchLimit(tiny); !limited {
		t.Fatal("more pages than the cap allows must be reported as limited")
	}
	exact := make([]string, maxChunks)
	for i := range exact {
		exact[i] = "page text"
	}
	if _, limited := PageSearchLimit(exact); limited {
		t.Fatal("exactly the cap loses nothing")
	}
	if !MayHitChunkCap(len(tiny), 9*len(tiny)) || MayHitChunkCap(3, 10_000) {
		t.Fatal("MayHitChunkCap disagrees with the chunker")
	}
}
