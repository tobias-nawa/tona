// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sources

import (
	"bytes"
	"strings"
	"sync"
	"testing"
	"unicode/utf8"
)

func TestRecordUseUTF8TitleNoPanic(t *testing.T) {
	s, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	src, err := s.Add("note.txt", Uploaded, "test", bytes.NewBufferString("hello"))
	if err != nil {
		t.Fatal(err)
	}
	// 150 two-byte Latin-1 runes (U+00FC) = 300 bytes (> maxName) but only 150 runes (< maxName): must not panic.
	twoByte := strings.Repeat("\u00fc", 150)
	if err := s.RecordUse(src.ID, Use{Kind: "chat", Ref: "c1", Title: twoByte}); err != nil {
		t.Fatalf("RecordUse two-byte runes: %v", err)
	}
	got, err := s.Get(src.ID)
	if err != nil || len(got.UsedIn) != 1 || got.UsedIn[0].Title != twoByte {
		t.Fatalf("unexpected two-byte title: %+v err=%v", got.UsedIn, err)
	}
	// 220 multi-byte emoji runes must truncate cleanly to exactly maxName runes.
	emojis := strings.Repeat("🚀", 220)
	if err := s.RecordUse(src.ID, Use{Kind: "note", Ref: "n1", Title: emojis}); err != nil {
		t.Fatalf("RecordUse emojis: %v", err)
	}
	got, err = s.Get(src.ID)
	if err != nil || len(got.UsedIn) != 2 {
		t.Fatalf("unexpected used_in: %+v err=%v", got.UsedIn, err)
	}
	if utf8.RuneCountInString(got.UsedIn[1].Title) != maxName || !utf8.ValidString(got.UsedIn[1].Title) {
		t.Fatalf("expected %d valid runes, got %d", maxName, utf8.RuneCountInString(got.UsedIn[1].Title))
	}
}

func TestListQueryConcurrentWithMutations(t *testing.T) {
	s, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	src, err := s.Add("doc.txt", Uploaded, "test", bytes.NewBufferString("searchable needle content"))
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(2)
		go func() {
			defer wg.Done()
			list, err := s.List(Filter{Query: "needle"})
			if err != nil || len(list) != 1 {
				t.Errorf("List query = %d, err=%v", len(list), err)
			}
		}()
		go func(k int) {
			defer wg.Done()
			_, _ = s.SetKeep(src.ID, k%2 == 0)
		}(i)
	}
	wg.Wait()
}
