// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package todos

import (
	"path/filepath"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/index"
)

func todoHits(t *testing.T, sy *index.Syncer, word string) []string {
	t.Helper()
	hits, err := sy.Search(word, index.Options{Kinds: []string{index.KindTodo}})
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]string, 0, len(hits))
	for _, h := range hits {
		if h.Kind != index.KindTodo {
			t.Fatalf("hit of kind %q in a todo search", h.Kind)
		}
		ids = append(ids, h.Src)
	}
	return ids
}

func TestSearchFindsTodosAndFollowsEditsAndDeletes(t *testing.T) {
	st, ns, _ := openTestStore(t)
	var tick int
	st.SetNow(func() time.Time { tick++; return fixedNow().Add(time.Duration(tick) * time.Second) })
	ix, err := index.Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ix.Close() })
	sy := index.NewSyncer(ix, ns, nil)
	sy.SetTodos(st)
	if err := sy.Sync(); err != nil {
		t.Fatal(err)
	}

	todo, err := st.Create(CreateInput{Title: "Renew passport Zanzibar", Notes: "bring two photographs", Subtasks: []Subtask{{Text: "book appointment"}}})
	if err != nil {
		t.Fatal(err)
	}
	for _, word := range []string{"Zanzibar", "photographs", "appointment"} {
		if got := todoHits(t, sy, word); len(got) != 1 || got[0] != todo.ID {
			t.Fatalf("search %q = %v, want [%s]", word, got, todo.ID)
		}
	}

	title := "Renew passport Reykjavik"
	if _, err := st.Update(todo.ID, UpdateInput{Title: &title}); err != nil {
		t.Fatal(err)
	}
	if got := todoHits(t, sy, "Zanzibar"); len(got) != 0 {
		t.Fatalf("the old title is still found: %v", got)
	}
	if got := todoHits(t, sy, "Reykjavik"); len(got) != 1 {
		t.Fatalf("the new title is not found: %v", got)
	}

	if err := st.Delete(todo.ID); err != nil {
		t.Fatal(err)
	}
	if got := todoHits(t, sy, "Reykjavik"); len(got) != 0 {
		t.Fatalf("a deleted todo is still found: %v", got)
	}
}
