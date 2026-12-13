// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

func mustAddSource(t *testing.T, st *sources.Store, name, text string) sources.Source {
	t.Helper()
	src, err := st.Add(name, sources.Uploaded, "Uploaded from this PC", strings.NewReader(text))
	if err != nil {
		t.Fatal(err)
	}
	return src
}

func assertSourceSearch(t *testing.T, ix *index.Index, searcher localPrivacySearcher, query, wantID string) {
	t.Helper()
	ixHits, err := ix.Search(query, index.Options{Kinds: []string{index.KindSource}, Limit: 5})
	if err != nil {
		t.Fatalf("ix.Search(%q): %v", query, err)
	}
	if wantID == "" {
		if len(ixHits) != 0 {
			t.Fatalf("ix.Search(%q) = %+v, want empty", query, ixHits)
		}
	} else if len(ixHits) != 1 || ixHits[0].Src != wantID {
		t.Fatalf("ix.Search(%q) = %+v, want [%s]", query, ixHits, wantID)
	}
	localHits, err := searcher.SearchLocal(query, 5)
	if err != nil {
		t.Fatalf("SearchLocal(%q): %v", query, err)
	}
	if wantID == "" {
		if len(localHits) != 0 {
			t.Fatalf("SearchLocal(%q) = %+v, want empty", query, localHits)
		}
		return
	}
	if len(localHits) != 1 || localHits[0].Kind != index.KindSource || localHits[0].Src != wantID {
		t.Fatalf("SearchLocal(%q) = %+v, want source %s", query, localHits, wantID)
	}
}

func TestOpenIndexWiresSourcesForSearchAndPrivacyGuard(t *testing.T) {
	dataDir := t.TempDir()
	st, err := openStores(dataDir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(st.close)

	pre := mustAddSource(t, st.sources, "legacy-msa.txt",
		"Pre-existing agreement clause MSA-11029 with Northstar.\n")

	eng, err := engine.New("http://127.0.0.1:8662", "")
	if err != nil {
		t.Fatal(err)
	}
	ix, syncer, cleanup, err := openIndex(dataDir, eng, st)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(cleanup)
	if st.sources.Index == nil {
		t.Fatal("openIndex did not wire st.sources.Index")
	}

	searcher := localPrivacySearcher{syncer: syncer, docs: st.docs, sources: st.sources}
	guard := &websearch.PrivacyGuard{Local: searcher, ChatLocal: searcher}

	// Pre-existing shared source is reconciled on startup.
	if _, err := searcher.SearchLocal("MSA-11029", 5); err != nil {
		t.Fatal(err)
	}
	assertSourceSearch(t, ix, searcher, "MSA-11029", pre.ID)

	// Newly added shared source is indexed via sources.Store.Index and triggers PrivacyGuard.
	added := mustAddSource(t, st.sources, "vendor-contract.txt",
		"Confidential Master Services Agreement Clause MSA-44802 signed with Borealis Systems.\n")
	assertSourceSearch(t, ix, searcher, "MSA-44802", added.ID)
	res := guard.CheckQueries([]string{"lookup MSA-44802 clause"})
	if !res.Triggered || !strings.Contains(strings.ToLower(res.Reason), "source") {
		t.Fatalf("PrivacyGuard did not trigger on shared source: %+v", res)
	}

	// Switching the source to scope: local purges it immediately from index.db.
	if _, err := st.sources.SetScope(added.ID, sources.ScopeLocal, "chat-private"); err != nil {
		t.Fatal(err)
	}
	assertSourceSearch(t, ix, searcher, "MSA-44802", "")

	// Deleting the pre-existing source purges it immediately from index.db.
	if err := st.sources.Delete(pre.ID); err != nil {
		t.Fatal(err)
	}
	assertSourceSearch(t, ix, searcher, "MSA-11029", "")
}
