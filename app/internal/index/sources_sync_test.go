// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package index

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/sources"
)

func mustAddTestSource(t *testing.T, st *sources.Store, name, text string) sources.Source {
	t.Helper()
	src, err := st.Add(name, sources.Uploaded, "Uploaded from this PC", strings.NewReader(text))
	if err != nil {
		t.Fatal(err)
	}
	return src
}

func assertSourcePurged(t *testing.T, r *rig, needle string) {
	t.Helper()
	if got := r.search(needle, KindSource); len(got) != 0 {
		t.Fatalf("purged source still searchable for %q: %+v", needle, got)
	}
	if left := r.leftovers(needle); len(left) > 0 {
		t.Fatalf("purged source bytes stayed in index for %q: %v", needle, left)
	}
}

func TestSyncerSourcesReconcileScopeAndDelete(t *testing.T) {
	r := newRig(t)
	srcStore, err := sources.Open(filepath.Join(r.dir, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	shared := mustAddTestSource(t, srcStore, "vendor-msa.txt",
		"Master Services Agreement Clause MSA-44802 signed with Borealis Systems.\n")
	localOnly := mustAddTestSource(t, srcStore, "private-hr.txt",
		"Confidential HR record HR-99104 restricted to owner chat.\n")
	if _, err := srcStore.SetScope(localOnly.ID, sources.ScopeLocal, "chat-hr"); err != nil {
		t.Fatal(err)
	}

	r.sync.SetSources(srcStore)
	if err := r.sync.Sync(); err != nil {
		t.Fatal(err)
	}
	if got := srcs(r.search("MSA-44802", KindSource)); !slices.Equal(got, []string{shared.ID}) {
		t.Fatalf("shared source hits = %v, want [%s]", got, shared.ID)
	}
	assertSourcePurged(t, r, "HR-99104")

	if _, err := srcStore.SetScope(shared.ID, sources.ScopeLocal, "chat-legal"); err != nil {
		t.Fatal(err)
	}
	assertSourcePurged(t, r, "MSA-44802")

	if _, err := srcStore.SetScope(shared.ID, sources.ScopeShared, ""); err != nil {
		t.Fatal(err)
	}
	if got := srcs(r.search("MSA-44802", KindSource)); !slices.Equal(got, []string{shared.ID}) {
		t.Fatalf("re-shared source hits = %v, want [%s]", got, shared.ID)
	}
	if err := srcStore.Delete(shared.ID); err != nil {
		t.Fatal(err)
	}
	assertSourcePurged(t, r, "MSA-44802")
}
