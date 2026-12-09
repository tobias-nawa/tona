// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"path/filepath"
	"slices"
	"testing"
)

func setupLocalScopeFixture(t *testing.T) *Store {
	t.Helper()
	s, err := Open(filepath.Join(t.TempDir(), "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })
	pages := [][3]string{
		{"", "PrivateSidecar", "Sidecar secret"},
		{"PrivateSidecar", "Child", "Inherited child"},
		{"", "PrivateFront", "---\nscope: local\n---\n\nFrontmatter secret"},
		{"", "Folder", "Shared container"},
		{"Folder", "Secret", "---\nscope: local\n---\n\nNested frontmatter"},
		{"", "PrivateSidecar2", "Shared sibling"},
	}
	for _, p := range pages {
		if _, err := s.Create(p[0], p[1], p[2]); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := s.SetScope("PrivateSidecar", ScopeLocal); err != nil {
		t.Fatal(err)
	}
	return s
}

func TestLocalScopeCaseInsensitiveAndAncestorInheritance(t *testing.T) {
	s := setupLocalScopeFixture(t)

	wantLocal := []string{
		"PrivateSidecar", "privatesidecar", "PRIVATESIDECAR",
		"PrivateSidecar/Child", "privatesidecar/Child", "privatesidecar/Sub", "privatesidecar/Sub/Leaf",
		"PrivateFront", "privatefront", "PrivateFront/Sub", "privatefront/Sub/Leaf",
		"Folder/Secret", "folder/secret", "folder/secret/Deep",
	}
	for _, p := range wantLocal {
		if !s.IsLocal(p) {
			t.Errorf("IsLocal(%q) = false, want true", p)
		}
	}

	for _, p := range []string{"Folder", "folder", "PrivateSidecar2", "privatesidecar2", "Missing/Page"} {
		if s.IsLocal(p) {
			t.Errorf("IsLocal(%q) = true, want false", p)
		}
	}

	childPg, err := s.Page("PrivateSidecar/Child")
	if err != nil || childPg.Scope != ScopeLocal {
		t.Fatalf("expected inherited local scope on child page, got pg=%+v err=%v", childPg, err)
	}
	vis, err := s.VisiblePaths("", 100)
	if err != nil {
		t.Fatal(err)
	}
	for _, hidden := range []string{"PrivateSidecar", "PrivateSidecar/Child", "PrivateFront", "Folder/Secret"} {
		if slices.Contains(vis, hidden) {
			t.Errorf("VisiblePaths leaked local path %q: %v", hidden, vis)
		}
	}
	if hits, err := s.Search("Inherited", 10); err != nil || len(hits) != 0 {
		t.Fatalf("Search leaked child of local page: hits=%+v err=%v", hits, err)
	}
}

func TestLocalScopeCaseInsensitiveUnlockAndRemap(t *testing.T) {
	s, err := Open(filepath.Join(t.TempDir(), "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })

	if _, err := s.Create("", "Vault", "Top secret"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.SetScope("Vault", ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Rename("Vault", "SafeBox"); err != nil {
		t.Fatal(err)
	}
	if !s.IsLocal("safebox") || !s.IsLocal("safebox/Sub") {
		t.Fatal("expected remapped sidecar scope to match case-insensitively")
	}
	if s.IsLocal("vault") {
		t.Fatal("old path should no longer be marked local after rename")
	}
	if _, err := s.SetScope("SafeBox", ScopeShared); err != nil {
		t.Fatal(err)
	}
	if s.IsLocal("SafeBox") || s.IsLocal("safebox/Sub") {
		t.Fatal("expected SafeBox to be shared after SetScope(ScopeShared)")
	}
}
