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

func TestMoveInheritedLocalChildPreservesLocalScope(t *testing.T) {
	s := setupLocalScopeFixture(t)
	if _, err := s.Create("PrivateFront", "FrontChild", "Inherited from frontmatter parent"); err != nil {
		t.Fatal(err)
	}

	// Move child inheriting sidecar local scope out to top level.
	moved1, err := s.Move("PrivateSidecar/Child", "")
	if err != nil {
		t.Fatal(err)
	}
	if moved1 != "Child" || !s.IsLocal("Child") {
		t.Fatalf("moving sidecar-local child to root silently declassified it: path=%q local=%v", moved1, s.IsLocal(moved1))
	}

	// Move child inheriting frontmatter local scope into a shared folder.
	moved2, err := s.Move("PrivateFront/FrontChild", "Folder")
	if err != nil {
		t.Fatal(err)
	}
	if moved2 != "Folder/FrontChild" || !s.IsLocal("Folder/FrontChild") {
		t.Fatalf("moving frontmatter-local child to shared folder silently declassified it: path=%q local=%v", moved2, s.IsLocal(moved2))
	}
	if s.IsLocal("Folder") {
		t.Fatal("shared destination folder should remain shared")
	}
}

func assertPageText(t *testing.T, s *Store, path, want string) {
	t.Helper()
	pg, err := s.Page(path)
	if err != nil {
		t.Fatalf("Page(%q): %v", path, err)
	}
	if pg.Text != want {
		t.Fatalf("Page(%q).Text = %q, want %q", path, pg.Text, want)
	}
}

func TestRenameLocalNoteDoesNotRewriteSharedLinks(t *testing.T) {
	s, err := Open(filepath.Join(t.TempDir(), "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })

	sharedText := "Ref [vault](Vault.md) and [sub](Vault/Sub.md)"
	for _, p := range [][3]string{
		{"", "Index", sharedText},
		{"", "Vault", "Local root [sub](Vault/Sub.md)"},
		{"Vault", "Sub", "Child of [vault](../Vault.md) and [idx](../Index.md)"},
		{"", "Diary", "---\nscope: local\n---\nSee [vault](Vault.md) and [sub](Vault/Sub.md)"},
		{"", "FrontSecret", "---\nscope: local\n---\nFrontmatter secret"},
		{"", "SharedFrontRef", "Mentions [secret](FrontSecret.md)"},
	} {
		if _, err := s.Create(p[0], p[1], p[2]); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := s.SetScope("Vault", ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Rename("Vault", "SafeBox"); err != nil {
		t.Fatal(err)
	}

	assertPageText(t, s, "Index", sharedText)
	assertPageText(t, s, "Diary", "---\nscope: local\n---\nSee [vault](SafeBox.md) and [sub](SafeBox/Sub.md)")
	assertPageText(t, s, "SafeBox", "Local root [sub](SafeBox/Sub.md)")
	assertPageText(t, s, "SafeBox/Sub", "Child of [vault](../SafeBox.md) and [idx](../Index.md)")

	if _, err := s.Rename("FrontSecret", "FrontSecretNew"); err != nil {
		t.Fatal(err)
	}
	assertPageText(t, s, "SharedFrontRef", "Mentions [secret](FrontSecret.md)")
}

func TestMoveSharedNoteUnderLocalParentDoesNotRewriteSharedLinks(t *testing.T) {
	s, err := Open(filepath.Join(t.TempDir(), "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })

	sharedText := "See [draft](Draft.md) and [notes](Draft/Notes.md)"
	for _, p := range [][3]string{
		{"", "Index", sharedText},
		{"", "Draft", "Back to [idx](Index.md) and [notes](Draft/Notes.md)"},
		{"Draft", "Notes", "Up to [draft](../Draft.md) and [idx](../Index.md)"},
		{"", "Vault", "Sidecar local parent"},
		{"", "Diary", "---\nscope: local\n---\nTracks [draft](Draft.md)"},
		{"", "FrontVault", "---\nscope: local\n---\nFrontmatter local parent"},
		{"", "Memo", "Shared memo"},
		{"", "SharedMemoRef", "Points to [memo](Memo.md)"},
	} {
		if _, err := s.Create(p[0], p[1], p[2]); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := s.SetScope("Vault", ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Move("Draft", "Vault"); err != nil {
		t.Fatal(err)
	}

	assertPageText(t, s, "Index", sharedText)
	assertPageText(t, s, "Diary", "---\nscope: local\n---\nTracks [draft](Vault/Draft.md)")
	assertPageText(t, s, "Vault/Draft", "Back to [idx](../Index.md) and [notes](Draft/Notes.md)")
	assertPageText(t, s, "Vault/Draft/Notes", "Up to [draft](../Draft.md) and [idx](../../Index.md)")

	if _, err := s.Move("Memo", "FrontVault"); err != nil {
		t.Fatal(err)
	}
	assertPageText(t, s, "SharedMemoRef", "Points to [memo](Memo.md)")
}
