// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"os"
	"path/filepath"
	"testing"
)

func TestVersionsWrittenWhileLocalStayMarkedAfterSharing(t *testing.T) {
	dir := t.TempDir()
	st, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	pg, err := st.Create("", "Diary", "one")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.SetScope("Diary", ScopeLocal); err != nil {
		t.Fatal(err)
	}
	pg, err = st.Save("Diary", "two-secret", pg.Rev)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.SetScope("Diary", ScopeShared); err != nil {
		t.Fatal(err)
	}
	if _, err := st.Save("Diary", "three", pg.Rev); err != nil {
		t.Fatal(err)
	}
	vs, err := st.Versions("Diary")
	if err != nil {
		t.Fatal(err)
	}
	var local, shared int
	for _, v := range vs {
		txt, _ := st.Version("Diary", v.ID)
		if v.Local != (txt == "two-secret") || st.VersionIsLocal("Diary", v.ID) != v.Local {
			t.Fatalf("version %q local=%v, want %v", txt, v.Local, txt == "two-secret")
		}
		if v.Local {
			local++
		} else {
			shared++
		}
	}
	if local != 1 || shared < 2 {
		t.Fatalf("local=%d shared=%d, want one local version and the rest shared", local, shared)
	}
}

func TestVersionsMarkLocalAncestorWrites(t *testing.T) {
	st, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	if _, err := st.Create("", "Parent", "---\nscope: local\n---\nroot"); err != nil {
		t.Fatal(err)
	}
	if _, err := st.Create("Parent", "Kid", "kid"); err != nil {
		t.Fatal(err)
	}
	vs, err := st.Versions("Parent/Kid")
	if err != nil || len(vs) == 0 || !vs[0].Local {
		t.Fatalf("version under a frontmatter-local parent = %+v %v, want local", vs, err)
	}
}

func TestCreateOnReusedPathDropsStaleVersions(t *testing.T) {
	dir := t.TempDir()
	st, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	if _, err := st.Create("", "Reused", "old-secret"); err != nil {
		t.Fatal(err)
	}
	if _, err := st.SetScope("Reused", ScopeLocal); err != nil {
		t.Fatal(err)
	}
	// The page file disappears outside the store (sync client, manual delete); its history stays behind.
	if err := os.Remove(filepath.Join(dir, "Reused.md")); err != nil {
		t.Fatal(err)
	}
	if _, err := st.SetScope("Reused", ScopeShared); err == nil {
		t.Log("scope reset on a missing page is allowed")
	}
	if _, err := st.Create("", "Reused", "fresh"); err != nil {
		t.Fatal(err)
	}
	vs, err := st.Versions("Reused")
	if err != nil || len(vs) != 1 {
		t.Fatalf("versions of a recreated page = %+v %v, want only the new one", vs, err)
	}
	if txt, _ := st.Version("Reused", vs[0].ID); txt != "fresh" {
		t.Fatalf("version text = %q", txt)
	}
}
