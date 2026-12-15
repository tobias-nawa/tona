// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"os"
	"path/filepath"
	"testing"
)

func TestHasLocalSubtree(t *testing.T) {
	dir := t.TempDir()
	st, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })

	if _, err := st.Create("", "SharedRoot", "Public"); err != nil {
		t.Fatal(err)
	}
	if _, err := st.Create("SharedRoot", "SharedChild", "Public child"); err != nil {
		t.Fatal(err)
	}
	if st.HasLocalSubtree("SharedRoot") {
		t.Fatal("pure shared subtree unexpectedly reported HasLocalSubtree=true")
	}

	// Sidecar local child makes parent HasLocalSubtree=true.
	if _, err := st.CreateScoped("SharedRoot", "LocalChild", "Private", ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if !st.HasLocalSubtree("SharedRoot") || !st.HasLocalSubtree("sharedroot") {
		t.Fatal("expected HasLocalSubtree=true for parent of sidecar-local child")
	}
	if !st.HasLocalSubtree("SharedRoot/LocalChild") {
		t.Fatal("expected HasLocalSubtree=true for local child itself")
	}

	// Frontmatter local descendant under a virtual folder makes the folder HasLocalSubtree=true.
	virtDir := filepath.Join(dir, "VirtFolder", "Nested")
	if err := os.MkdirAll(virtDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(virtDir, "Secret.md"), []byte("---\nscope: local\n---\nPrivate"), 0o600); err != nil {
		t.Fatal(err)
	}
	if !st.HasLocalSubtree("VirtFolder") || !st.HasLocalSubtree("VirtFolder/Nested") {
		t.Fatal("expected HasLocalSubtree=true for virtual ancestors of frontmatter-local note")
	}
}
