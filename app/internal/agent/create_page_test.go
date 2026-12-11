// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/notes"
)

func TestCreatePageAutoCreatesMissingParents(t *testing.T) {
	store, err := notes.Open(filepath.Join(t.TempDir(), "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })

	c := &Canvas{Notes: store, Chat: strings.Repeat("aa", 16)}

	// Single missing parent succeeds on the first try.
	res := c.Call("create_page", `{"parent":"Anlagen","name":"Helios-9 Kurzreferenz","text":"# Helios-9\n\nWartung."}`)
	if res.Failed || !res.HasChanged(DomainNote) {
		t.Fatalf("nested create_page failed on first try: %+v", res)
	}
	pg, err := store.Page("Anlagen/Helios-9 Kurzreferenz")
	if err != nil || !strings.Contains(pg.Text, "Wartung.") {
		t.Fatalf("expected created nested page, got pg=%+v err=%v", pg, err)
	}
	if _, err := store.Page("Anlagen"); err != nil {
		t.Fatalf("expected auto-created parent page Anlagen: %v", err)
	}

	// Multi-level missing parents also succeed in one call.
	deep := c.Call("create_page", `{"parent":"Anlagen/2026/Q2","name":"Checkliste","text":"- Pruefen"}`)
	if deep.Failed || !deep.HasChanged(DomainNote) {
		t.Fatalf("deep nested create_page failed: %+v", deep)
	}
	if _, err := store.Page("Anlagen/2026/Q2/Checkliste"); err != nil {
		t.Fatalf("expected deep page: %v", err)
	}
}

func TestCreatePageRejectsTraversalInvalidChildAndLocalParents(t *testing.T) {
	store, err := notes.Open(filepath.Join(t.TempDir(), "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })

	if _, err := store.Create("", "PrivateSidecar", "Secret 1"); err != nil {
		t.Fatal(err)
	}
	if _, err := store.SetScope("PrivateSidecar", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Create("", "PrivateFront", "---\nscope: local\n---\n\nSecret 2"); err != nil {
		t.Fatal(err)
	}

	c := &Canvas{Notes: store, Chat: strings.Repeat("bb", 16)}

	blocked := []struct {
		name string
		args string
	}{
		{"parent traversal dotdot", `{"parent":"../escape","name":"Note","text":"x"}`},
		{"nested traversal", `{"parent":"Safe/../escape","name":"Note","text":"x"}`},
		{"hidden parent", `{"parent":".tona-history","name":"Note","text":"x"}`},
		{"invalid child name must not leave stray parent", `{"parent":"ShouldNotExist","name":"../bad","text":"x"}`},
		{"sidecar local parent", `{"parent":"PrivateSidecar","name":"Child","text":"x"}`},
		{"nested under sidecar local parent", `{"parent":"PrivateSidecar/Sub","name":"Child","text":"x"}`},
		{"case variant of sidecar local parent", `{"parent":"privatesidecar/Sub","name":"Child","text":"x"}`},
		{"frontmatter local parent", `{"parent":"PrivateFront","name":"Child","text":"x"}`},
		{"nested under frontmatter local parent", `{"parent":"PrivateFront/Sub","name":"Child","text":"x"}`},
		{"case variant of frontmatter local parent", `{"parent":"privatefront/Sub","name":"Child","text":"x"}`},
	}
	for _, tc := range blocked {
		if res := c.Call("create_page", tc.args); !res.Failed {
			t.Errorf("%s: expected create_page to fail, got %+v", tc.name, res)
		}
	}
	for _, forbidden := range []string{"ShouldNotExist", "Safe", "PrivateSidecar/Sub", "PrivateFront/Sub"} {
		if _, err := store.Page(forbidden); err == nil {
			t.Errorf("blocked create_page left stray page %q behind", forbidden)
		}
	}

	// Case-variant read/write/rename/delete against local notes and parent subtrees must also be blocked.
	env := &Env{Notes: store, Actor: notes.Actor{By: "model", Label: "Test"}}
	for _, tc := range []struct{ tool, args string }{
		{"read_page", `{"path":"privatesidecar"}`},
		{"write_page", `{"path":"privatesidecar","text":"overwrite"}`},
		{"append_to_page", `{"path":"privatefront","text":"extra"}`},
		{"rename_page", `{"path":"privatesidecar","name":"Public"}`},
		{"delete_page", `{"path":"privatefront"}`},
	} {
		if res := env.Call(tc.tool, tc.args); !res.Failed {
			t.Errorf("case-variant %s(%s) must be blocked: %+v", tc.tool, tc.args, res)
		}
	}
}
