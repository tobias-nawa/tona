// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/notes"
)

func assertViewsExclude(t *testing.T, views []View, label string, forbidden ...string) {
	t.Helper()
	for _, v := range views {
		for _, sub := range forbidden {
			if strings.Contains(v.Content, sub) {
				t.Fatalf("%s leaked %q into views: %+v", label, sub, v)
			}
		}
	}
}

func assertBodyExcludes(t *testing.T, body, label string, forbidden ...string) {
	t.Helper()
	for _, sub := range forbidden {
		if strings.Contains(body, sub) {
			t.Fatalf("%s leaked %q into LLM request:\n%s", label, sub, body)
		}
	}
}

func TestNotesChatIsolatesLocalPagesAndScopeTransitions(t *testing.T) {
	g := newRig(t,
		callStream([2]string{"read_page", `{"path":"Private/Secret"}`}),
		textStream("Summary: SECRET-SALARY-991 is private."),
		textStream("Working on Public/Plan."),
		textStream("Continuing on Private/Secret with SECRET-SALARY-991."),
		callStream([2]string{"read_page", `{"path":"Draft"}`}),
		textStream("Draft contains CONFIDENTIAL-DRAFT-774."),
		textStream("Shared follow-up on Public/Plan."),
	)
	mk(t, g.notes, "", "Private", "# Private\n")
	mk(t, g.notes, "Private", "Secret", "# Secret\nSECRET-SALARY-991\n")
	if _, err := g.notes.SetScope("Private", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	mk(t, g.notes, "", "Public", "# Public\n")
	mk(t, g.notes, "Public", "Plan", "# Plan\nPublic roadmap\n")
	mk(t, g.notes, "", "Draft", "# Draft\nCONFIDENTIAL-DRAFT-774\n")

	// (a) Chat on local OpenPage reads secret content.
	g.run(t, "Private/Secret", "Summarize my private page")
	if !strings.Contains(g.fake.bodies[1], "SECRET-SALARY-991") {
		t.Fatalf("expected tool result for open local page in turn 1: %s", g.fake.bodies[1])
	}

	// Switching to a shared note must NOT replay the local page's turn or tool outputs.
	g.run(t, "Public/Plan", "Draft a public update")
	assertBodyExcludes(t, g.fake.bodies[2], "shared note", "SECRET-SALARY-991", "Summarize my private page")
	assertViewsExclude(t, g.r.Views("Public/Plan"), "Views(Public/Plan)", "SECRET-SALARY-991", "Summarize my private page")
	assertViewsExclude(t, g.r.Views(""), "Views(\"\")", "SECRET-SALARY-991")

	// (c) Continuing chat on the same local OpenPage still replays its own prior turn.
	g.run(t, "Private/Secret", "Add one more detail")
	if !strings.Contains(g.fake.bodies[3], "SECRET-SALARY-991") || !strings.Contains(g.fake.bodies[3], "Summarize my private page") {
		t.Fatalf("expected prior local turn to remain available on same local page:\n%s", g.fake.bodies[3])
	}

	// (b) Chatting on a shared note that reads Draft, then switching Draft to local, stops replaying that turn.
	g.run(t, "Public/Plan", "Check Draft")
	if !strings.Contains(g.fake.bodies[5], "CONFIDENTIAL-DRAFT-774") {
		t.Fatalf("expected Draft read result while Draft was shared:\n%s", g.fake.bodies[5])
	}
	if _, err := g.notes.SetScope("Draft", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	g.run(t, "Public/Plan", "Finalize the public plan")
	assertBodyExcludes(t, g.fake.bodies[6], "after Draft->local", "CONFIDENTIAL-DRAFT-774", "Check Draft", "SECRET-SALARY-991")
	assertViewsExclude(t, g.r.Views("Public/Plan"), "Views after Draft->local", "CONFIDENTIAL-DRAFT-774", "Check Draft")
}
