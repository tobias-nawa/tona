// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func countSources(t *testing.T, f *fixture) int {
	t.Helper()
	list, err := f.files.List(sources.Filter{})
	if err != nil {
		t.Fatalf("list sources: %v", err)
	}
	return len(list)
}

func assertSourceNotUsedByNote(t *testing.T, f *fixture, srcID, notePath string) {
	t.Helper()
	src, err := f.files.Get(srcID)
	if err != nil {
		t.Fatalf("get source %s: %v", srcID, err)
	}
	for _, u := range src.UsedIn {
		if u.Kind == "note" && (u.Ref == notePath || strings.Contains(u.Title, notePath)) {
			t.Fatalf("local note %q leaked into UsedIn of shared source %s: %+v", notePath, srcID, src.UsedIn)
		}
	}
}

func TestCanvasChartInsertNoteLocalSourceRefusesSharedNoteNoOrphanPNG(t *testing.T) {
	fx := setupCanvasChartScopeFixture(t)
	if _, err := fx.f.notes.Create("", "SharedNote", "# SharedNote\n"); err != nil {
		t.Fatal(err)
	}

	widgets := []struct {
		name          string
		contentSource string
		specSource    string
	}{
		{"local source in content and spec", fx.localSrc.ID, fx.localSrc.ID},
		{"local source in spec only", "", fx.localSrc.ID},
		{"local doc with prefix", "", "doc:" + fx.localDoc.ID},
		{"local doc bare id", "", fx.localDoc.ID},
	}

	beforeSources := countSources(t, fx.f)
	for _, tc := range widgets {
		wid := postChartWidget(t, fx.f, fx.chatA, chartWidgetContent(tc.contentSource, tc.specSource))
		endpoint := "/api/chats/" + fx.chatA + "/canvas/" + wid + "/insert-note"
		assertSourceRestricted(t, fx.f, http.MethodPost, endpoint, `{"path":"SharedNote"}`)

		// Missing target note must also fail before creating any PNG source.
		missingRes := fx.f.do(t, fx.f.api(http.MethodPost, endpoint, `{"path":"NoSuchNote"}`))
		if missingRes.Code != http.StatusNotFound {
			t.Fatalf("%s missing note = %d %s; want 404", tc.name, missingRes.Code, missingRes.Body.String())
		}
	}

	if got := countSources(t, fx.f); got != beforeSources {
		t.Fatalf("rejected/failed insert-note orphaned PNG sources: got %d, want %d", got, beforeSources)
	}
	pg, err := fx.f.notes.Page("SharedNote")
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(pg.Text, "/media/") || strings.Contains(pg.Text, "Revenue") {
		t.Fatalf("shared note was modified by rejected local chart insert:\n%s", pg.Text)
	}
}

func TestCanvasChartInsertNoteLocalSourceCreatesLocalNoteAndLocalPNG(t *testing.T) {
	fx := setupCanvasChartScopeFixture(t)

	cases := []struct {
		name          string
		contentSource string
		specSource    string
		noteName      string
	}{
		{"local source", fx.localSrc.ID, fx.localSrc.ID, "Local Chart Export"},
		{"local doc", "", "doc:" + fx.localDoc.ID, "Local Doc Chart Export"},
	}

	for _, tc := range cases {
		wid := postChartWidget(t, fx.f, fx.chatA, chartWidgetContent(tc.contentSource, tc.specSource))
		endpoint := "/api/chats/" + fx.chatA + "/canvas/" + wid + "/insert-note"
		body, _ := json.Marshal(map[string]string{"name": tc.noteName})
		out := noteCall(t, fx.f, http.MethodPost, endpoint, string(body), http.StatusOK)

		notePath, _ := out["path"].(string)
		imgID, _ := out["image_source"].(string)
		if notePath == "" || imgID == "" {
			t.Fatalf("%s: expected path and image_source, got %+v", tc.name, out)
		}

		pg, err := fx.f.notes.Page(notePath)
		if err != nil {
			t.Fatalf("%s: read created note: %v", tc.name, err)
		}
		if pg.Scope != notes.ScopeLocal || !fx.f.notes.IsLocal(notePath) || !notes.HasLocalFrontmatter(pg.Text) {
			t.Fatalf("%s: created note must be local, got scope=%q isLocal=%v text=%q",
				tc.name, pg.Scope, fx.f.notes.IsLocal(notePath), pg.Text)
		}

		pngSrc, err := fx.f.files.Get(imgID)
		if err != nil {
			t.Fatalf("%s: get png source: %v", tc.name, err)
		}
		if !pngSrc.IsLocal() || pngSrc.ScopeOwner != fx.chatA {
			t.Fatalf("%s: png source must be local to %s, got scope=%q owner=%q",
				tc.name, fx.chatA, pngSrc.Scope, pngSrc.ScopeOwner)
		}
		if pngSrc.VisibleTo(fx.chatB) {
			t.Fatalf("%s: local png source must not be visible to %s", tc.name, fx.chatB)
		}
	}
}

func TestCanvasChartInsertNoteIntoExistingLocalNoteScopesPNGAndSkipsSharedUsedIn(t *testing.T) {
	fx := setupCanvasChartScopeFixture(t)
	if _, err := fx.f.notes.Create("", "SidecarPrivate", "# SidecarPrivate\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := fx.f.notes.SetScope("SidecarPrivate", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if _, err := fx.f.notes.Create("", "FrontPrivate", "---\nscope: local\n---\n\n# FrontPrivate\n"); err != nil {
		t.Fatal(err)
	}

	// Local chart into existing frontmatter-local note succeeds and marks PNG local.
	localWid := postChartWidget(t, fx.f, fx.chatA, chartWidgetContent(fx.localSrc.ID, fx.localSrc.ID))
	outLocal := noteCall(t, fx.f, http.MethodPost,
		"/api/chats/"+fx.chatA+"/canvas/"+localWid+"/insert-note",
		`{"path":"FrontPrivate"}`, http.StatusOK)
	localPNG, err := fx.f.files.Get(outLocal["image_source"].(string))
	if err != nil || !localPNG.IsLocal() || localPNG.ScopeOwner != fx.chatA {
		t.Fatalf("expected local PNG for local chart into local note, got %+v err=%v", localPNG, err)
	}

	// Shared chart into existing sidecar-local note marks PNG local and does not leak note into shared source UsedIn.
	sharedWid := postChartWidget(t, fx.f, fx.chatA, chartWidgetContent(fx.sharedSrc.ID, fx.sharedSrc.ID))
	outShared := noteCall(t, fx.f, http.MethodPost,
		"/api/chats/"+fx.chatA+"/canvas/"+sharedWid+"/insert-note",
		`{"path":"SidecarPrivate"}`, http.StatusOK)
	sharedPNG, err := fx.f.files.Get(outShared["image_source"].(string))
	if err != nil || !sharedPNG.IsLocal() || sharedPNG.ScopeOwner != fx.chatA {
		t.Fatalf("expected local PNG when target note is local, got %+v err=%v", sharedPNG, err)
	}
	assertSourceNotUsedByNote(t, fx.f, fx.sharedSrc.ID, "SidecarPrivate")
}

func TestNoteAttachSourceAndAgentSkipUsedInForLocalNotes(t *testing.T) {
	fx := setupCanvasChartScopeFixture(t)
	if _, err := fx.f.notes.Create("", "SharedAttach", "# SharedAttach\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := fx.f.notes.Create("", "SidecarLocalAttach", "# SidecarLocalAttach\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := fx.f.notes.SetScope("SidecarLocalAttach", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if _, err := fx.f.notes.Create("", "FrontLocalAttach", "---\nscope: local\n---\n\n# FrontLocalAttach\n"); err != nil {
		t.Fatal(err)
	}

	// HTTP attach-source on local notes must not record UsedIn on shared source.
	for _, notePath := range []string{"SidecarLocalAttach", "FrontLocalAttach"} {
		body, _ := json.Marshal(map[string]string{"path": notePath, "source_id": fx.sharedSrc.ID})
		noteCall(t, fx.f, http.MethodPost, "/api/notes/attach-source", string(body), http.StatusOK)
		assertSourceNotUsedByNote(t, fx.f, fx.sharedSrc.ID, notePath)
	}

	// Agent attach_source_to_page on open local notes must not record UsedIn on shared source.
	for _, notePath := range []string{"SidecarLocalAttach", "FrontLocalAttach"} {
		env := &agent.Env{Notes: fx.f.notes, Sources: fx.f.files, OpenPage: notePath}
		rawArgs, _ := json.Marshal(map[string]string{"path": notePath, "source_id": fx.sharedSrc.ID})
		res := env.Call("attach_source_to_page", string(rawArgs))
		if res.Failed {
			t.Fatalf("agent attach_source_to_page(%s) failed: %+v", notePath, res)
		}
		assertSourceNotUsedByNote(t, fx.f, fx.sharedSrc.ID, notePath)
	}

	// Shared note still records UsedIn on shared source.
	body, _ := json.Marshal(map[string]string{"path": "SharedAttach", "source_id": fx.sharedSrc.ID})
	noteCall(t, fx.f, http.MethodPost, "/api/notes/attach-source", string(body), http.StatusOK)
	src, err := fx.f.files.Get(fx.sharedSrc.ID)
	if err != nil {
		t.Fatal(err)
	}
	foundShared := false
	for _, u := range src.UsedIn {
		if u.Kind == "note" && u.Ref == "SharedAttach" {
			foundShared = true
		}
	}
	if !foundShared {
		t.Fatalf("expected shared note to be recorded in shared source UsedIn, got %+v", src.UsedIn)
	}
}
