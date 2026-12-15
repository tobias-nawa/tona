// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

type mutatingRouteCase struct {
	method, path, body string
	want               []int
}

// exemptMutatingRoutes lists paired-scoped mutating routes that act on no container with hidden children.
var exemptMutatingRoutes = map[string]string{
	"POST /api/chats":                              "creates an empty chat",
	"PATCH /api/chats/{id}":                        "renames only; the paired title is derived from shared messages",
	"POST /api/chats/{id}/messages":                "streaming turn; local state comes from the host engine path",
	"POST /api/audio/transcriptions":               "stateless transcription",
	"DELETE /api/devices/{id}":                     "device management, not workspace data",
	"POST /api/sessions/revoke-all":                "device management, not workspace data",
	"POST /api/models/use":                         "model selection",
	"POST /api/sync/push":                          "covered by TestSyncPushLocalAndUnwritablePathsAnswerIdentically",
	"POST /api/documents":                          "creates a new document",
	"POST /api/sources":                            "creates a new source",
	"POST /api/todos":                              "creates a new todo",
	"POST /api/chats/{id}/canvas":                  "creates a widget; sources checked by canvasContentAllowed (paired_tools_matrix)",
	"POST /api/chats/{id}/canvas/chart":            "creates a widget; sources checked by canvasContentAllowed (paired_tools_matrix)",
	"PUT /api/sources/{id}/keep":                   "retention flag on a source, covered by the source delete case id check",
	"PUT /api/documents/{seg1}/{seg2}":             "document sub-resource, resolved through loadVisibleDocument",
	"PUT /api/documents/{id}":                      "alias of PATCH /api/documents/{id}",
	"POST /api/documents/{id}/file":                "resolved through loadVisibleDocument",
	"POST /api/documents/{id}/retry":               "resolved through loadVisibleDocument",
	"POST /api/documents/{id}/undo":                "resolved through loadVisibleDocument",
	"POST /api/chats/{id}/canvas/{widget}/restore": "covered by the move and delete cases (same widget loader)",
}

func TestPairedMutatingRoutesRejectContainersWithLocalChildren(t *testing.T) {
	r, dev := newPairedToolRig(t)
	f := r.f
	f.cfg.Todos = r.todos
	s, h := newServer(f.cfg)
	f.h = h
	f.login(t)
	cases := mutatingRouteCases(t, r)
	for _, rm := range s.routes {
		if rm.Paired != PairedScoped || strings.HasPrefix(rm.Pattern, "GET ") {
			continue
		}
		_, hasCase := cases[rm.Pattern]
		_, exempt := exemptMutatingRoutes[rm.Pattern]
		if !hasCase && !exempt {
			t.Errorf("mutating paired-scoped route %q has neither a local-children case nor an exemption", rm.Pattern)
		}
	}
	for pattern, c := range cases {
		res := f.do(t, lanBearerRequest(c.method, c.path, c.body, dev.DeviceToken))
		if !slices.Contains(c.want, res.Code) {
			t.Errorf("paired %s = %d %s, want %v", pattern, res.Code, res.Body, c.want)
		}
	}
	assertLocalContainersIntact(t, r)
}

func assertLocalContainersIntact(t *testing.T, r *pairedToolRig) {
	t.Helper()
	f := r.f
	if _, err := f.store.Get(r.seed.chatID); err != nil {
		t.Fatalf("chat with hidden widgets vanished: %v", err)
	}
	if _, err := f.cfg.Canvas.Get(r.seed.chatID, r.seed.textID); err != nil {
		t.Fatalf("local widget vanished: %v", err)
	}
	if _, err := f.files.Get(r.seed.localSrc); err != nil {
		t.Fatalf("local source vanished: %v", err)
	}
	if pg, err := f.notes.Page("LocalVault"); err != nil || strings.Contains(pg.Text, "HACK") {
		t.Fatalf("local note changed: %v %q", err, pg.Text)
	}
	if _, err := f.notes.Page("LocalVault/Child"); err != nil {
		t.Fatalf("local note child vanished: %v", err)
	}
}

func mutatingRouteCases(t *testing.T, r *pairedToolRig) map[string]mutatingRouteCase {
	t.Helper()
	f := r.f
	chat := r.seed.chatID
	canv := "/api/chats/" + chat + "/canvas/"
	localTodos := r.todos.LocalIDs()
	if len(localTodos) == 0 {
		t.Fatal("seed has no local todo")
	}
	if _, err := f.notes.Create("LocalVault", "Child", "x"); err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	mixed := seedLocalChat(t, f, "Mixed",
		chats.Message{Role: "user", Content: "shared", Time: now},
		chats.Message{Role: "assistant", Content: "reply", Time: now},
		chats.Message{Role: "user", Content: "private", Scope: chats.ScopeLocal, Time: now})
	nf := []int{404}
	cases := map[string]mutatingRouteCase{
		"DELETE /api/chats/{id}":       {http.MethodDelete, "/api/chats/" + chat, "", []int{403}},
		"POST /api/chats/{id}/compact": {http.MethodPost, "/api/chats/" + mixed + "/compact", `{}`, []int{403}},
		"DELETE /api/sources/{id}":     {http.MethodDelete, "/api/sources/" + r.seed.localSrc, "", nf},
		"DELETE /api/documents/{id}":   {http.MethodDelete, "/api/documents/" + r.seed.localDoc, "", nf},
		"PATCH /api/documents/{id}":    {http.MethodPatch, "/api/documents/" + r.seed.localDoc, `{"folder":"X"}`, nf},
		"DELETE /api/todos/{id}":       {http.MethodDelete, "/api/todos/" + localTodos[0], "", nf},
		"PATCH /api/todos/{id}":        {http.MethodPatch, "/api/todos/" + localTodos[0], `{"title":"x"}`, nf},
		"POST /api/todos/{id}/toggle":  {http.MethodPost, "/api/todos/" + localTodos[0] + "/toggle", `{}`, nf},
		"POST /api/todos/restore":      {http.MethodPost, "/api/todos/restore", fmt.Sprintf(`{"id":%q}`, localTodos[0]), nf},
	}
	for k, v := range canvasMutatingCases(r, canv) {
		cases[k] = v
	}
	for k, v := range noteMutatingCases(r) {
		cases[k] = v
	}
	return cases
}

func canvasMutatingCases(r *pairedToolRig, canv string) map[string]mutatingRouteCase {
	nf := []int{404}
	w, c, k := r.seed.textID, r.seed.chartID, r.seed.clockID
	return map[string]mutatingRouteCase{
		"PUT /api/chats/{id}/canvas/{widget}":              {http.MethodPut, canv + w, `{"title":"x","content":{"text":"HACK"}}`, nf},
		"DELETE /api/chats/{id}/canvas/{widget}":           {http.MethodDelete, canv + w, "", nf},
		"POST /api/chats/{id}/canvas/{widget}/move":        {http.MethodPost, canv + w + "/move", `{"to":0}`, nf},
		"POST /api/chats/{id}/canvas/{widget}/undelete":    {http.MethodPost, canv + w + "/undelete", `{}`, nf},
		"POST /api/chats/{id}/canvas/{widget}/restore":     {http.MethodPost, canv + w + "/restore", `{"version":"1"}`, nf},
		"PUT /api/chats/{id}/canvas/{widget}/chart":        {http.MethodPut, canv + c + "/chart", `{"title":"Hacked"}`, nf},
		"POST /api/chats/{id}/canvas/{widget}/insert-note": {http.MethodPost, canv + c + "/insert-note", `{"path":"EmptyPublic"}`, nf},
		"POST /api/chats/{id}/canvas/{widget}/clock/fire":  {http.MethodPost, canv + k + "/clock/fire", `{}`, nf},
	}
}

func noteMutatingCases(r *pairedToolRig) map[string]mutatingRouteCase {
	nf := []int{404}
	return map[string]mutatingRouteCase{
		"POST /api/notes/pages":   {http.MethodPost, "/api/notes/pages", `{"parent":"LocalVault","name":"New","text":"x"}`, nf},
		"PUT /api/notes/page":     {http.MethodPut, "/api/notes/page", `{"path":"LocalVault","text":"HACK"}`, nf},
		"POST /api/notes/rename":  {http.MethodPost, "/api/notes/rename", `{"path":"LocalVault","name":"Renamed"}`, nf},
		"POST /api/notes/move":    {http.MethodPost, "/api/notes/move", `{"path":"LocalVault/Child","parent":""}`, nf},
		"POST /api/notes/delete":  {http.MethodPost, "/api/notes/delete", `{"path":"LocalVault","children":true}`, nf},
		"POST /api/notes/restore": {http.MethodPost, "/api/notes/restore", `{"path":"LocalVault","version":"0000000000000000001"}`, nf},
		"POST /api/notes/attach-source": {http.MethodPost, "/api/notes/attach-source",
			fmt.Sprintf(`{"path":"LocalVault","source_id":%q}`, r.seed.pubSrc), nf},
	}
}

func TestPairedDeleteChatAllowedWhenFullyShared(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	id := seedLocalChat(t, f, "Plain", chats.Message{Role: "user", Content: "hi", Time: time.Now().UTC()})
	if res := f.do(t, lanBearerRequest(http.MethodDelete, "/api/chats/"+id, "", dev.DeviceToken)); res.Code != http.StatusNoContent {
		t.Fatalf("paired delete of a shared chat = %d %s, want 204", res.Code, res.Body)
	}
}

func TestPairedDeleteChatRejectsLocalMessageAndLocalAttachmentSource(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	now := time.Now().UTC()
	mixed := seedLocalChat(t, f, "Mixed",
		chats.Message{Role: "user", Content: "shared", Time: now},
		chats.Message{Role: "user", Content: "private", Scope: chats.ScopeLocal, Time: now})
	src, err := f.files.AddScoped("p.png", sources.Uploaded, "x", strings.NewReader("png"), sources.ScopeLocal, "chat")
	must(t, err)
	viaSource := seedLocalChat(t, f, "Via source", chats.Message{Role: "user", Content: "look", Time: now,
		Attachments: []chats.Attachment{{Name: "p.png", Kind: "image", Mime: "image/png", SourceID: src.ID}}})
	for _, id := range []string{mixed, viaSource} {
		if res := f.do(t, lanBearerRequest(http.MethodDelete, "/api/chats/"+id, "", dev.DeviceToken)); res.Code != http.StatusForbidden {
			t.Fatalf("paired delete of chat %s = %d %s, want 403", id, res.Code, res.Body)
		}
		if _, err := f.store.Get(id); err != nil {
			t.Fatalf("chat %s was deleted: %v", id, err)
		}
		if res := f.do(t, f.api(http.MethodDelete, "/api/chats/"+id, "")); res.Code != http.StatusNoContent {
			t.Fatalf("desktop delete = %d, want 204", res.Code)
		}
	}
}

// TestScopeChangePropagatesToDerivedArtifacts marks a sent message local and expects its inline image to leave every
// paired surface: the source list, the original, and /media.
func TestScopeChangePropagatesToDerivedArtifacts(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	now := time.Now().UTC()
	chatID := seedLocalChat(t, f, "Images", chats.Message{Role: "user", Content: "see image", Time: now})
	src, err := f.files.Add("shot.png", sources.Uploaded, "Attached in chat", strings.NewReader("\x89PNG-bytes"))
	must(t, err)
	must(t, f.files.RecordUse(src.ID, sources.Use{Kind: "chat", Ref: chatID, Title: "Images"}))
	other, err := f.files.Add("shared.png", sources.Uploaded, "Attached in chat", strings.NewReader("\x89PNG-2"))
	must(t, err)
	must(t, f.files.RecordUse(other.ID, sources.Use{Kind: "chat", Ref: chatID, Title: "Images"}))
	must(t, f.files.RecordUse(other.ID, sources.Use{Kind: "note", Ref: "Somewhere", Title: "Somewhere"}))
	_, err = f.store.Append(chatID, chats.Message{Role: "user", Content: "second", Time: now, Attachments: []chats.Attachment{
		{Name: "shot.png", Kind: "image", Mime: "image/png", SourceID: src.ID},
		{Name: "shared.png", Kind: "image", Mime: "image/png", SourceID: other.ID},
	}})
	must(t, err)

	listed := func() string {
		return f.do(t, lanBearerRequest(http.MethodGet, "/api/sources", "", dev.DeviceToken)).Body.String()
	}
	if body := listed(); !strings.Contains(body, src.ID) {
		t.Fatalf("shared source missing from paired list before the change: %s", body)
	}
	if res := f.do(t, f.api(http.MethodPatch, "/api/chats/"+chatID+"/messages/1/scope", `{"scope":"local"}`)); res.Code != http.StatusOK {
		t.Fatalf("mark message local = %d %s", res.Code, res.Body)
	}
	if body := listed(); strings.Contains(body, src.ID) {
		t.Fatalf("source of a local message still in paired /api/sources: %s", body)
	}
	for _, p := range []string{"/media/" + src.ID, "/api/sources/" + src.ID, "/api/sources/" + src.ID + "/original", "/api/sources/" + src.ID + "/text"} {
		if res := f.do(t, lanBearerRequest(http.MethodGet, p, "", dev.DeviceToken)); res.Code != http.StatusNotFound {
			t.Fatalf("paired GET %s = %d, want 404", p, res.Code)
		}
	}
	got, err := f.files.Get(src.ID)
	must(t, err)
	if !got.IsLocal() || got.ScopeOwner != chatID {
		t.Fatalf("source = scope %q owner %q, want local owned by the chat", got.Scope, got.ScopeOwner)
	}
	if kept, err := f.files.Get(other.ID); err != nil || kept.IsLocal() {
		t.Fatalf("source also used by a note must stay shared: %+v %v", kept, err)
	}
	c, err := f.store.Get(chatID)
	must(t, err)
	if c.Messages[1].Attachments[0].Scope != chats.ScopeLocal {
		t.Fatalf("attachment scope = %q, want local", c.Messages[1].Attachments[0].Scope)
	}
}

func TestPairedNoteVersionsHideHistoryWrittenWhileLocal(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	_, err := f.notes.Create("", "Diary", "# first\n")
	must(t, err)
	_, err = f.notes.SetScope("Diary", notes.ScopeLocal)
	must(t, err)
	pg, err := f.notes.Page("Diary")
	must(t, err)
	_, err = f.notes.Save("Diary", "# SIDECAR-LOCAL-SECRET\n", pg.Rev)
	must(t, err)
	_, err = f.notes.SetScope("Diary", notes.ScopeShared)
	must(t, err)
	pg, err = f.notes.Page("Diary")
	must(t, err)
	_, err = f.notes.Save("Diary", "# now shared\n", pg.Rev)
	must(t, err)

	vs, err := f.notes.Versions("Diary")
	must(t, err)
	var secretID string
	for _, v := range vs {
		if txt, _ := f.notes.Version("Diary", v.ID); strings.Contains(txt, "SIDECAR-LOCAL-SECRET") {
			secretID = v.ID
		}
	}
	if secretID == "" {
		t.Fatal("version written while local is missing")
	}
	res := f.do(t, lanBearerRequest(http.MethodGet, "/api/notes/versions?path=Diary", "", dev.DeviceToken))
	if res.Code != http.StatusOK || strings.Contains(res.Body.String(), secretID) {
		t.Fatalf("paired versions = %d %s, must hide %s", res.Code, res.Body, secretID)
	}
	if res := f.do(t, lanBearerRequest(http.MethodGet, "/api/notes/version?path=Diary&id="+secretID, "", dev.DeviceToken)); res.Code != http.StatusNotFound {
		t.Fatalf("paired GET version written while local = %d, want 404", res.Code)
	}
	body := fmt.Sprintf(`{"path":"Diary","version":%q}`, secretID)
	if res := f.do(t, lanBearerRequest(http.MethodPost, "/api/notes/restore", body, dev.DeviceToken)); res.Code != http.StatusNotFound {
		t.Fatalf("paired restore of a version written while local = %d, want 404", res.Code)
	}
	if res := f.do(t, f.api(http.MethodGet, "/api/notes/version?path=Diary&id="+secretID, "")); res.Code != http.StatusOK {
		t.Fatalf("desktop GET version = %d, want 200", res.Code)
	}
}

func TestPairedVirtualFolderOfLocalChildrenIsNotFound(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	_, err := f.notes.CreatePathAs(notes.Actor{}, "Vault/Secret", "x")
	must(t, err)
	_, err = f.notes.SetScope("Vault/Secret", notes.ScopeLocal)
	must(t, err)
	_, err = f.notes.CreatePathAs(notes.Actor{}, "Open/Kid", "x")
	must(t, err)
	if pg, err := f.notes.Page("Vault"); err != nil || !pg.Virtual {
		t.Skipf("fixture could not build a virtual folder: %v %+v", err, pg)
	}
	if res := f.do(t, lanBearerRequest(http.MethodGet, "/api/notes/page?path=Vault", "", dev.DeviceToken)); res.Code != http.StatusNotFound {
		t.Fatalf("paired virtual folder with only local children = %d %s, want 404", res.Code, res.Body)
	}
	if res := f.do(t, lanBearerRequest(http.MethodGet, "/api/notes/page?path=Open", "", dev.DeviceToken)); res.Code != http.StatusOK {
		t.Fatalf("paired virtual folder with a shared child = %d, want 200", res.Code)
	}
	if res := f.do(t, f.api(http.MethodGet, "/api/notes/page?path=Vault", "")); res.Code != http.StatusOK {
		t.Fatalf("desktop virtual folder = %d, want 200", res.Code)
	}
}
