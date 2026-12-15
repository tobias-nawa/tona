// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

var reRouteParam = regexp.MustCompile(`\{[^}]+\}`)

func instantiateRoutePattern(pattern string) (method, path string) {
	parts := strings.SplitN(pattern, " ", 2)
	method, path = parts[0], parts[1]
	path = reRouteParam.ReplaceAllStringFunc(path, func(tok string) string {
		switch tok {
		case "{index}", "{num}", "{n}":
			return "1"
		default:
			return "0123456789abcdef0123456789abcdef"
		}
	})
	return method, path
}

func TestAllRegisteredRoutesDeclarePairedPolicyAndBlockDesktopOnly(t *testing.T) {
	f, _, _, _ := newPairedPrivacyFixture(t)
	s, h := newServer(f.cfg)
	f.h = h
	f.login(t)
	dev, devCookie := pairDeviceVia(t, f, "/api/pair/exchange", "Policy Phone", "ios")

	if len(s.routes) == 0 {
		t.Fatal("expected registered routes")
	}
	desktopOnlyCount := 0
	for _, rm := range s.routes {
		if rm.Paired == PairedPolicyUnset {
			t.Errorf("route %q has PairedPolicyUnset", rm.Pattern)
			continue
		}
		if rm.Paired != PairedDesktopOnly {
			continue
		}
		desktopOnlyCount++
		method, path := instantiateRoutePattern(rm.Pattern)
		body := ""
		if method == http.MethodPost || method == http.MethodPut || method == http.MethodPatch {
			body = `{}`
		}
		res := f.do(t, lanBearerRequest(method, path, body, dev.DeviceToken))
		if res.Code != http.StatusForbidden {
			t.Errorf("paired Bearer %s = %d %s, want 403", rm.Pattern, res.Code, res.Body)
		}
		if resCookie := f.do(t, lanAPIRequest(method, path, body, devCookie)); resCookie.Code != http.StatusForbidden {
			t.Errorf("paired Cookie %s = %d %s, want 403", rm.Pattern, resCookie.Code, resCookie.Body)
		}
	}
	if desktopOnlyCount < 50 {
		t.Fatalf("desktopOnlyCount = %d, expected comprehensive desktop-only coverage", desktopOnlyCount)
	}
	// Disambiguated PUT /api/documents/rules/{id} must also reject paired devices with 403.
	if res := f.do(t, lanBearerRequest(http.MethodPut, "/api/documents/rules/rule-1", `{}`, dev.DeviceToken)); res.Code != http.StatusForbidden {
		t.Fatalf("paired PUT /api/documents/rules/rule-1 = %d %s, want 403", res.Code, res.Body)
	}
}

func TestPairedDeviceSelfRevokeAllowedOtherRevokeForbidden(t *testing.T) {
	f, _, devA, _ := newPairedPrivacyFixture(t)
	devB, _ := pairDeviceVia(t, f, "/api/pair/exchange", "Other Tablet", "android")

	if res := f.do(t, lanBearerRequest(http.MethodDelete, "/api/devices/"+devB.DeviceID, "", devA.DeviceToken)); res.Code != http.StatusForbidden {
		t.Fatalf("paired device revoking another device = %d %s, want 403", res.Code, res.Body)
	}
	if res := f.do(t, lanBearerRequest(http.MethodDelete, "/api/devices/"+devA.DeviceID, "", devA.DeviceToken)); res.Code != http.StatusOK {
		t.Fatalf("paired device revoking self = %d %s, want 200", res.Code, res.Body)
	}
}

func TestPairedDeviceF4ChatCompactSendRenameDeleteIsolation(t *testing.T) {
	var seenBodies []string
	engSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/status":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ready","model":"test","lookback":{"enabled":false}}`))
		case "/v1/chat/completions":
			raw, _ := io.ReadAll(r.Body)
			seenBodies = append(seenBodies, string(raw))
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Shared reply\"},\"finish_reason\":null}]}\n\n"))
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"))
			_, _ = w.Write([]byte("data: [DONE]\n\n"))
		default:
			http.NotFound(w, r)
		}
	}))
	defer engSrv.Close()

	f, devStore := newPersistentLANFixture(t, filepath.Join(t.TempDir(), "devices.db"))
	t.Cleanup(func() { _ = devStore.Close() })
	engFixture := newFixture(t, engSrv.URL, "")
	f.cfg.Engine = engFixture.cfg.Engine
	f.cfg.ChatAgent = engFixture.cfg.ChatAgent
	f.h = New(f.cfg)
	f.login(t)
	dev, _ := pairDeviceVia(t, f, "/api/pair/exchange", "Phone", "ios")

	seeds := seedPairedPrivacyChats(t, f)
	locSrc, err := f.files.AddScoped("chat-secret.txt", sources.Uploaded, "Uploaded", strings.NewReader("LOCAL-SRC-777"), sources.ScopeLocal, seeds.mixedID)
	if err != nil {
		t.Fatal(err)
	}

	// All-local chat: compact, rename, delete, and sendMessage all return 404.
	for _, tc := range []struct{ method, path, body string }{
		{http.MethodPost, "/api/chats/" + seeds.allLocalID + "/compact", `{}`},
		{http.MethodPatch, "/api/chats/" + seeds.allLocalID, `{"title":"Renamed"}`},
		{http.MethodDelete, "/api/chats/" + seeds.allLocalID, ""},
		{http.MethodPost, "/api/chats/" + seeds.allLocalID + "/messages", `{"content":"probe"}`},
	} {
		if res := f.do(t, lanBearerRequest(tc.method, tc.path, tc.body, dev.DeviceToken)); res.Code != http.StatusNotFound {
			t.Fatalf("paired %s %s = %d %s, want 404", tc.method, tc.path, res.Code, res.Body)
		}
	}

	// Mixed chat: compact returns 403; attaching chat-owned local source fails; sending shared turn strips local history & auto-title.
	if res := f.do(t, lanBearerRequest(http.MethodPost, "/api/chats/"+seeds.mixedID+"/compact", `{}`, dev.DeviceToken)); res.Code != http.StatusForbidden {
		t.Fatalf("paired compact mixed chat = %d %s, want 403", res.Code, res.Body)
	}
	badAtt := `{"content":"read it","attachments":[{"name":"chat-secret.txt","kind":"document","mime":"text/plain","source_id":"` + locSrc.ID + `"}]}`
	if res := f.do(t, lanBearerRequest(http.MethodPost, "/api/chats/"+seeds.mixedID+"/messages", badAtt, dev.DeviceToken)); res.Code != http.StatusBadRequest {
		t.Fatalf("paired attach chat-owned local source = %d %s, want 400", res.Code, res.Body)
	}
	sendRes := f.do(t, lanBearerRequest(http.MethodPost, "/api/chats/"+seeds.mixedID+"/messages", `{"content":"Follow up"}`, dev.DeviceToken))
	if sendRes.Code != http.StatusOK {
		t.Fatalf("paired sendMessage mixed chat = %d %s", sendRes.Code, sendRes.Body)
	}
	if strings.Contains(sendRes.Body.String(), "DIAG-991") {
		t.Fatalf("paired sendMessage start event leaked local auto-title: %s", sendRes.Body)
	}
	if len(seenBodies) == 0 || strings.Contains(seenBodies[0], "DIAG-991") || strings.Contains(seenBodies[0], "private.txt") {
		t.Fatalf("paired sendMessage leaked local turns to engine: %v", seenBodies)
	}
}

func TestPairedDeviceF5NotesVersionsRestoreAttachAndLocalCreate(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	seeds := seedPairedPrivacyNotes(t, f)
	locSrc, err := f.files.AddScoped("secret-attach.txt", sources.Uploaded, "Uploaded", strings.NewReader("TOP-SECRET"), sources.ScopeLocal, "PublicNote")
	if err != nil {
		t.Fatal(err)
	}
	pubSrc, err := f.files.Add("public-attach.txt", sources.Uploaded, "Uploaded", strings.NewReader("PUBLIC"))
	if err != nil {
		t.Fatal(err)
	}

	// GET /api/notes/versions on PublicNote filters out historical local-frontmatter version.
	versRes := f.do(t, lanBearerRequest(http.MethodGet, "/api/notes/versions?path=PublicNote", "", dev.DeviceToken))
	if versRes.Code != http.StatusOK || strings.Contains(versRes.Body.String(), seeds.histLocalVerID) || !strings.Contains(versRes.Body.String(), seeds.histSharedVerID) {
		t.Fatalf("paired GET /api/notes/versions leaked local version: %d %s", versRes.Code, versRes.Body)
	}

	// Mutations targeting local notes, local versions, or local sources return 404.
	for _, tc := range []struct{ method, path, body string }{
		{http.MethodPost, "/api/notes/restore", `{"path":"LocalVault","version":"` + seeds.localVerID + `"}`},
		{http.MethodPost, "/api/notes/restore", `{"path":"PublicNote","version":"` + seeds.histLocalVerID + `"}`},
		{http.MethodPost, "/api/notes/attach-source", `{"path":"LocalVault","source_id":"` + pubSrc.ID + `"}`},
		{http.MethodPost, "/api/notes/attach-source", `{"path":"PublicNote","source_id":"` + locSrc.ID + `"}`},
		{http.MethodPut, "/api/notes/page", `{"path":"LocalVault","text":"overwrite","rev":"any"}`},
		{http.MethodPost, "/api/notes/pages", `{"parent":"LocalVault","name":"Child","text":"hi"}`},
		{http.MethodPost, "/api/notes/rename", `{"path":"LocalVault","name":"Renamed"}`},
		{http.MethodPost, "/api/notes/move", `{"path":"LocalVault","parent":""}`},
		{http.MethodPost, "/api/notes/move", `{"path":"PublicNote","parent":"LocalVault"}`},
		{http.MethodPost, "/api/notes/delete", `{"path":"LocalVault","children":false}`},
	} {
		if res := f.do(t, lanBearerRequest(tc.method, tc.path, tc.body, dev.DeviceToken)); res.Code != http.StatusNotFound {
			t.Fatalf("paired %s %s %s = %d %s, want 404", tc.method, tc.path, tc.body, res.Code, res.Body)
		}
	}

	// Shared attach-source succeeds and redacts local backlinks.
	attRes := f.do(t, lanBearerRequest(http.MethodPost, "/api/notes/attach-source", `{"path":"PublicNote","source_id":"`+pubSrc.ID+`"}`, dev.DeviceToken))
	if attRes.Code != http.StatusOK || strings.Contains(attRes.Body.String(), "LocalVault") {
		t.Fatalf("paired attach-source leaked LocalVault: %d %s", attRes.Code, attRes.Body)
	}
}

func TestDesktopAtomicLocalNoteCreateAndPairedRejection(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	if res := f.do(t, f.api(http.MethodPost, "/api/notes/pages", `{"parent":"","name":"BadScope","text":"x","scope":"bogus"}`)); res.Code != http.StatusBadRequest {
		t.Fatalf("desktop create bad scope = %d %s, want 400", res.Code, res.Body)
	}
	if res := f.do(t, lanBearerRequest(http.MethodPost, "/api/notes/pages", `{"parent":"","name":"PairedLocal","text":"x","scope":"local"}`, dev.DeviceToken)); res.Code != http.StatusForbidden {
		t.Fatalf("paired create local note = %d %s, want 403", res.Code, res.Body)
	}
	locCreate := f.do(t, f.api(http.MethodPost, "/api/notes/pages", `{"parent":"","name":"AtomicLocal","text":"# Private Answer","scope":"local"}`))
	if locCreate.Code != http.StatusCreated {
		t.Fatalf("desktop create local note = %d %s", locCreate.Code, locCreate.Body)
	}
	var pg notes.Page
	if err := json.Unmarshal(locCreate.Body.Bytes(), &pg); err != nil || pg.Scope != notes.ScopeLocal || !f.notes.IsLocal("AtomicLocal") {
		t.Fatalf("expected atomic local note, got page=%+v isLocal=%v err=%v", pg, f.notes.IsLocal("AtomicLocal"), err)
	}
}

func TestPairedDeviceF6DocumentsMutationsAndSharedFolders(t *testing.T) {
	f, docs, dev, _ := newPairedPrivacyFixture(t)
	ctx := context.Background()

	pubDoc, err := docs.Ingest(ctx, "public.txt", []byte("Public doc"), nil)
	if err != nil {
		t.Fatal(err)
	}
	pubFolder := "SharedFolder"
	if _, err := docs.UpdateFields(pubDoc.ID, documents.FieldPatch{Folder: &pubFolder}, "user"); err != nil {
		t.Fatal(err)
	}
	locDoc, err := docs.Ingest(ctx, "secret-tax.txt", []byte("Local tax"), nil)
	if err != nil {
		t.Fatal(err)
	}
	locFolder := "SecretMedicalFolder"
	if _, err := docs.UpdateFields(locDoc.ID, documents.FieldPatch{Folder: &locFolder}, "user"); err != nil {
		t.Fatal(err)
	}
	if _, err := docs.SetScope(locDoc.ID, documents.ScopeLocal, ""); err != nil {
		t.Fatal(err)
	}

	// Paired GET /api/documents excludes local-only folder; desktop still sees it.
	pairedList := f.do(t, lanBearerRequest(http.MethodGet, "/api/documents", "", dev.DeviceToken))
	if pairedList.Code != http.StatusOK || strings.Contains(pairedList.Body.String(), locFolder) || !strings.Contains(pairedList.Body.String(), pubFolder) {
		t.Fatalf("paired GET /api/documents leaked local folder: %d %s", pairedList.Code, pairedList.Body)
	}
	deskList := f.do(t, f.api(http.MethodGet, "/api/documents", ""))
	if deskList.Code != http.StatusOK || !strings.Contains(deskList.Body.String(), locFolder) {
		t.Fatalf("desktop GET /api/documents missing local folder: %d %s", deskList.Code, deskList.Body)
	}

	// All mutating routes on local documents return 404 to paired devices.
	for _, tc := range []struct{ method, path, body string }{
		{http.MethodPatch, "/api/documents/" + locDoc.ID, `{"title":"Hacked"}`},
		{http.MethodPut, "/api/documents/" + locDoc.ID, `{"title":"Hacked"}`},
		{http.MethodPost, "/api/documents/" + locDoc.ID + "/file", `{}`},
		{http.MethodPost, "/api/documents/" + locDoc.ID + "/retry", `{}`},
		{http.MethodPost, "/api/documents/" + locDoc.ID + "/undo", `{}`},
		{http.MethodPut, "/api/documents/" + locDoc.ID + "/line-items", `{"line_items":[]}`},
		{http.MethodDelete, "/api/documents/" + locDoc.ID, ""},
	} {
		if res := f.do(t, lanBearerRequest(tc.method, tc.path, tc.body, dev.DeviceToken)); res.Code != http.StatusNotFound {
			t.Fatalf("paired %s %s = %d %s, want 404", tc.method, tc.path, res.Code, res.Body)
		}
	}
}

func TestPairedDeviceF7SourcesAndCanvasLocalWidgets(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	now := time.Now().UTC()
	chatID := seedLocalChat(t, f, "Shared Chat", chats.Message{Role: "user", Content: "Hello", Time: now})
	locSrc, err := f.files.AddScoped("priv.csv", sources.Uploaded, "Uploaded", strings.NewReader("x,y\nA,1\nB,2\n"), sources.ScopeLocal, chatID)
	if err != nil {
		t.Fatal(err)
	}

	// Source keep & delete on local source return 404 for paired devices.
	if res := f.do(t, lanBearerRequest(http.MethodPut, "/api/sources/"+locSrc.ID+"/keep", `{"keep":true}`, dev.DeviceToken)); res.Code != http.StatusNotFound {
		t.Fatalf("paired PUT source keep = %d %s, want 404", res.Code, res.Body)
	}
	if res := f.do(t, lanBearerRequest(http.MethodDelete, "/api/sources/"+locSrc.ID, "", dev.DeviceToken)); res.Code != http.StatusNotFound {
		t.Fatalf("paired DELETE local source = %d %s, want 404", res.Code, res.Body)
	}

	// Desktop adds a local text widget (D5-02 + canvas.clean preserving Local).
	addRes := f.do(t, f.api(http.MethodPost, "/api/chats/"+chatID+"/canvas", `{"type":"text","title":"Private Note","content":{"text":"LOCAL-CANVAS-999","local":true}}`))
	if addRes.Code != http.StatusCreated {
		t.Fatalf("desktop add local text widget = %d %s", addRes.Code, addRes.Body)
	}
	var locWgt canvas.Widget
	if err := json.Unmarshal(addRes.Body.Bytes(), &locWgt); err != nil || !locWgt.Content.Local {
		t.Fatalf("expected Content.Local=true preserved, got %+v err=%v", locWgt, err)
	}

	// Paired GET /canvas hides local text widget, and paired mutations/versions on it are blocked.
	listRes := f.do(t, lanBearerRequest(http.MethodGet, "/api/chats/"+chatID+"/canvas", "", dev.DeviceToken))
	if listRes.Code != http.StatusOK || strings.Contains(listRes.Body.String(), "LOCAL-CANVAS-999") {
		t.Fatalf("paired GET canvas leaked local widget: %d %s", listRes.Code, listRes.Body)
	}
	if res := f.do(t, lanBearerRequest(http.MethodPost, "/api/chats/"+chatID+"/canvas", `{"type":"text","title":"X","content":{"text":"x","local":true}}`, dev.DeviceToken)); res.Code != http.StatusForbidden {
		t.Fatalf("paired POST local canvas widget = %d %s, want 403", res.Code, res.Body)
	}
	base := "/api/chats/" + chatID + "/canvas/" + locWgt.ID
	for _, tc := range []struct{ method, path, body string }{
		{http.MethodPut, base, `{"title":"Tampered","rev":1}`},
		{http.MethodDelete, base, ""},
		{http.MethodPost, base + "/move", `{"to":0}`},
		{http.MethodGet, base + "/versions", ""},
		{http.MethodPost, base + "/restore", `{"version":"v1"}`},
	} {
		if res := f.do(t, lanBearerRequest(tc.method, tc.path, tc.body, dev.DeviceToken)); res.Code != http.StatusNotFound {
			t.Fatalf("paired %s %s = %d %s, want 404", tc.method, tc.path, res.Code, res.Body)
		}
	}
}

func TestPairedDeviceF7CanvasLocalCharts(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	chatID := seedLocalChat(t, f, "Shared Chat", chats.Message{Role: "user", Content: "Hello", Time: time.Now().UTC()})
	locSrc, err := f.files.AddScoped("priv.csv", sources.Uploaded, "Uploaded", strings.NewReader("x,y\nA,1\nB,2\n"), sources.ScopeLocal, chatID)
	if err != nil {
		t.Fatal(err)
	}

	chartPayload := `{"title":"Secret Chart","spec":{"kind":"bar","source":"` + locSrc.ID + `","sheet":"priv","x":"x","y":["y"]}}`
	if res := f.do(t, lanBearerRequest(http.MethodPost, "/api/chats/"+chatID+"/canvas/chart", chartPayload, dev.DeviceToken)); res.Code != http.StatusBadRequest {
		t.Fatalf("paired create chart from local source = %d %s, want 400", res.Code, res.Body)
	}
	chRes := f.do(t, f.api(http.MethodPost, "/api/chats/"+chatID+"/canvas/chart", chartPayload))
	if chRes.Code != http.StatusCreated {
		t.Fatalf("desktop create local chart = %d %s", chRes.Code, chRes.Body)
	}
	var chWgt canvas.Widget
	if err := json.Unmarshal(chRes.Body.Bytes(), &chWgt); err != nil {
		t.Fatal(err)
	}
	chBase := "/api/chats/" + chatID + "/canvas/" + chWgt.ID
	for _, tc := range []struct{ method, path, body string }{
		{http.MethodPut, chBase + "/chart", `{"title":"Hack","rev":1,"spec":{"kind":"bar","source":"` + locSrc.ID + `","sheet":"priv","x":"x","y":["y"]}}`},
		{http.MethodGet, chBase + "/chart.svg", ""},
		{http.MethodGet, chBase + "/chart.png", ""},
		{http.MethodPost, chBase + "/insert-note", `{"name":"Leak"}`},
	} {
		if res := f.do(t, lanBearerRequest(tc.method, tc.path, tc.body, dev.DeviceToken)); res.Code != http.StatusNotFound {
			t.Fatalf("paired %s %s = %d %s, want 404", tc.method, tc.path, res.Code, res.Body)
		}
	}
}

func TestPairedDeviceAgentToolPolicyParity(t *testing.T) {
	schedStore, err := schedule.Open(filepath.Join(t.TempDir(), "sched.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = schedStore.Close() })
	c := &agent.Canvas{
		Web:      &websearch.Service{},
		Schedule: schedStore,
	}
	deskReg := c.RegistryFor(false)
	pairedReg := c.RegistryFor(true)
	desktopOnlyTools := []string{"schedule", "web_search", "web_fetch"}
	for _, name := range desktopOnlyTools {
		if _, ok := deskReg.Get(name); !ok {
			t.Fatalf("desktop registry missing expected tool %q", name)
		}
		if _, ok := pairedReg.Get(name); ok {
			t.Fatalf("paired registry must omit desktop-only tool %q", name)
		}
	}
	// Verify ChatRunner.Run omits desktop-only tools from the /v1/chat/completions payload on paired requests.
	var seenReq string
	engSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/chat/completions":
			raw, _ := io.ReadAll(r.Body)
			seenReq = string(raw)
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"OK\"},\"finish_reason\":null}]}\n\n"))
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"))
			_, _ = w.Write([]byte("data: [DONE]\n\n"))
		default:
			http.NotFound(w, r)
		}
	}))
	defer engSrv.Close()

	f, _, dev, _ := newPairedPrivacyFixture(t)
	engFixture := newFixture(t, engSrv.URL, "")
	f.cfg.Engine = engFixture.cfg.Engine
	f.cfg.ChatAgent = &agent.ChatRunner{
		Engine:   engFixture.cfg.Engine,
		Canvas:   f.cfg.Canvas,
		Sources:  f.files,
		Notes:    f.notes,
		Web:      &websearch.Service{},
		Schedule: schedStore,
	}
	f.h = New(f.cfg)
	chatID := seedLocalChat(t, f, "Shared Chat", chats.Message{Role: "user", Content: "Hi", Time: time.Now().UTC()})
	res := f.do(t, lanBearerRequest(http.MethodPost, "/api/chats/"+chatID+"/messages", `{"content":"Check schedule"}`, dev.DeviceToken))
	if res.Code != http.StatusOK {
		t.Fatalf("paired chat send = %d %s", res.Code, res.Body)
	}
	for _, name := range desktopOnlyTools {
		if strings.Contains(seenReq, `"name":"`+name+`"`) {
			t.Fatalf("paired ChatRunner sent desktop-only tool %q to engine: %s", name, seenReq)
		}
	}
}

func assertPairedI18nOK(t *testing.T, f *fixture, label string, req *http.Request) {
	t.Helper()
	res := f.do(t, req)
	if res.Code != http.StatusOK {
		t.Fatalf("paired %s GET /api/i18n = %d %s, want 200", label, res.Code, res.Body)
	}
	var payload struct {
		Locale          string            `json:"locale"`
		NeedsOnboarding bool              `json:"needs_onboarding"`
		Strings         map[string]string `json:"strings"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &payload); err != nil {
		t.Fatalf("paired %s GET /api/i18n decode: %v", label, err)
	}
	if payload.NeedsOnboarding || payload.Locale == "" || len(payload.Strings) == 0 {
		t.Fatalf("paired %s GET /api/i18n unexpected payload: locale=%q needs_onboarding=%v strings=%d",
			label, payload.Locale, payload.NeedsOnboarding, len(payload.Strings))
	}
}

func TestPairedPhoneBrowserBootEndpoints(t *testing.T) {
	f, _, dev, devCookie := newPairedPrivacyFixture(t)
	if deskI18n := f.do(t, f.api(http.MethodGet, "/api/i18n", "")); deskI18n.Code != http.StatusOK {
		t.Fatalf("desktop GET /api/i18n = %d %s", deskI18n.Code, deskI18n.Body)
	}
	assertPairedI18nOK(t, f, "cookie", lanAPIRequest(http.MethodGet, "/api/i18n", "", devCookie))
	assertPairedI18nOK(t, f, "bearer", lanBearerRequest(http.MethodGet, "/api/i18n", "", dev.DeviceToken))

	if res := f.do(t, lanAPIRequest(http.MethodGet, "/api/session", "", devCookie)); res.Code != http.StatusNoContent {
		t.Fatalf("paired cookie GET /api/session = %d, want 204", res.Code)
	}
	infoRes := f.do(t, lanAPIRequest(http.MethodGet, "/api/devices/info", "", devCookie))
	if infoRes.Code != http.StatusOK || !strings.Contains(infoRes.Body.String(), `"paired_device":true`) {
		t.Fatalf("paired GET /api/devices/info = %d %s, want paired_device:true", infoRes.Code, infoRes.Body)
	}
	deskInfoRes := f.do(t, f.api(http.MethodGet, "/api/devices/info", ""))
	if deskInfoRes.Code != http.StatusOK || !strings.Contains(deskInfoRes.Body.String(), `"paired_device":false`) {
		t.Fatalf("desktop GET /api/devices/info = %d %s, want paired_device:false", deskInfoRes.Code, deskInfoRes.Body)
	}
	for _, path := range []string{"/api/engine", "/api/status", "/api/devices"} {
		res := f.do(t, lanAPIRequest(http.MethodGet, path, "", devCookie))
		if res.Code != http.StatusForbidden || !strings.Contains(res.Body.String(), `"desktop_only"`) {
			t.Fatalf("paired cookie GET %s = %d %s, want 403 desktop_only", path, res.Code, res.Body)
		}
	}
}

// The phone's Up/Down index counts the list it was shown, which hides local widgets.
func TestPairedDeviceCanvasMoveCountsVisibleWidgets(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	chatID := seedLocalChat(t, f, "Shared Chat", chats.Message{Role: "user", Content: "Hello", Time: time.Now().UTC()})
	var ids []string
	for _, c := range []struct{ title, local string }{{"A", "false"}, {"H", "true"}, {"B", "false"}, {"C", "false"}} {
		body := `{"type":"text","title":"` + c.title + `","content":{"text":"t` + c.title + `","local":` + c.local + `}}`
		res := f.do(t, f.api(http.MethodPost, "/api/chats/"+chatID+"/canvas", body))
		var w canvas.Widget
		if res.Code != http.StatusCreated || json.Unmarshal(res.Body.Bytes(), &w) != nil {
			t.Fatalf("add %s = %d %s", c.title, res.Code, res.Body)
		}
		ids = append(ids, w.ID)
	}
	// The phone sees A, B, C; moving C to index 1 means "between A and B", never before the hidden H.
	res := f.do(t, lanBearerRequest(http.MethodPost, "/api/chats/"+chatID+"/canvas/"+ids[3]+"/move", `{"to":1}`, dev.DeviceToken))
	if res.Code != http.StatusNoContent {
		t.Fatalf("paired move = %d %s", res.Code, res.Body)
	}
	list := f.do(t, f.api(http.MethodGet, "/api/chats/"+chatID+"/canvas", ""))
	var out struct{ Widgets []canvas.Widget }
	if err := json.Unmarshal(list.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	var order string
	for _, w := range out.Widgets {
		order += w.Title
	}
	if order != "AHCB" {
		t.Fatalf("order after paired move = %s, want C placed second among the visible widgets", order)
	}
}
