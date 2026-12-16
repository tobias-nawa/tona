// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

func findWidgetByType(t *testing.T, store *canvas.Store, chatID, typ string) canvas.Widget {
	t.Helper()
	widgets, err := store.List(chatID)
	if err != nil {
		t.Fatal(err)
	}
	for _, w := range widgets {
		if w.Type == typ {
			return w
		}
	}
	t.Fatalf("widget of type %q not found", typ)
	return canvas.Widget{}
}

func TestD34CanvasAddEditRespectLocalScopeContext(t *testing.T) {
	store, err := canvas.Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	chatID := "0123456789abcdef0123456789abcdef"
	c := &Canvas{Store: store, Chat: chatID}
	localCtx := websearch.WithLocalScope(context.Background(), true)

	res := c.CallWithContext(localCtx, "add_text_widget", `{"title":"Private Draft","text":"Secret figures"}`, nil)
	if res.Failed || !res.Local {
		t.Fatalf("add_text_widget local turn: failed=%v local=%v text=%s", res.Failed, res.Local, res.Text)
	}
	w0 := findWidgetByType(t, store, chatID, canvas.Text)
	if !w0.Content.Local {
		t.Fatalf("expected stored text widget Local=true, got %+v", w0)
	}

	// edit_widget in shared context preserves Content.Local=true on an already-local widget.
	editRes := c.CallWithContext(context.Background(), "edit_widget", `{"id":"`+w0.ID+`","text":"Updated secret"}`, nil)
	if editRes.Failed || !editRes.Local {
		t.Fatalf("edit_widget on local widget: failed=%v local=%v text=%s", editRes.Failed, editRes.Local, editRes.Text)
	}
	if gotText, err := store.Get(chatID, w0.ID); err != nil || !gotText.Content.Local {
		t.Fatalf("edit_widget stripped Content.Local: %+v err=%v", gotText, err)
	}

	// Title-only edit_widget on a shared widget during a local turn upgrades Content.Local=true.
	sharedRes := c.CallWithContext(context.Background(), "add_text_widget", `{"title":"Shared","text":"Public"}`, nil)
	if sharedRes.Failed || sharedRes.Local {
		t.Fatalf("shared add_text_widget unexpected: %+v", sharedRes)
	}
	widgets, _ := store.List(chatID)
	sharedID := widgets[1].ID
	upRes := c.CallWithContext(localCtx, "edit_widget", `{"id":"`+sharedID+`","title":"Renamed from local"}`, nil)
	if upRes.Failed || !upRes.Local {
		t.Fatalf("local title-only edit_widget failed=%v local=%v", upRes.Failed, upRes.Local)
	}
	if wUp, err := store.Get(chatID, sharedID); err != nil || !wUp.Content.Local {
		t.Fatalf("local title-only edit_widget did not mark widget Local=true: %+v err=%v", wUp, err)
	}
}

func TestD34CalcAndClockToolsRespectLocalScopeContext(t *testing.T) {
	store, err := canvas.Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	chatID := "0123456789abcdef0123456789abcdef"
	c := &Canvas{Store: store, Chat: chatID}
	localCtx := websearch.WithLocalScope(context.Background(), true)

	clkRes := c.CallWithContext(localCtx, "add_clock_widget", `{"title":"Private timer","mode":"timer","duration_seconds":60}`, nil)
	if clkRes.Failed || !clkRes.Local {
		t.Fatalf("add_clock_widget local turn: failed=%v local=%v text=%s", clkRes.Failed, clkRes.Local, clkRes.Text)
	}
	if clkW := findWidgetByType(t, store, chatID, canvas.Clock); !clkW.Content.Local {
		t.Fatalf("expected clock widget Content.Local=true, got %+v", clkW)
	}

	calcRes := c.CallWithContext(localCtx, "calculate", `{"expression":"500 * 1.19","label":"Private"}`, nil)
	if calcRes.Failed || !calcRes.Local {
		t.Fatalf("calculate local turn: failed=%v local=%v text=%s", calcRes.Failed, calcRes.Local, calcRes.Text)
	}
	calcRes2 := c.CallWithContext(context.Background(), "calculate", `{"expression":"ans + 10"}`, nil)
	if calcRes2.Failed || !calcRes2.Local {
		t.Fatalf("subsequent calculate on local widget: failed=%v local=%v text=%s", calcRes2.Failed, calcRes2.Local, calcRes2.Text)
	}
	if calcW := findWidgetByType(t, store, chatID, canvas.Calculator); !calcW.Content.Local {
		t.Fatalf("expected calculator widget Content.Local=true preserved, got %+v", calcW)
	}
}

func TestD35PairedCanvasRegistryOmitsDesktopOnlyToolsAndScopesAccess(t *testing.T) {
	dir := t.TempDir()
	cStore, err := canvas.Open(filepath.Join(dir, "canvas"), nil)
	if err != nil {
		t.Fatal(err)
	}
	sStore, err := sources.Open(filepath.Join(dir, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	nStore, err := notes.Open(filepath.Join(dir, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = nStore.Close() })
	schedStore, err := schedule.Open(filepath.Join(dir, "sched.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = schedStore.Close() })

	chatID := "0123456789abcdef0123456789abcdef"
	if _, err := cStore.Add(chatID, canvas.Model, canvas.Text, "Secret Widget", canvas.Content{Text: "LOCAL-WGT", Local: true}, ""); err != nil {
		t.Fatal(err)
	}
	if _, err := cStore.Add(chatID, canvas.Model, canvas.Text, "Public Widget", canvas.Content{Text: "PUB-WGT"}, ""); err != nil {
		t.Fatal(err)
	}
	locSrc, err := sStore.AddScoped("secret.txt", sources.Uploaded, "Uploaded", strings.NewReader("SECRET-SRC"), sources.ScopeLocal, chatID)
	if err != nil {
		t.Fatal(err)
	}

	c := &Canvas{
		Store:    cStore,
		Sources:  sStore,
		Notes:    nStore,
		Web:      &websearch.Service{},
		Schedule: schedStore,
		Chat:     chatID,
		Paired:   true,
	}
	reg := c.RegistryFor(true)
	for _, blocked := range []string{"schedule", "web_search", "web_fetch"} {
		if _, ok := reg.Get(blocked); ok {
			t.Fatalf("paired RegistryFor(true) must omit %q", blocked)
		}
	}
	pairedCtx := WithPairedDevice(context.Background())

	// list_canvas hides local widgets from paired devices.
	listRes := reg.Run(pairedCtx, "list_canvas", []byte(`{}`), nil)
	if strings.Contains(listRes.Text, "Secret Widget") || !strings.Contains(listRes.Text, "Public Widget") {
		t.Fatalf("paired list_canvas leaked local widget: %s", listRes.Text)
	}
	// read_source blocks chat-owned local source on paired device.
	readRes := reg.Run(pairedCtx, "read_source", []byte(`{"id":"`+locSrc.ID+`"}`), nil)
	if !readRes.Failed || strings.Contains(readRes.Text, "SECRET-SRC") {
		t.Fatalf("paired read_source leaked local source: %+v", readRes)
	}
	// create_page blocks scope: local frontmatter on paired device.
	noteRes := reg.Run(pairedCtx, "create_page", []byte(`{"name":"Sneaky","text":"---\nscope: local\n---\nSecret"}`), nil)
	if !noteRes.Failed {
		t.Fatalf("paired create_page allowed local frontmatter: %+v", noteRes)
	}
}
