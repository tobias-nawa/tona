// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

func TestChartToolsPersistLocalOnInlineChart(t *testing.T) {
	c, _, _, _, _, _ := newChartAuditCanvas(t)
	localCtx := websearch.WithLocalScope(context.Background(), true)

	inlineRes := c.CallWithContext(localCtx, "create_chart", js(map[string]any{
		"kind": "bar", "title": "Local Inline", "categories": []string{"Q1", "Q2"},
		"series": []map[string]any{{"name": "Sales", "values": []float64{10, 20}}},
	}), nil)
	if inlineRes.Failed || !inlineRes.Local {
		t.Fatalf("inline create_chart under local ctx: Local=%v Failed=%v text=%q", inlineRes.Local, inlineRes.Failed, inlineRes.Text)
	}
	widgets, err := c.Store.List(testChat)
	if err != nil || len(widgets) != 1 || !widgets[0].Content.Local {
		t.Fatalf("inline chart created in local ctx not stamped Local=true: len=%d err=%v", len(widgets), err)
	}
	updInline := c.Call("update_chart", js(map[string]any{"id": widgets[0].ID, "title": "Renamed Inline"}))
	w0, err := c.Store.Get(testChat, widgets[0].ID)
	if updInline.Failed || !updInline.Local || err != nil || !w0.Content.Local {
		t.Fatalf("local inline chart lost Local flag after update: res=%+v err=%v local=%v", updInline, err, w0.Content.Local)
	}
}

func TestChartToolsPersistLocalOnContextUpdate(t *testing.T) {
	c, _, _, _, sharedSrcID, _ := newChartAuditCanvas(t)
	localCtx := websearch.WithLocalScope(context.Background(), true)

	sharedCreate := c.Call("create_chart", js(map[string]any{
		"source": sharedSrcID, "kind": "bar", "title": "Shared", "x": "Quarter", "y": []string{"Revenue"},
	}))
	if sharedCreate.Failed || sharedCreate.Local {
		t.Fatalf("shared create_chart: Local=%v Failed=%v", sharedCreate.Local, sharedCreate.Failed)
	}
	all, _ := c.Store.List(testChat)
	sharedID := all[len(all)-1].ID
	localUpd := c.CallWithContext(localCtx, "update_chart", js(map[string]any{"id": sharedID, "title": "Tainted"}), nil)
	gotShared, err := c.Store.Get(testChat, sharedID)
	if localUpd.Failed || !localUpd.Local || err != nil || !gotShared.Content.Local {
		t.Fatalf("shared chart updated in local ctx must persist Local=true: res=%+v err=%v local=%v", localUpd, err, gotShared.Content.Local)
	}
}

func TestChartToolsPreserveLocalSourceAcrossInlineUpdates(t *testing.T) {
	c, _, _, localSrcID, _, localDocID := newChartAuditCanvas(t)
	assertInlineUpdatePreservesLocalSource(t, c, localSrcID, localSrcID, localSrcID)
	assertInlineUpdatePreservesLocalSource(t, c, "doc:"+localDocID, "", "doc:"+localDocID)
}

func assertInlineUpdatePreservesLocalSource(t *testing.T, c *Canvas, ref, wantContentSrc, wantSpecSrc string) {
	t.Helper()
	created := c.Call("create_chart", js(map[string]any{
		"source": ref, "kind": "bar", "title": ref, "x": "Quarter", "y": []string{"Revenue"},
	}))
	if created.Failed || !created.Local {
		t.Fatalf("%s create_chart: Local=%v Failed=%v", ref, created.Local, created.Failed)
	}
	all, err := c.Store.List(testChat)
	if err != nil {
		t.Fatal(err)
	}
	wid := all[len(all)-1].ID
	upd := c.Call("update_chart", js(map[string]any{
		"id": wid, "series": []map[string]any{{"name": "Revenue", "values": []float64{42, 84}}},
	}))
	got, err := c.Store.Get(testChat, wid)
	if upd.Failed || !upd.Local || err != nil {
		t.Fatalf("%s inline update_chart: res=%+v err=%v", ref, upd, err)
	}
	if !got.Content.Local || got.Content.Source != wantContentSrc || got.Content.Chart.Spec.Source != wantSpecSrc {
		t.Fatalf("%s after inline update: Local=%v Source=%q Spec.Source=%q; want Local=true Source=%q Spec.Source=%q",
			ref, got.Content.Local, got.Content.Source, got.Content.Chart.Spec.Source, wantContentSrc, wantSpecSrc)
	}
}

func TestHistoryReplaceAtomic(t *testing.T) {
	histPath := filepath.Join(t.TempDir(), "notes-chat.json")
	hist, err := OpenHistory(histPath)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	if err := hist.Add(
		Msg{Role: "user", Content: "keep me", Page: "Public", Time: now},
		Msg{Role: "assistant", Content: "kept reply", Page: "Public", Time: now},
		Msg{Role: "user", Content: "drop me", Page: "Private", Scope: notes.ScopeLocal, Time: now},
		Msg{Role: "assistant", Content: "dropped reply", Page: "Private", Scope: notes.ScopeLocal, Time: now},
	); err != nil {
		t.Fatal(err)
	}
	if err := hist.Replace(func(msgs []Msg) []Msg {
		out := make([]Msg, 0, len(msgs))
		for _, m := range msgs {
			if m.Page != "Private" {
				out = append(out, m)
			}
		}
		return out
	}); err != nil {
		t.Fatalf("History.Replace: %v", err)
	}
	reloaded, err := OpenHistory(histPath)
	if err != nil {
		t.Fatal(err)
	}
	got := reloaded.Messages()
	if len(got) != 2 || got[0].Content != "keep me" || got[1].Content != "kept reply" {
		t.Fatalf("unexpected history after Replace: %+v", got)
	}
}

func TestRunnerResetScopeRejectsWhileBusy(t *testing.T) {
	dir := t.TempDir()
	hist, err := OpenHistory(filepath.Join(dir, "notes-chat.json"))
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	if err := hist.Add(
		Msg{Role: "user", Content: "prior", Page: "Public", Time: now},
		Msg{Role: "assistant", Content: "reply", Page: "Public", Time: now},
	); err != nil {
		t.Fatal(err)
	}

	entered := make(chan struct{})
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		close(entered)
		<-release
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	defer srv.Close()

	ns, err := notes.Open(filepath.Join(dir, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	defer ns.Close()
	eng, err := engine.New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	runner := &Runner{Engine: eng, Notes: ns, History: hist, Confirms: &Confirms{}}

	runDone := make(chan error, 1)
	go func() {
		runDone <- runner.Run(context.Background(), "Public", "active turn", func(string, any) {})
	}()
	<-entered

	if err := runner.ResetScope(func([]Msg) []Msg { return nil }); !errors.Is(err, ErrBusy) {
		t.Fatalf("ResetScope while Run active = %v, want ErrBusy", err)
	}

	close(release)
	if err := <-runDone; err != nil {
		t.Fatalf("Runner.Run: %v", err)
	}
	if len(hist.Messages()) != 4 {
		t.Fatalf("history corrupted during concurrent ResetScope: got %d msgs, want 4", len(hist.Messages()))
	}
	if err := runner.ResetScope(func([]Msg) []Msg { return nil }); err != nil {
		t.Fatalf("ResetScope after Run finished: %v", err)
	}
	if len(hist.Messages()) != 0 {
		t.Fatalf("history not cleared after idle ResetScope: got %d msgs", len(hist.Messages()))
	}
}
