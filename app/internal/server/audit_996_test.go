// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/charts"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

type canvasChartScopeFixture struct {
	f         *fixture
	chatA     string
	chatB     string
	localSrc  sources.Source
	sharedSrc sources.Source
	localDoc  documents.Document
	sharedDoc documents.Document
}

func setupCanvasChartScopeFixture(t *testing.T) canvasChartScopeFixture {
	t.Helper()
	f, docs, _ := newScopeFixture(t, "http://127.0.0.1:1")
	f.cfg.Canvas.Used = func(chat, src string) {
		_ = f.files.RecordUse(src, sources.Use{Kind: "chat", Ref: chat, Title: "Chat"})
	}

	chatA := newChat(t, f)
	chatB := newChat(t, f)

	localSrc, err := f.files.Add("private-sales.csv", sources.Uploaded, "Uploaded", strings.NewReader("Region,Revenue\nNorth,100\n"))
	if err != nil {
		t.Fatal(err)
	}
	localSrc, err = f.files.SetScope(localSrc.ID, sources.ScopeLocal, chatA)
	if err != nil {
		t.Fatal(err)
	}
	sharedSrc, err := f.files.Add("public-sales.csv", sources.Uploaded, "Uploaded", strings.NewReader("Region,Revenue\nNorth,200\n"))
	if err != nil {
		t.Fatal(err)
	}

	localDoc, err := docs.Ingest(context.Background(), "private-budget.csv", []byte("Region,Revenue\nNorth,300\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	localDoc, err = docs.SetScope(localDoc.ID, documents.ScopeLocal, chatA)
	if err != nil {
		t.Fatal(err)
	}
	sharedDoc, err := docs.Ingest(context.Background(), "public-budget.csv", []byte("Region,Revenue\nNorth,400\n"), nil)
	if err != nil {
		t.Fatal(err)
	}

	return canvasChartScopeFixture{
		f:         f,
		chatA:     chatA,
		chatB:     chatB,
		localSrc:  localSrc,
		sharedSrc: sharedSrc,
		localDoc:  localDoc,
		sharedDoc: sharedDoc,
	}
}

func chartWidgetContent(contentSource, specSource string) canvas.Content {
	return canvas.Content{
		Source: contentSource,
		Chart: &charts.Computed{
			Spec: charts.Spec{
				Source: specSource,
				File:   "sales.csv",
				Sheet:  "Sheet1",
				Kind:   charts.KindBar,
				Title:  "Revenue",
				X:      "Region",
				Y:      []string{"Revenue"},
				Agg:    charts.AggSum,
			},
			Categories: []string{"North"},
			Series:     []charts.Series{{Name: "Revenue", Values: []float64{100}}},
			RowCount:   1,
			TotalRows:  1,
		},
	}
}

func assertSourceRestricted(t *testing.T, f *fixture, method, path, body string) {
	t.Helper()
	res := f.do(t, f.api(method, path, body))
	if res.Code != http.StatusForbidden {
		t.Fatalf("%s %s = %d %s; want 403", method, path, res.Code, res.Body.String())
	}
	var errResp struct {
		Error string `json:"error"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &errResp); err != nil {
		t.Fatalf("decode error body %q: %v", res.Body.String(), err)
	}
	if errResp.Error != "source_restricted" {
		t.Fatalf("%s %s error = %q; want source_restricted", method, path, errResp.Error)
	}
}

func assertNotUsedByChat(t *testing.T, f *fixture, srcID, chatID string) {
	t.Helper()
	src, err := f.files.Get(srcID)
	if err != nil {
		t.Fatalf("get source %s: %v", srcID, err)
	}
	for _, u := range src.UsedIn {
		if u.Kind == "chat" && u.Ref == chatID {
			t.Fatalf("blocked chat %s was added to UsedIn of source %s: %+v", chatID, srcID, src.UsedIn)
		}
	}
}

func postChartWidget(t *testing.T, f *fixture, chatID string, c canvas.Content) string {
	t.Helper()
	raw, err := json.Marshal(map[string]any{
		"type":    canvas.Chart,
		"title":   "Chart",
		"content": c,
	})
	if err != nil {
		t.Fatal(err)
	}
	out := noteCall(t, f, http.MethodPost, "/api/chats/"+chatID+"/canvas", string(raw), http.StatusCreated)
	return out["id"].(string)
}

func putChartWidget(t *testing.T, f *fixture, chatID, widgetID string, c canvas.Content, rev int) {
	t.Helper()
	raw, err := json.Marshal(map[string]any{
		"title":   "Updated Chart",
		"content": c,
		"rev":     rev,
	})
	if err != nil {
		t.Fatal(err)
	}
	noteCall(t, f, http.MethodPut, "/api/chats/"+chatID+"/canvas/"+widgetID, string(raw), http.StatusOK)
}

func TestCanvasAddRejectsRestrictedChartSpecSources(t *testing.T) {
	fx := setupCanvasChartScopeFixture(t)
	base := "/api/chats/" + fx.chatB + "/canvas"

	cases := []struct {
		name          string
		contentSource string
		specSource    string
	}{
		{"chart spec local source", "", fx.localSrc.ID},
		{"chart spec local source with spaces", "", " " + fx.localSrc.ID + " "},
		{"chart spec local doc with prefix", "", "doc:" + fx.localDoc.ID},
		{"chart spec local doc bare id", "", fx.localDoc.ID},
		{"content source local doc with prefix", "doc:" + fx.localDoc.ID, ""},
	}
	for _, tc := range cases {
		raw, err := json.Marshal(map[string]any{
			"type":    canvas.Chart,
			"title":   tc.name,
			"content": chartWidgetContent(tc.contentSource, tc.specSource),
		})
		if err != nil {
			t.Fatal(err)
		}
		assertSourceRestricted(t, fx.f, http.MethodPost, base, string(raw))
	}

	assertNotUsedByChat(t, fx.f, fx.localSrc.ID, fx.chatB)
	widgets, err := fx.f.cfg.Canvas.List(fx.chatB)
	if err != nil || len(widgets) != 0 {
		t.Fatalf("expected 0 widgets in chatB after rejected adds, got %d (err=%v)", len(widgets), err)
	}
}

func TestCanvasEditRejectsRestrictedChartSpecSources(t *testing.T) {
	fx := setupCanvasChartScopeFixture(t)
	widgetID := postChartWidget(t, fx.f, fx.chatB, chartWidgetContent("", fx.sharedSrc.ID))
	path := "/api/chats/" + fx.chatB + "/canvas/" + widgetID

	cases := []struct {
		name          string
		contentSource string
		specSource    string
	}{
		{"chart spec local source", "", fx.localSrc.ID},
		{"chart spec local doc with prefix", "", "doc:" + fx.localDoc.ID},
		{"chart spec local doc bare id", "", fx.localDoc.ID},
		{"content source local doc with prefix", "doc:" + fx.localDoc.ID, fx.sharedSrc.ID},
	}
	for _, tc := range cases {
		raw, err := json.Marshal(map[string]any{
			"title":   tc.name,
			"content": chartWidgetContent(tc.contentSource, tc.specSource),
			"rev":     1,
		})
		if err != nil {
			t.Fatal(err)
		}
		assertSourceRestricted(t, fx.f, http.MethodPut, path, string(raw))
	}

	assertNotUsedByChat(t, fx.f, fx.localSrc.ID, fx.chatB)
}

func TestCanvasAllowsOwnerLocalAndSharedChartSources(t *testing.T) {
	fx := setupCanvasChartScopeFixture(t)

	// Same-chat local source and local doc succeed on POST and PUT.
	wLocalSrc := postChartWidget(t, fx.f, fx.chatA, chartWidgetContent("", fx.localSrc.ID))
	putChartWidget(t, fx.f, fx.chatA, wLocalSrc, chartWidgetContent("", fx.localSrc.ID), 1)

	wLocalDoc := postChartWidget(t, fx.f, fx.chatA, chartWidgetContent("", "doc:"+fx.localDoc.ID))
	putChartWidget(t, fx.f, fx.chatA, wLocalDoc, chartWidgetContent("", "doc:"+fx.localDoc.ID), 1)

	// Shared source and shared doc succeed from another chat on POST and PUT.
	wSharedSrc := postChartWidget(t, fx.f, fx.chatB, chartWidgetContent("", fx.sharedSrc.ID))
	putChartWidget(t, fx.f, fx.chatB, wSharedSrc, chartWidgetContent("", fx.sharedSrc.ID), 1)

	wSharedDoc := postChartWidget(t, fx.f, fx.chatB, chartWidgetContent("", "doc:"+fx.sharedDoc.ID))
	putChartWidget(t, fx.f, fx.chatB, wSharedDoc, chartWidgetContent("", "doc:"+fx.sharedDoc.ID), 1)
}
