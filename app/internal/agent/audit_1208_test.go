// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/charts"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

type inlineScopeFixture struct {
	srcStore      *sources.Store
	docStore      *documents.Store
	sheet         *canvas.Store
	cOwner        *Canvas
	cOther        *Canvas
	ownerChat     string
	otherChat     string
	srcID         string
	docID         string
	srcWgtID      string
	docWgtID      string
	contentOnlyID string
	ownerChartID  string
}

func newInlineScopeFixture(t *testing.T) inlineScopeFixture {
	t.Helper()
	base := t.TempDir()
	srcStore, err := sources.Open(filepath.Join(base, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	docStore, err := documents.Open(filepath.Join(base, "documents"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = docStore.Close() })
	sheet, err := canvas.Open(filepath.Join(base, "canvas"), func(string, string) bool { return true })
	if err != nil {
		t.Fatal(err)
	}
	const ownerChat = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	const otherChat = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
	src, err := srcStore.Add("salaries.csv", sources.Uploaded, "Uploaded", strings.NewReader("Quarter,Revenue\nQ1,7331\nQ2,9442\n"))
	if err != nil {
		t.Fatal(err)
	}
	doc, err := docStore.Ingest(context.Background(), "payroll.csv", []byte("Quarter,Revenue\nQ1,8119\nQ2,6223\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	cOther := &Canvas{Store: sheet, Sources: srcStore, Documents: docStore, Chat: otherChat}
	cOwner := &Canvas{Store: sheet, Sources: srcStore, Documents: docStore, Chat: ownerChat}

	for _, args := range []map[string]any{
		{"source": src.ID, "kind": "bar", "title": "Source Chart", "x": "Quarter", "y": []string{"Revenue"}},
		{"source": "doc:" + doc.ID, "kind": "bar", "title": "Doc Chart", "x": "Quarter", "y": []string{"Revenue"}},
	} {
		if res := cOther.Call("create_chart", js(args)); res.Failed {
			t.Fatalf("create_chart %v: %s", args["title"], res.Text)
		}
	}
	// Widget with Content.Source set while Chart.Spec.Source is empty exercises cur.Content.Source independently.
	inlineComputed, err := charts.ComputeInline(charts.InlineSpec{
		Kind:       charts.KindBar,
		Title:      "Content Source Only",
		Categories: []string{"Q1", "Q2"},
		Series:     []charts.InlineSeries{{Name: "Revenue", Values: []float64{5511, 6622}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	contentOnlyWgt, err := sheet.Add(otherChat, canvas.Model, canvas.Chart, "Content Source Only", canvas.Content{
		Source: src.ID,
		Chart:  inlineComputed,
	}, "")
	if err != nil {
		t.Fatal(err)
	}
	widgets, err := sheet.List(otherChat)
	if err != nil || len(widgets) != 3 {
		t.Fatalf("list otherChat widgets: len=%d err=%v", len(widgets), err)
	}
	if res := cOwner.Call("create_chart", js(map[string]any{
		"source": src.ID, "kind": "bar", "title": "Owner Chart", "x": "Quarter", "y": []string{"Revenue"},
	})); res.Failed {
		t.Fatalf("owner create_chart: %s", res.Text)
	}
	ownerWidgets, err := sheet.List(ownerChat)
	if err != nil || len(ownerWidgets) != 1 {
		t.Fatalf("list ownerChat widgets: len=%d err=%v", len(ownerWidgets), err)
	}
	return inlineScopeFixture{
		srcStore: srcStore, docStore: docStore, sheet: sheet,
		cOwner: cOwner, cOther: cOther, ownerChat: ownerChat, otherChat: otherChat,
		srcID: src.ID, docID: doc.ID,
		srcWgtID: widgets[0].ID, docWgtID: widgets[1].ID,
		contentOnlyID: contentOnlyWgt.ID, ownerChartID: ownerWidgets[0].ID,
	}
}

func TestUpdateInlineChartBlocksRestrictedSourcesWithoutLeakingSeries(t *testing.T) {
	fx := newInlineScopeFixture(t)
	if _, err := fx.srcStore.SetScope(fx.srcID, sources.ScopeLocal, fx.ownerChat); err != nil {
		t.Fatal(err)
	}
	if _, err := fx.docStore.SetScope(fx.docID, documents.ScopeLocal, fx.ownerChat); err != nil {
		t.Fatal(err)
	}

	assertBlockedInlineUpdate(t, fx.cOther, fx.srcWgtID, []string{"7,331", "7331", "9,442", "9442"})
	assertBlockedInlineUpdate(t, fx.cOther, fx.docWgtID, []string{"8,119", "8119", "6,223", "6223"})
	assertBlockedInlineUpdate(t, fx.cOther, fx.contentOnlyID, []string{"5,511", "5511", "6,622", "6622"})

	ownerUpd := fx.cOwner.Call("update_chart", js(map[string]any{
		"id":         fx.ownerChartID,
		"categories": []string{"H1", "H2"},
	}))
	if ownerUpd.Failed || !ownerUpd.Local {
		t.Fatalf("owner inline update should succeed with Local=true: %+v", ownerUpd)
	}
}

func assertBlockedInlineUpdate(t *testing.T, c *Canvas, wid string, secrets []string) {
	t.Helper()
	for _, payload := range []map[string]any{
		{"id": wid, "categories": []string{"X1", "X2"}},
		{"id": wid, "categories": []string{"X1", "X2"}, "series": []map[string]any{{"name": "Fake", "values": []float64{1, 2}}}},
	} {
		res := c.Call("update_chart", js(payload))
		if !res.Failed || !strings.Contains(strings.ToLower(res.Text), "restricted") {
			t.Fatalf("update_chart(%s) = %+v; want restricted failure", wid, res)
		}
		for _, secret := range secrets {
			if strings.Contains(res.Text, secret) {
				t.Fatalf("update_chart(%s) leaked restricted series value %q in %q", wid, secret, res.Text)
			}
		}
	}
	got, err := c.Store.Get(c.Chat, wid)
	if err != nil || got.Rev != 1 {
		t.Fatalf("widget %s was modified despite restricted source: rev=%d err=%v", wid, got.Rev, err)
	}
}
