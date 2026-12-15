// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func TestCanvasUndeleteBlocksRestrictedSourceAndDoc(t *testing.T) {
	fx := setupCanvasChartScopeFixture(t)
	base := "/api/chats/" + fx.chatB + "/canvas"

	sharedImg, err := fx.f.files.Add("board.png", sources.Uploaded, "Uploaded", strings.NewReader("png-bytes"))
	if err != nil {
		t.Fatal(err)
	}
	srcChartID := postChartWidget(t, fx.f, fx.chatB, chartWidgetContent(fx.sharedSrc.ID, fx.sharedSrc.ID))
	docChartID := postChartWidget(t, fx.f, fx.chatB, chartWidgetContent("", "doc:"+fx.sharedDoc.ID))
	imgOut := noteCall(t, fx.f, http.MethodPost, base,
		fmt.Sprintf(`{"type":"image","title":"Board","content":{"source":%q}}`, sharedImg.ID), http.StatusCreated)
	imgWidgetID := imgOut["id"].(string)
	noteOut := noteCall(t, fx.f, http.MethodPost, base,
		`{"type":"text","title":"Plain","content":{"text":"hello"}}`, http.StatusCreated)
	plainID := noteOut["id"].(string)

	for _, wid := range []string{srcChartID, docChartID, imgWidgetID, plainID} {
		noteCall(t, fx.f, http.MethodDelete, base+"/"+wid, "", http.StatusNoContent)
	}

	if _, err := fx.f.files.SetScope(fx.sharedSrc.ID, sources.ScopeLocal, fx.chatA); err != nil {
		t.Fatal(err)
	}
	if _, err := fx.f.cfg.Documents.SetScope(fx.sharedDoc.ID, documents.ScopeLocal, fx.chatA); err != nil {
		t.Fatal(err)
	}
	if _, err := fx.f.files.SetScope(sharedImg.ID, sources.ScopeLocal, fx.chatA); err != nil {
		t.Fatal(err)
	}

	for _, wid := range []string{srcChartID, docChartID, imgWidgetID} {
		assertSourceRestricted(t, fx.f, http.MethodPost, base+"/"+wid+"/undelete", `{}`)
		if _, err := fx.f.cfg.Canvas.Get(fx.chatB, wid); err != canvas.ErrNotFound {
			t.Fatalf("restricted widget %s became live after blocked undelete: err=%v", wid, err)
		}
	}
	noteCall(t, fx.f, http.MethodPost, base+"/"+plainID+"/undelete", `{}`, http.StatusOK)
}

func TestCanvasRestoreBlocksRestrictedSourceAndDoc(t *testing.T) {
	fx := setupCanvasChartScopeFixture(t)
	base := "/api/chats/" + fx.chatB + "/canvas"

	keepSrc, err := fx.f.files.Add("keep.csv", sources.Uploaded, "Uploaded", strings.NewReader("Region,Revenue\nNorth,500\n"))
	if err != nil {
		t.Fatal(err)
	}
	keepDoc, err := fx.f.cfg.Documents.Ingest(context.Background(), "keep-doc.csv", []byte("Region,Revenue\nNorth,600\n"), nil)
	if err != nil {
		t.Fatal(err)
	}

	srcWgtID := postChartWidget(t, fx.f, fx.chatB, chartWidgetContent(fx.sharedSrc.ID, fx.sharedSrc.ID))
	putChartWidget(t, fx.f, fx.chatB, srcWgtID, chartWidgetContent(keepSrc.ID, keepSrc.ID), 1)

	docWgtID := postChartWidget(t, fx.f, fx.chatB, chartWidgetContent("", "doc:"+fx.sharedDoc.ID))
	putChartWidget(t, fx.f, fx.chatB, docWgtID, chartWidgetContent("", "doc:"+keepDoc.ID), 1)

	srcVersions, err := fx.f.cfg.Canvas.Versions(fx.chatB, srcWgtID)
	if err != nil || len(srcVersions) != 2 {
		t.Fatalf("src versions = %d, err=%v", len(srcVersions), err)
	}
	docVersions, err := fx.f.cfg.Canvas.Versions(fx.chatB, docWgtID)
	if err != nil || len(docVersions) != 2 {
		t.Fatalf("doc versions = %d, err=%v", len(docVersions), err)
	}

	if _, err := fx.f.files.SetScope(fx.sharedSrc.ID, sources.ScopeLocal, fx.chatA); err != nil {
		t.Fatal(err)
	}
	if _, err := fx.f.cfg.Documents.SetScope(fx.sharedDoc.ID, documents.ScopeLocal, fx.chatA); err != nil {
		t.Fatal(err)
	}

	// Restoring v1 (now restricted to chatA) must fail with 403 source_restricted without mutating the widget.
	assertSourceRestricted(t, fx.f, http.MethodPost, base+"/"+srcWgtID+"/restore", fmt.Sprintf(`{"version":%q}`, srcVersions[1].ID))
	assertSourceRestricted(t, fx.f, http.MethodPost, base+"/"+docWgtID+"/restore", fmt.Sprintf(`{"version":%q}`, docVersions[1].ID))

	gotSrc, err := fx.f.cfg.Canvas.Get(fx.chatB, srcWgtID)
	if err != nil || gotSrc.Rev != 2 || gotSrc.Content.Source != keepSrc.ID {
		t.Fatalf("src widget changed after blocked restore: %+v err=%v", gotSrc, err)
	}
	gotDoc, err := fx.f.cfg.Canvas.Get(fx.chatB, docWgtID)
	if err != nil || gotDoc.Rev != 2 || gotDoc.Content.Chart.Spec.Source != "doc:"+keepDoc.ID {
		t.Fatalf("doc widget changed after blocked restore: %+v err=%v", gotDoc, err)
	}

	// Restoring v2 (still shared) continues to succeed.
	noteCall(t, fx.f, http.MethodPost, base+"/"+srcWgtID+"/restore", fmt.Sprintf(`{"version":%q}`, srcVersions[0].ID), http.StatusOK)
}

func TestCanvasChartExportsBlockRestrictedSourceAndDoc(t *testing.T) {
	fx := setupCanvasChartScopeFixture(t)
	baseB := "/api/chats/" + fx.chatB + "/canvas"
	baseA := "/api/chats/" + fx.chatA + "/canvas"

	srcChartB := postChartWidget(t, fx.f, fx.chatB, chartWidgetContent(fx.sharedSrc.ID, fx.sharedSrc.ID))
	docChartB := postChartWidget(t, fx.f, fx.chatB, chartWidgetContent("", "doc:"+fx.sharedDoc.ID))
	srcChartA := postChartWidget(t, fx.f, fx.chatA, chartWidgetContent(fx.sharedSrc.ID, fx.sharedSrc.ID))
	docChartA := postChartWidget(t, fx.f, fx.chatA, chartWidgetContent("", "doc:"+fx.sharedDoc.ID))

	for _, ep := range []string{
		baseB + "/" + srcChartB + "/chart.svg",
		baseB + "/" + srcChartB + "/chart.png",
		baseB + "/" + docChartB + "/chart.svg",
		baseB + "/" + docChartB + "/chart.png",
	} {
		if res := fx.f.do(t, fx.f.api(http.MethodGet, ep, "")); res.Code != http.StatusOK {
			t.Fatalf("GET %s before restriction = %d %s; want 200", ep, res.Code, res.Body.String())
		}
	}

	if _, err := fx.f.files.SetScope(fx.sharedSrc.ID, sources.ScopeLocal, fx.chatA); err != nil {
		t.Fatal(err)
	}
	if _, err := fx.f.cfg.Documents.SetScope(fx.sharedDoc.ID, documents.ScopeLocal, fx.chatA); err != nil {
		t.Fatal(err)
	}

	for _, ep := range []string{
		baseB + "/" + srcChartB + "/chart.svg",
		baseB + "/" + srcChartB + "/chart.png",
		baseB + "/" + docChartB + "/chart.svg",
		baseB + "/" + docChartB + "/chart.png",
	} {
		assertSourceRestricted(t, fx.f, http.MethodGet, ep, "")
	}

	// Owner chatA can still export its own restricted-source charts.
	for _, ep := range []string{
		baseA + "/" + srcChartA + "/chart.svg",
		baseA + "/" + srcChartA + "/chart.png",
		baseA + "/" + docChartA + "/chart.svg",
		baseA + "/" + docChartA + "/chart.png",
	} {
		if res := fx.f.do(t, fx.f.api(http.MethodGet, ep, "")); res.Code != http.StatusOK {
			t.Fatalf("owner GET %s = %d %s; want 200", ep, res.Code, res.Body.String())
		}
	}
}
