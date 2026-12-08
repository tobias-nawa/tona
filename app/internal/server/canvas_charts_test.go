// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"fmt"
	"image/png"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/charts"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func buildServerTestXLSX(t *testing.T) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	add := func(name, body string) {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(body)); err != nil {
			t.Fatal(err)
		}
	}
	add("xl/workbook.xml", `<?xml version="1.0" encoding="UTF-8"?>`+
		`<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">`+
		`<sheets><sheet name="Sales" sheetId="1" r:id="rId1"/></sheets></workbook>`)
	add("xl/_rels/workbook.xml.rels", `<?xml version="1.0" encoding="UTF-8"?>`+
		`<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">`+
		`<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>`)
	add("xl/worksheets/sheet1.xml", `<?xml version="1.0" encoding="UTF-8"?>`+
		`<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>`+
		`<row r="1"><c r="A1" t="inlineStr"><is><t>Region</t></is></c><c r="B1" t="inlineStr"><is><t>Revenue</t></is></c></row>`+
		`<row r="2"><c r="A2" t="inlineStr"><is><t>North</t></is></c><c r="B2" t="n"><v>1200</v></c></row>`+
		`<row r="3"><c r="A3" t="inlineStr"><is><t>North</t></is></c><c r="B3" t="n"><v>800</v></c></row>`+
		`<row r="4"><c r="A4" t="inlineStr"><is><t>South</t></is></c><c r="B4" t="n"><v>1500</v></c></row>`+
		`<row r="5"><c r="A5" t="inlineStr"><is><t>East</t></is></c><c r="B5" t="n"><v>900</v></c></row>`+
		`</sheetData></worksheet>`)
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func startChartMockEngine(t *testing.T, srcID *string) *httptest.Server {
	t.Helper()
	var turn atomic.Int32
	var createdWidgetID string
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		w.Header().Set("Content-Type", "text/event-stream")
		last := req.Messages[len(req.Messages)-1]
		if last.Role == "tool" {
			if strings.Contains(last.Content, "Created chart widget ") {
				createdWidgetID = strings.TrimPrefix(strings.SplitN(last.Content, "\n", 2)[0], "Created chart widget ")
			}
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Chart updated on the canvas.\"}}]}\n\ndata: [DONE]\n\n"))
			return
		}
		if turn.Add(1) == 1 {
			if !strings.Contains(last.Content, "sales.xlsx") || !strings.Contains(last.Content, *srcID) {
				t.Errorf("engine did not receive spreadsheet schema note: %q", last.Content)
			}
			writeMockToolCall(w, "call_1", "create_chart", map[string]any{
				"title": "Revenue by Region", "source": *srcID, "sheet": "Sales",
				"kind": "line", "x": "Region", "y": []string{"Revenue"}, "agg": "sum",
			})
			return
		}
		writeMockToolCall(w, "call_2", "update_chart", map[string]any{
			"id":      createdWidgetID,
			"kind":    "bar",
			"filters": []map[string]any{{"column": "Region", "op": "in", "values": []string{"North", "South"}}},
		})
	}))
}

func writeMockToolCall(w http.ResponseWriter, id, name string, args map[string]any) {
	rawArgs, _ := json.Marshal(args)
	chunk, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{
			"delta": map[string]any{
				"tool_calls": []map[string]any{{
					"index": 0, "id": id, "type": "function",
					"function": map[string]any{"name": name, "arguments": string(rawArgs)},
				}},
			},
		}},
	})
	_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", chunk)
}

func verifyChartExportsAndNote(t *testing.T, f *fixture, chatID, widgetID string) {
	t.Helper()
	svgRes := f.do(t, f.api("GET", "/api/chats/"+chatID+"/canvas/"+widgetID+"/chart.svg", ""))
	if svgRes.Code != http.StatusOK {
		t.Fatalf("svg export status %d: %s", svgRes.Code, svgRes.Body.String())
	}
	if !strings.Contains(svgRes.Header().Get("Content-Type"), "image/svg+xml") ||
		!strings.Contains(svgRes.Body.String(), "sales.xlsx") ||
		!strings.Contains(svgRes.Body.String(), "Region: North, South") {
		t.Errorf("unexpected svg export: ct=%q", svgRes.Header().Get("Content-Type"))
	}

	pngRes := f.do(t, f.api("GET", "/api/chats/"+chatID+"/canvas/"+widgetID+"/chart.png", ""))
	if pngRes.Code != http.StatusOK || pngRes.Header().Get("Content-Type") != "image/png" {
		t.Fatalf("png export status %d ct=%q", pngRes.Code, pngRes.Header().Get("Content-Type"))
	}
	if _, err := png.Decode(bytes.NewReader(pngRes.Body.Bytes())); err != nil {
		t.Fatalf("exported PNG failed decode: %v", err)
	}

	insRes := f.do(t, f.api("POST", "/api/chats/"+chatID+"/canvas/"+widgetID+"/insert-note", `{"name":"Q1 Chart Note"}`))
	if insRes.Code != http.StatusOK {
		t.Fatalf("insert-note status %d: %s", insRes.Code, insRes.Body.String())
	}
	var insOut map[string]string
	_ = json.Unmarshal(insRes.Body.Bytes(), &insOut)
	pg, err := f.notes.Page(insOut["path"])
	if err != nil {
		t.Fatalf("read inserted note: %v", err)
	}
	if !strings.Contains(pg.Text, "![Revenue by Region](/media/") ||
		!strings.Contains(pg.Text, "`sales.xlsx`") ||
		!strings.Contains(pg.Text, "| North | 2,000 |") {
		t.Errorf("inserted note missing image, attribution, or table:\n%s", pg.Text)
	}
}

func verifyChartVersioningAndAPI(t *testing.T, f *fixture, chatID, widgetID, srcID string) {
	t.Helper()
	w2, err := f.cfg.Canvas.Get(chatID, widgetID)
	if err != nil || w2.Rev != 2 || w2.Content.Chart.Spec.Kind != charts.KindBar || len(w2.Content.Chart.Categories) != 2 {
		t.Fatalf("expected v2 filtered bar chart, got %+v (err=%v)", w2, err)
	}
	versions, err := f.cfg.Canvas.Versions(chatID, widgetID)
	if err != nil || len(versions) != 2 {
		t.Fatalf("expected 2 versions, got %d (err=%v)", len(versions), err)
	}
	restRes := f.do(t, f.api("POST", "/api/chats/"+chatID+"/canvas/"+widgetID+"/restore", fmt.Sprintf(`{"version":%q}`, versions[1].ID)))
	if restRes.Code != http.StatusOK {
		t.Fatalf("restore status %d: %s", restRes.Code, restRes.Body.String())
	}
	w3, err := f.cfg.Canvas.Get(chatID, widgetID)
	if err != nil || w3.Rev != 3 || w3.Content.Chart.Spec.Kind != charts.KindLine || len(w3.Content.Chart.Categories) != 3 {
		t.Fatalf("expected restored v3 line chart with 3 regions, got %+v (err=%v)", w3, err)
	}
	cRes := f.do(t, f.api("POST", "/api/chats/"+chatID+"/canvas/chart", fmt.Sprintf(
		`{"title":"Horizontal Sales","spec":{"source":%q,"sheet":"Sales","kind":"horizontal_bar","x":"Region","y":["Revenue"],"agg":"sum"}}`, srcID)))
	if cRes.Code != http.StatusCreated {
		t.Fatalf("create chart API status %d: %s", cRes.Code, cRes.Body.String())
	}
}

func TestSpreadsheetChartToolFlowVersioningExportAndInsertNote(t *testing.T) {
	var srcID string
	eng := startChartMockEngine(t, &srcID)
	defer eng.Close()

	f := newFixture(t, eng.URL, "")
	src, err := f.files.Add("sales.xlsx", sources.Uploaded, "Uploaded from this PC", bytes.NewReader(buildServerTestXLSX(t)))
	if err != nil || !src.HasText {
		t.Fatalf("upload xlsx: src=%+v err=%v", src, err)
	}
	srcID = src.ID

	sheetsRes := f.do(t, f.api("GET", "/api/sources/"+src.ID+"/sheets", ""))
	if sheetsRes.Code != http.StatusOK || !strings.Contains(sheetsRes.Body.String(), `"Sales"`) {
		t.Fatalf("sheets endpoint: %d %s", sheetsRes.Code, sheetsRes.Body.String())
	}

	chat, err := f.store.Create("Sales charts")
	if err != nil {
		t.Fatal(err)
	}
	p1, _ := json.Marshal(map[string]any{
		"content": "Plot revenue by region",
		"attachments": []map[string]any{{
			"name": "sales.xlsx", "kind": "spreadsheet",
			"mime": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "source_id": src.ID,
		}},
	})
	if res := f.do(t, f.api("POST", "/api/chats/"+chat.ID+"/messages", string(p1))); res.Code != http.StatusOK {
		t.Fatalf("turn 1 status %d: %s", res.Code, res.Body.String())
	}
	widgets, err := f.cfg.Canvas.List(chat.ID)
	if err != nil || len(widgets) != 1 || widgets[0].Type != canvas.Chart {
		t.Fatalf("expected 1 chart widget, got %+v (err=%v)", widgets, err)
	}
	w := widgets[0]
	if w.Content.Chart.Spec.Kind != charts.KindLine || w.Content.Chart.Series[0].Values[0] != 2000 {
		t.Fatalf("unexpected v1 chart: %+v", w.Content.Chart)
	}

	if res := f.do(t, f.api("POST", "/api/chats/"+chat.ID+"/messages", `{"content":"Switch to bars, only North and South"}`)); res.Code != http.StatusOK {
		t.Fatalf("turn 2 status %d: %s", res.Code, res.Body.String())
	}
	verifyChartExportsAndNote(t, f, chat.ID, w.ID)
	verifyChartVersioningAndAPI(t, f, chat.ID, w.ID, src.ID)
}
