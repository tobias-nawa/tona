// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"encoding/xml"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/charts"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func buildFixtureXLSX() ([]byte, error) {
	sheets := map[string][][]string{
		"Q1 Revenue": {
			{"Region", "Quarter", "Revenue", "Cost"},
			{"North", "Q1", "14200 EUR", "8900 EUR"},
			{"North", "Q2", "16800 EUR", "9800 EUR"},
			{"South", "Q1", "11400 EUR", "7100 EUR"},
			{"South", "Q2", "13200 EUR", "7900 EUR"},
			{"East", "Q1", "9800 EUR", "6400 EUR"},
			{"East", "Q2", "10900 EUR", "6900 EUR"},
			{"West", "Q1", "15600 EUR", "9200 EUR"},
			{"West", "Q2", "17400 EUR", "10100 EUR"},
		},
		"Monthly Trend": {
			{"Month", "Revenue", "Target"},
			{"Jan", "22400 EUR", "24000 EUR"},
			{"Feb", "25800 EUR", "25500 EUR"},
			{"Mar", "29100 EUR", "27000 EUR"},
			{"Apr", "31400 EUR", "30000 EUR"},
			{"May", "34900 EUR", "33000 EUR"},
			{"Jun", "38900 EUR", "36000 EUR"},
		},
	}
	order := []string{"Q1 Revenue", "Monthly Trend"}
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	add := func(name, body string) error {
		w, err := zw.Create(name)
		if err != nil {
			return err
		}
		_, err = w.Write([]byte(body))
		return err
	}
	var wbSheets, rels strings.Builder
	for i, name := range order {
		idx := i + 1
		fmt.Fprintf(&wbSheets, `<sheet name="%s" sheetId="%d" r:id="rId%d"/>`, escXML(name), idx, idx)
		fmt.Fprintf(&rels, `<Relationship Id="rId%d" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet%d.xml"/>`, idx, idx)
	}
	if err := add("xl/workbook.xml", `<?xml version="1.0" encoding="UTF-8"?>`+
		`<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">`+
		`<sheets>`+wbSheets.String()+`</sheets></workbook>`); err != nil {
		return nil, err
	}
	if err := add("xl/_rels/workbook.xml.rels", `<?xml version="1.0" encoding="UTF-8"?>`+
		`<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">`+
		rels.String()+`</Relationships>`); err != nil {
		return nil, err
	}
	for i, name := range order {
		var sb strings.Builder
		sb.WriteString(`<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>`)
		for rIdx, row := range sheets[name] {
			fmt.Fprintf(&sb, `<row r="%d">`, rIdx+1)
			for cIdx, val := range row {
				ref := fmt.Sprintf("%c%d", 'A'+cIdx, rIdx+1)
				fmt.Fprintf(&sb, `<c r="%s" t="inlineStr"><is><t>%s</t></is></c>`, ref, escXML(val))
			}
			sb.WriteString(`</row>`)
		}
		sb.WriteString(`</sheetData></worksheet>`)
		if err := add(fmt.Sprintf("xl/worksheets/sheet%d.xml", i+1), sb.String()); err != nil {
			return nil, err
		}
	}
	if err := zw.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func escXML(s string) string {
	var b bytes.Buffer
	_ = xml.EscapeText(&b, []byte(s))
	return b.String()
}

func seedChartData(files *sources.Store, sheets *canvas.Store, store *chats.Store) error {
	xlsx, err := buildFixtureXLSX()
	if err != nil {
		return err
	}
	src, err := files.Add("regional-sales.xlsx", sources.Uploaded, "Uploaded", bytes.NewReader(xlsx))
	if err != nil {
		return err
	}
	wb, err := charts.ParseWorkbook("regional-sales.xlsx", xlsx)
	if err != nil {
		return err
	}
	for _, m := range store.List() {
		if m.Title != "Month-end close" {
			continue
		}
		// 1. Bar chart with 2 versions (v1 line -> v2 bar) so History shows version diffs
		v1, err := charts.Compute(wb, charts.Spec{
			Source: src.ID, Sheet: "Q1 Revenue", Kind: charts.KindLine,
			Title: "Regional revenue vs. cost", X: "Region", Y: []string{"Revenue", "Cost"}, Agg: charts.AggSum,
		})
		if err != nil {
			return err
		}
		wgt, err := sheets.Add(m.ID, canvas.Model, canvas.Chart, "Regional revenue vs. cost", canvas.Content{Source: src.ID, Chart: v1}, "")
		if err != nil {
			return err
		}
		v2, err := charts.Compute(wb, charts.Spec{
			Source: src.ID, Sheet: "Q1 Revenue", Kind: charts.KindBar,
			Title: "Regional revenue vs. cost", X: "Region", Y: []string{"Revenue", "Cost"}, Agg: charts.AggSum,
		})
		if err != nil {
			return err
		}
		next := canvas.Content{Source: src.ID, Chart: v2}
		if _, err := sheets.Edit(m.ID, wgt.ID, canvas.Model, nil, &next, 0); err != nil {
			return err
		}

		// 2. Line chart from second sheet
		line, err := charts.Compute(wb, charts.Spec{
			Source: src.ID, Sheet: "Monthly Trend", Kind: charts.KindLine,
			Title: "Monthly revenue trend", X: "Month", Y: []string{"Revenue", "Target"}, Agg: charts.AggNone,
		})
		if err != nil {
			return err
		}
		if _, err := sheets.Add(m.ID, canvas.Model, canvas.Chart, "Monthly revenue trend", canvas.Content{Source: src.ID, Chart: line}, ""); err != nil {
			return err
		}

		// 3. Horizontal bar chart with active filter
		hbar, err := charts.Compute(wb, charts.Spec{
			Source: src.ID, Sheet: "Q1 Revenue", Kind: charts.KindHorizontalBar,
			Title: "North & South revenue", X: "Region", Y: []string{"Revenue"}, Agg: charts.AggSum,
			Filters: []charts.Filter{{Column: "Region", Op: "in", Values: []string{"North", "South"}}},
		})
		if err != nil {
			return err
		}
		if _, err := sheets.Add(m.ID, canvas.Model, canvas.Chart, "North & South revenue", canvas.Content{Source: src.ID, Chart: hbar}, ""); err != nil {
			return err
		}
		break
	}
	return nil
}

var sourceIDPattern = regexp.MustCompile(`source_id:\s*` + "`" + `([0-9a-f]{32})` + "`")
var createdWidgetPattern = regexp.MustCompile(`Created chart widget ([0-9a-f]{16})`)

func (e *fakeEngine) handleChartChat(w http.ResponseWriter, r *http.Request) bool {
	if r.URL.Path != "/v1/chat/completions" {
		return false
	}
	raw, _ := io.ReadAll(io.LimitReader(r.Body, 256<<10))
	r.Body = io.NopCloser(strings.NewReader(string(raw)))
	var req struct {
		Messages []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
	}
	if json.Unmarshal(raw, &req) != nil || len(req.Messages) == 0 {
		return false
	}
	last := req.Messages[len(req.Messages)-1]
	if last.Role == "tool" {
		if m := createdWidgetPattern.FindStringSubmatch(last.Content); len(m) == 2 {
			e.mu.Lock()
			e.lastChartID = m[1]
			e.mu.Unlock()
		}
		if strings.Contains(last.Content, "chart widget") {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Updated the chart on your canvas.\"}}]}\n\ndata: [DONE]\n\n"))
			return true
		}
		return false
	}
	if strings.Contains(last.Content, "Attached spreadsheet") {
		if m := sourceIDPattern.FindStringSubmatch(last.Content); len(m) == 2 {
			args, _ := json.Marshal(map[string]any{
				"title": "Uploaded regional revenue", "source": m[1], "kind": "line", "x": "Region", "y": []string{"Revenue"}, "agg": "sum",
			})
			writeToolCallSSE(w, "call_chart_1", "create_chart", string(args))
			return true
		}
	}
	if strings.Contains(last.Content, "Attached document") {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Summary of the attached PDF:\\n\\n- **Total due:** 482.50 EUR\\n- **Due date:** 2026-12-30\\n- **Source:** Acme Cloud Invoice #2026-0412\"}}]}\n\ndata: [DONE]\n\n"))
		return true
	}
	low := strings.ToLower(last.Content)
	if strings.Contains(low, "only north and south") || strings.Contains(low, "as bars") {
		e.mu.Lock()
		wgtID := e.lastChartID
		e.mu.Unlock()
		if wgtID != "" {
			args, _ := json.Marshal(map[string]any{
				"id":      wgtID,
				"kind":    "bar",
				"filters": []map[string]any{{"column": "Region", "op": "in", "values": []string{"North", "South"}}},
			})
			writeToolCallSSE(w, "call_chart_2", "update_chart", string(args))
			return true
		}
	}
	return false
}

func writeToolCallSSE(w http.ResponseWriter, id, name, args string) {
	w.Header().Set("Content-Type", "text/event-stream")
	chunk, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{
			"delta": map[string]any{
				"tool_calls": []map[string]any{{
					"index": 0, "id": id, "type": "function",
					"function": map[string]any{"name": name, "arguments": args},
				}},
			},
		}},
	})
	_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", chunk)
}
